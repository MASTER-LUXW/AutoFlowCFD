"""块 Jacobi 档的叠加性粗校正（`coarse/cell_coarse.py`）：阶间转移算子（参考单元精确 L2 投影）、逐单元的投影 / 延拓、
粗层矩阵 `Pi (J + I/dtau) P`、加性组合与长链上的效果。"""

import numpy as np
import pytest

from autoflowcfd.core.fr_residual.jacobian.coupling import CouplingBlocks, CouplingGroup
from autoflowcfd.core.time_integration.implicit.blocks.preconditioner import PseudoTransientDiagonal
from autoflowcfd.core.time_integration.implicit.coarse.cell_coarse import (
    CellCoarseCorrection, CellOrderTransfer, CoarseCorrectedPreconditioner, mean_coarse_available,
)
from autoflowcfd.core.time_integration.implicit.coarse.multilevel import MultilevelPreconditioner
from autoflowcfd.core.time_integration.implicit.krylov.gmres import add_prolonged, gmres_right
from autoflowcfd.fr.coarse_transfer import coarse_order, coarse_order_transfer, coarse_real_sps
from autoflowcfd.fr.native_padding import order_of_real_sps, real_sps_per_cell, sps_width
from autoflowcfd.fr.native_prism.basis import build_native_prism_nodes, build_native_prism_vandermonde
from autoflowcfd.fr.native_tet.basis import build_native_tet_operators, restricted_tet_modes
from autoflowcfd.fr.native_tet.overintegration import _native_modal_vandermonde
from autoflowcfd.fr.quadrature_points import gauss_legendre

NV = 5


def _gauss01(n):
    x, w = gauss_legendre(n)
    return 0.5 * (x + 1.0), 0.5 * w


def _prism_quadrature(n=6):
    """参考棱柱（三角形 r,s>=-1, r+s<=0，挤出 z in [-1,1]）上的 Duffy x Gauss 求积，与解点 / 模态基的实现无关。"""
    a, wa = _gauss01(n)
    z, wz = gauss_legendre(n)
    pts, wts = [], []
    for ai, wi in zip(a, wa):
        for bj, wj in zip(a, wa):
            for zk, wk in zip(z, wz):
                # 单位三角形 (x, y)：x = a, y = b (1 - a)，再映到 [-1,1] 下的参考三角形（面积 2）
                x, y = ai, bj * (1.0 - ai)
                pts.append((2.0 * x - 1.0, 2.0 * y - 1.0, zk))
                wts.append(wi * wj * (1.0 - ai) * 4.0 * wk)
    return np.array(pts), np.array(wts)


def _tet_quadrature(n=7):
    """参考四面体（r,s,t>=-1, r+s+t<=-1）上的 Duffy 求积。"""
    a, wa = _gauss01(n)
    pts, wts = [], []
    for ai, wi in zip(a, wa):
        for bj, wj in zip(a, wa):
            for ck, wk in zip(a, wa):
                x = ai
                y = bj * (1.0 - ai)
                z = ck * (1.0 - ai) * (1.0 - bj)
                pts.append((2.0 * x - 1.0, 2.0 * y - 1.0, 2.0 * z - 1.0))
                wts.append(wi * wj * wk * (1.0 - ai) ** 2 * (1.0 - bj) * 8.0)
    return np.array(pts), np.array(wts)


def _numeric_mass(lagrange_at_quad, wts):
    return lagrange_at_quad.T @ (wts[:, None] * lagrange_at_quad)


@pytest.mark.parametrize("order", [1, 2, 3])
def test_projection_is_the_exact_reference_l2_projection(order):
    """`Pi P = I`，并且 `f - P Pi f` 与 P_q 子空间在参考单元上 L2 正交：质量矩阵用与实现无关的 Duffy 求积算（所依赖的
    "模态基正交归一"若不成立这里就不过）。"""
    t = coarse_order_transfer(order)
    k_prism, k_tet = coarse_real_sps(order)
    assert t.prolong_prism.shape == (real_sps_per_cell(order)[0], k_prism)
    assert t.prolong_tet.shape == (real_sps_per_cell(order)[1], k_tet)
    nodes = build_native_prism_nodes(order)
    pts, wts = _prism_quadrature()
    assert wts.sum() == pytest.approx(4.0)
    v_inv = np.linalg.inv(build_native_prism_vandermonde(order, nodes)[0])
    mass_p = _numeric_mass(build_native_prism_vandermonde(order, pts)[0] @ v_inv, wts)
    nodes_t = build_native_tet_operators(order)[0]
    pts_t, wts_t = _tet_quadrature()
    assert wts_t.sum() == pytest.approx(4.0 / 3.0)
    modes = restricted_tet_modes(order)
    v_inv_t = np.linalg.inv(_native_modal_vandermonde(nodes_t, modes))
    mass_t = _numeric_mass(_native_modal_vandermonde(pts_t, modes) @ v_inv_t, wts_t)
    for prolong, project, mass in ((t.prolong_prism, t.project_prism, mass_p), (t.prolong_tet, t.project_tet, mass_t)):
        np.testing.assert_allclose(project @ prolong, np.eye(prolong.shape[1]), rtol=0, atol=1e-12)
        residual_op = np.eye(prolong.shape[0]) - prolong @ project
        np.testing.assert_allclose(prolong.T @ mass @ residual_op, 0.0, rtol=0, atol=1e-11)


def test_coarse_order_rule():
    assert (coarse_order(1), coarse_order(2), coarse_order(3)) == (0, 1, 1)
    assert coarse_real_sps(1) == (1, 1) and coarse_real_sps(2) == (6, 4)
    with pytest.raises(ValueError):
        coarse_order(0)
    assert order_of_real_sps(*real_sps_per_cell(3)) == 3
    with pytest.raises(ValueError):
        order_of_real_sps(5, 5)
    assert mean_coarse_available(*real_sps_per_cell(1)) and not mean_coarse_available(*real_sps_per_cell(0))


def _dense_transfer(cell_is_prism, n_sps, order, n_var):
    """稠密 `Pi`（细层场行 -> 含零填充的粗层行）、`P`（紧凑粗层行 -> 细层场行）。"""
    t = coarse_order_transfer(order)
    k_prism, k_tet = coarse_real_sps(order)
    kmax = max(k_prism, k_tet)
    n = cell_is_prism.size
    k_cell = np.where(cell_is_prism, k_prism, k_tet)
    start = np.concatenate([[0], np.cumsum(k_cell)[:-1]])
    Pi = np.zeros((n * kmax, n * n_sps))
    P = np.zeros((n * n_sps, int(k_cell.sum())))
    for c in range(n):
        prolong, project = t.prolong(bool(cell_is_prism[c])), t.project(bool(cell_is_prism[c]))
        m, k = prolong.shape
        Pi[c * kmax:c * kmax + k, c * n_sps:c * n_sps + m] = project
        P[c * n_sps:c * n_sps + m, start[c]:start[c] + k] = prolong
    return np.kron(Pi, np.eye(n_var)), np.kron(P, np.eye(n_var))


@pytest.mark.parametrize("order", [1, 2])
def test_cell_transfer_matches_dense_operators(order):
    """单元类型任意交错（分布式下行单元不一定棱柱在前）：投影 / 紧凑化 / 延拓与稠密定义一致，零填充行上延拓为零，
    粗层权重合计不变，粗层 `dtau_1` 是单元内 `1/dtau` 的均值。"""
    cell_is_prism = np.array([False, True, False, True, True, False])
    n, n_sps = cell_is_prism.size, sps_width(order)
    tr = CellOrderTransfer(cell_is_prism, n_sps, order, np)
    Pi, P = _dense_transfer(cell_is_prism, n_sps, order, NV)
    rng = np.random.default_rng(1)
    v = rng.normal(size=(n * n_sps, NV))
    rc = tr.restrict(v)
    np.testing.assert_allclose(rc.reshape(-1), Pi @ v.reshape(-1), rtol=1e-13, atol=1e-13)
    c = tr.compact(rc)
    assert c.shape == (tr.n_coarse_rows, NV)
    z = np.zeros_like(v)
    add_prolonged(np, z, tr.groups, c)
    np.testing.assert_allclose(z.reshape(-1), P @ c.reshape(-1), rtol=1e-13, atol=1e-13)
    n_real = np.where(cell_is_prism, *real_sps_per_cell(order))
    pad = np.arange(n_sps)[None, :] >= n_real[:, None]
    assert np.all(z.reshape(n, n_sps, NV)[pad] == 0.0)
    w = rng.uniform(0.5, 2.0, (n, n_sps))
    w[pad] = 0.0
    w1 = tr.weights(w)
    np.testing.assert_allclose(w1.sum(axis=1), w.sum(axis=1), rtol=1e-12)
    real_coarse = np.arange(w1.shape[1])[None, :] < np.where(cell_is_prism, *coarse_real_sps(order))[:, None]
    assert np.all(w1[real_coarse] > 0.0) and np.all(w1[~real_coarse] == 0.0)
    dtau = rng.uniform(0.1, 1.0, n * n_sps)
    d1 = tr.mean_inverse_dtau(dtau).reshape(n, tr.n_coarse_sps)
    for cell in range(n):
        expect = 1.0 / np.mean(1.0 / dtau.reshape(n, n_sps)[cell, :n_real[cell]])
        np.testing.assert_allclose(d1[cell], expect, rtol=1e-13)


class _TetBase(PseudoTransientDiagonal):
    """细层块 Jacobi 替身：真实行上逐单元 `inv_blocks`，零填充行 `dtau v`。"""

    __slots__ = ("inv_blocks", "m", "n_sps", "n_cells")

    def __init__(self, inv_blocks, n_cells, m, n_sps, dtau):
        super().__init__(dtau, NV)
        self.inv_blocks, self.n_cells, self.m, self.n_sps = inv_blocks, n_cells, m, n_sps

    def apply(self, v):
        out = np.asarray(super().apply(v)).reshape(self.n_cells, self.n_sps, NV)
        f = np.asarray(v).reshape(self.n_cells, self.n_sps, NV)
        out[:, :self.m] = np.einsum("cij,cj->ci", self.inv_blocks, f[:, :self.m].reshape(self.n_cells, -1)).reshape(
            self.n_cells, self.m, NV)
        return out.reshape(v.shape)


def _chain_pairs(n_cells):
    return [(c, c + 1) for c in range(n_cells - 1)] + [(c + 1, c) for c in range(n_cells - 1)]


def _chain(order, n_cells, seed, dtau_value):
    """四面体链上的对流扩散型块系统（单元内近奇异、单元间上风偏置耦合，粗校正才能处理的全局模态）。"""
    rng = np.random.default_rng(seed)
    m = real_sps_per_cell(order)[1]
    n_sps = sps_width(order)
    t = coarse_order_transfer(order)
    k = coarse_real_sps(order)[1]
    pairs = _chain_pairs(n_cells)
    eye = np.eye(m * NV).reshape(m, NV, m, NV)
    Jcc = 1.002 * eye[None] + 0.002 * rng.normal(size=(n_cells, m, NV, m, NV))
    Jcy = np.array([(-0.65 if r > y else -0.35) / m * np.ones((m, 1, m, 1)) * np.eye(NV)[None, :, None, :]
                    for r, y in pairs])
    diag1 = np.einsum("ks,csatb,tl->ckalb", t.project_tet, Jcc, t.prolong_tet, optimize=True).reshape(
        n_cells, k * NV, k * NV)
    blocks1 = np.einsum("ks,gsatb,tl->gkalb", t.project_tet, Jcy, t.prolong_tet, optimize=True).reshape(
        len(pairs), k * NV, k * NV)
    rows, cols = np.array(pairs).T
    coupling = CouplingBlocks(groups=[CouplingGroup(False, False, rows.astype(np.int64), cols.astype(np.int64),
                                                    blocks1.astype(np.float32))])
    w = np.zeros((n_cells, n_sps))
    w[:, :m] = 1.0 / m
    dtau = np.full(n_cells * n_sps, float(dtau_value))
    return dict(m=m, n_sps=n_sps, k=k, pairs=pairs, Jcc=Jcc, Jcy=Jcy, diag1=diag1.astype(np.float32),
                coupling=coupling, w=w, dtau=dtau, n_cells=n_cells, order=order)


def _correction(s, ctx=None):
    npr, nte = real_sps_per_cell(s["order"])
    cc = CellCoarseCorrection(np.zeros(s["n_cells"], dtype=bool), s["n_sps"], npr, nte, s["w"], ctx, np)
    d_prism = coarse_real_sps(s["order"])[0] * NV
    cc.set_blocks(np.zeros((0, d_prism, d_prism), dtype=np.float32), s["diag1"], s["coupling"])
    return cc


def _sparse_fine(s):
    """真实行（每单元 `m` 行）上的 `J + I/dtau`（scipy CSR）与逐单元对角块逆。"""
    import scipy.sparse as sps

    n_cells, m = s["n_cells"], s["m"]
    d = m * NV
    rr, cc = np.meshgrid(np.arange(d), np.arange(d), indexing="ij")
    rows = [c * d + rr.ravel() for c in range(n_cells)] + [r * d + rr.ravel() for r, _ in s["pairs"]]
    cols = [c * d + cc.ravel() for c in range(n_cells)] + [y * d + cc.ravel() for _, y in s["pairs"]]
    vals = [s["Jcc"][c].reshape(d, d).ravel() for c in range(n_cells)] + [b.reshape(d, d).ravel() for b in s["Jcy"]]
    J = sps.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(n_cells * d, n_cells * d))
    A = (J + sps.eye(n_cells * d) / s["dtau"][0]).tocsr()
    inv = np.linalg.inv(s["Jcc"].reshape(n_cells, d, d) + np.eye(d)[None] / s["dtau"][0])
    return A, inv


def test_coarse_level_and_additive_action_match_dense_definition():
    """粗层矩阵（含伪时间项）= `Pi (J + I/dtau) P`；整体作用 = `M_bj^{-1} v + P W_1 Pi v`；拆分形式一致；P2 上走
    多层（p 层 + 最粗层直接解）。"""
    s = _chain(2, 9, 3, 0.3)
    cc = _correction(s)
    cc.build(s["dtau"])
    assert isinstance(cc.op, MultilevelPreconditioner)
    tr = cc.transfer
    Pi, P = _dense_transfer(np.zeros(s["n_cells"], dtype=bool), s["n_sps"], 2, NV)
    A, inv = _sparse_fine(s)
    # 细层算子延拓到含零填充的全尺寸场
    n_rows = s["n_cells"] * s["n_sps"]
    real = (np.arange(n_rows) % s["n_sps"]) < s["m"]
    real5 = np.repeat(real, NV)
    A_full = np.zeros((n_rows * NV, n_rows * NV))
    A_full[np.ix_(real5, real5)] = A.toarray()
    A_full[~real5, ~real5] = 1.0 / s["dtau"][0]
    # 含零填充的粗层：真实粗层行上的矩阵
    kept = (np.arange(Pi.shape[0] // NV) % tr.n_coarse_sps) < s["k"]
    kept5 = np.repeat(kept, NV)
    A1_dense = (Pi @ A_full @ P)[kept5]
    x = np.random.default_rng(5).normal(size=tr.n_coarse_rows * NV)
    x_padded = np.zeros((s["n_cells"] * tr.n_coarse_sps, NV))
    x_padded.reshape(-1)[kept5] = x
    got = cc.op._fine.matvec(x_padded.reshape(-1))[kept5]
    np.testing.assert_allclose(got, A1_dense @ x, rtol=0, atol=2e-6 * np.abs(got).max())
    base = _TetBase(inv, s["n_cells"], s["m"], s["n_sps"], s["dtau"])
    prec = CoarseCorrectedPreconditioner(base, cc)
    assert prec.flexible and prec.nonlinear_columns is None and prec.n_coarse_cols == NV
    v = np.random.default_rng(6).normal(size=(n_rows, NV))
    v[~real] = 0.0
    zc = np.asarray(cc.op.apply(tr.restrict(v)))
    expect = base.apply(v).reshape(-1) + P @ zc.reshape(-1)[kept5]
    got_z = prec.apply(v).reshape(-1)
    # 多层作用含内层 Krylov 与并行 ILU：同一输入两次作用的差别只来自舍入
    np.testing.assert_allclose(got_z, expect, rtol=0, atol=1e-6 * np.abs(expect).max())
    z, c = prec.apply_split(v)
    np.testing.assert_array_equal(z, base.apply(v))
    assert c.shape == (tr.n_coarse_rows, NV)
    add_prolonged(np, z, prec.coarse_groups, c)
    np.testing.assert_allclose(z.reshape(-1), expect, rtol=0, atol=1e-6 * np.abs(expect).max())
    np.testing.assert_array_equal(prec.apply_linear(v), base.apply(v))


@pytest.mark.parametrize("order,n_cells", [(1, 2400), (2, 300)])
def test_coarse_correction_cuts_gmres_iterations_on_a_long_chain(order, n_cells):
    """P1 细层（P0 层、节点数超过最粗层上限时走聚合 K 循环）与 P2 细层（P1 层）：加性粗校正的 FGMRES 迭代数明显少于
    块 Jacobi，且解满足容差。"""
    s = _chain(order, n_cells, 7, 1e4)
    cc = _correction(s)
    cc.build(s["dtau"])
    if order == 1:
        assert isinstance(cc.op, MultilevelPreconditioner) and cc.transfer.n_coarse_sps == 1
    A, inv = _sparse_fine(s)
    base = _TetBase(inv, s["n_cells"], s["m"], s["n_sps"], s["dtau"])
    prec = CoarseCorrectedPreconditioner(base, cc)
    n_rows = s["n_cells"] * s["n_sps"]
    real = (np.arange(n_rows) % s["n_sps"]) < s["m"]
    b = np.random.default_rng(8).normal(size=A.shape[0])

    def run(p, flexible):
        def action(y):
            field = np.zeros((n_rows, NV))
            field[real] = y.reshape(-1, NV)
            return np.asarray(p.apply(field))[real].reshape(-1)
        return gmres_right(lambda x: A @ x, b, action, rtol=1e-6, restart=60, max_iter=600, flexible=flexible)

    x_bj, it_bj, info_bj, _ = run(base, False)
    x_cc, it_cc, info_cc, _ = run(prec, True)
    assert info_cc == 0
    assert np.linalg.norm(b - A @ x_cc) <= 1.0001e-6 * np.linalg.norm(b)
    assert it_cc * 3 < it_bj, (it_cc, it_bj, info_bj)
