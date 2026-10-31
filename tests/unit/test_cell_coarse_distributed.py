"""粗校正的分布式部分：粗层块按 rank 拆成 rank 内 / 跨 rank（`select_rows`，与细层块同一约定），多 rank 的粗层近似逆
（以 P1 层为细层的全局粗校正，`coarse/cell_coarse.py` 模块文档）。

本机没有 MPI：集合通信用线程模拟（`tests/unit/_thread_comm.py`），紧凑空间取全局单元编号。
"""

import numpy as np

from autoflowcfd.core.fr_residual.jacobian.backend import select_rows
from autoflowcfd.core.fr_residual.jacobian.coupling import CouplingBlocks, CouplingGroup
from autoflowcfd.core.time_integration.implicit.coarse.cell_coarse import CellCoarseCorrection
from autoflowcfd.core.time_integration.implicit.coarse.global_coarse import GlobalCoarseCorrection
from autoflowcfd.core.time_integration.implicit.krylov.gmres import gmres_right
from autoflowcfd.fr.coarse_transfer import coarse_real_sps
from autoflowcfd.fr.native_padding import real_sps_per_cell, sps_width
from tests.unit._thread_comm import ThreadComm
from tests.unit.test_global_coarse_correction import _context

NV = 5
N_RANKS = 3
ORDER = 2


def _global_blocks(n, seed):
    """全四面体（`n` 个单元、P1 层每单元 4 个节点）：链 + 随机远邻的单元对，粗层块是对流扩散型（对角占优不强，
    块 Jacobi 式分解收敛慢）。"""
    rng = np.random.default_rng(seed)
    k = coarse_real_sps(ORDER)[1]
    pairs = {(c, c + 1) for c in range(n - 1)} | {(c + 1, c) for c in range(n - 1)}
    for _ in range(n):
        a, b = rng.integers(0, n, 2)
        if a != b:
            pairs |= {(int(a), int(b)), (int(b), int(a))}
    rows, cols = np.array(sorted(pairs), dtype=np.int64).T
    d = k * NV
    blocks = (-0.45 / k * np.ones((d, d)) * (np.arange(d)[:, None] % NV == np.arange(d)[None, :] % NV)
              + 0.02 * rng.normal(size=(rows.size, d, d)))
    deg = np.bincount(rows, minlength=n)
    diag = ((0.45 * deg + 0.01)[:, None, None] * np.eye(d)[None] + 0.02 * rng.normal(size=(n, d, d)))
    coupling = CouplingBlocks(groups=[CouplingGroup(False, False, rows, cols, blocks.astype(np.float32))])
    return diag.astype(np.float32), coupling


def _dense(diag, coupling, n, inv_dtau):
    k = coarse_real_sps(ORDER)[1]
    d = k * NV
    A = np.zeros((n * d, n * d))
    for c in range(n):
        A[c * d:(c + 1) * d, c * d:(c + 1) * d] = diag[c] + inv_dtau * np.eye(d)
    g = coupling.groups[0]
    for i, (r, y) in enumerate(zip(g.rows, g.cols)):
        A[r * d:(r + 1) * d, y * d:(y + 1) * d] += g.blocks[i]
    return A


def _partitioned(diag, coupling, n, dtau_value, with_global):
    npr, nte = real_sps_per_cell(ORDER)
    n_sps = sps_width(ORDER)
    parts = np.array_split(np.arange(n), N_RANKS)
    comm = ThreadComm(N_RANKS)
    empty = np.zeros((n, coarse_real_sps(ORDER)[0] * NV, coarse_real_sps(ORDER)[0] * NV), dtype=np.float32)[:0]

    def build(r):
        ids = parts[r]
        # 与装配器分布式分支同一拆分（`backend.py`）：紧凑空间取全局单元编号（全是四面体）
        dp, dt, inner, cross = select_rows((empty, diag, coupling), ids, 0, True)
        w = np.zeros((ids.size, n_sps))
        w[:, :nte] = 1.0 / nte
        ctx = _context(comm, r, ids, n) if with_global else None
        cc = CellCoarseCorrection(np.zeros(ids.size, dtype=bool), n_sps, npr, nte, w, ctx, np)
        cc.set_blocks(dp, dt, inner, cross if with_global else None)
        cc.build(np.full(ids.size * n_sps, float(dtau_value)))
        return dict(ids=ids, cc=cc)

    return comm, comm.run(build)


def _apply_all(comm, ranks, v, kmax, k):
    """各 rank 同时作用粗层近似逆（集合通信要求并发），`v` 是真实粗层行上的全局向量（全四面体、紧凑编号连续）。"""
    d = k * NV

    def act(r):
        ids = ranks[r]["ids"]
        padded = np.zeros((ids.size * kmax, NV))
        padded.reshape(ids.size, kmax * NV)[:, :d] = v.reshape(-1, d)[ids]
        return np.asarray(ranks[r]["cc"].op.apply(padded)).reshape(ids.size, kmax * NV)[:, :d]

    outs = comm.run(act)
    z = np.empty_like(v).reshape(-1, d)
    for r, rk in enumerate(ranks):
        z[rk["ids"]] = outs[r]
    return z.reshape(-1)


def test_multi_rank_coarse_level_is_a_global_correction_and_cuts_iterations():
    """多 rank：粗层近似逆是以 P1 层为细层的全局粗校正（跨 rank 粗块进全局粗矩阵），以它为预处理的 GMRES 迭代数少于
    各 rank 只解自己那一块。"""
    n = 90
    k = coarse_real_sps(ORDER)[1]
    kmax = max(coarse_real_sps(ORDER))
    diag, coupling = _global_blocks(n, 4)
    dtau = 100.0
    A = _dense(diag, coupling, n, 1.0 / dtau)
    b = np.random.default_rng(6).standard_normal(n * k * NV)
    iters = {}
    for tag, with_global in (("local", False), ("global", True)):
        comm, ranks = _partitioned(diag, coupling, n, dtau, with_global)
        assert all(isinstance(rk["cc"].op, GlobalCoarseCorrection) == with_global for rk in ranks)
        x, it, info, _ = gmres_right(lambda v: A @ v, b, lambda v: _apply_all(comm, ranks, v, kmax, k), rtol=1e-8,
                                     restart=300, max_iter=300, flexible=True)
        assert info == 0, (tag, it)
        iters[tag] = it
    assert iters["global"] < iters["local"], iters


def test_distributed_solver_with_coarse_tier_matches_single_machine(monkeypatch):
    """CPU 分布式（n_ranks=1）的隐式步在 `+cc` 档（把块 ILU 的内存估计抬高到放不下）同样装配粗层块：装配器分布式
    分支把粗层块按 rank 拆分，Newton 轨迹与单机一致（人工粘性开着，其标量耦合块也约化进粗层块）。"""
    from autoflowcfd.core.fr_residual.inviscid import conserved_to_primitive
    from autoflowcfd.core.mpi.distributed_solver import DistributedFRSolver
    from autoflowcfd.core.time_integration import TimeIntegrationScheme
    from autoflowcfd.core.time_integration.implicit.blocks import block_budget as bb
    from autoflowcfd.fr.operators import generate_fr_operators
    from tests.unit.test_artificial_viscosity_nk_analytic import H, LX, LZ, P, RHO, U_INF, _solver
    from tests.validation._channel_mesh import build_face_exact_ghost_provider

    # 只让解点层的块 ILU 放不下；粗校正的粗层（本算例 P1 细层：每单元一个节点）也按块 ILU 估内存，不受影响
    ilu_bytes = bb.estimate_ilu_bytes
    monkeypatch.setattr(bb, "estimate_ilu_bytes", lambda n_p, n_t, r_p, r_t, nv: (
        2 ** 60 if max(r_p, r_t) > 1 else ilu_bytes(n_p, n_t, r_p, r_t, nv)))
    # 规划按可用内存定预算（block_budget.py）；固定可用内存，档位不随机器当时的负载变化（另有大算例在跑、空闲
    # 内存低于余量 2 GiB 时预算为 0，两边都退回对角预处理，判据失去意义）
    from autoflowcfd.core.utils import system_memory

    monkeypatch.setattr(system_memory, "available_bytes", lambda xp: 16 * 2 ** 30)
    single = _solver()
    mesh = single.mesh
    bc = {n: {"type": "SYMMETRY"} for n in ("wall_bottom", "wall_top", "z_min", "z_max")}
    for n in ("x_min", "x_max"):
        bc[n] = {"type": "FARFIELD", "Q_free": [RHO, U_INF, 0.0, 0.0, P]}
    dist = DistributedFRSolver(
        mesh=mesh, ops=generate_fr_operators(1), face_connectivity=mesh.face_connectivity, n_ranks=1,
        order=1, turb_model_name="NONE",
        time_scheme=TimeIntegrationScheme.NEWTON_KRYLOV, mu_molecular=1.8e-5, rho_inf=RHO, vel_inf=U_INF,
        p_inf=P, bc_overrides=bc, artificial_viscosity_enabled=True)
    dist.local_solver.boundary_ghost_provider = build_face_exact_ghost_provider(mesh, LX, H, LZ, bc)
    n = mesh.n_cells
    dist.state.U[:n] = single.state.U
    dist.state.Q[:n] = conserved_to_primitive(np.asarray(single.state.U))
    for k in range(3):
        single.step(0.0)
        dist.step(0.0)
        a, b = dist._newton_last_info, single._newton_last_info
        assert a["gmres_iters"] == b["gmres_iters"], f"第 {k + 1} 步 GMRES 次数不同：{a} vs {b}"
    for s in (single, dist):
        cache = s._newton_block_precond
        assert cache.correction is not None and cache.correction.struct is not None, "没有走粗校正档"
    rel = np.abs(dist.state.U[:n] - single.state.U).max() / np.abs(single.state.U).max()
    assert rel < 1e-9, rel
