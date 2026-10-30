"""WMLES 壁面模型（`core/turbulence/wall_model/`）。

修复前：壁面模型的输入（速度与壁距）外插到壁面通量点本身——壁距在壁面上约为 0、被 1e-8 下限托住，
y+ 极小，Spalding 律退化为 u+ = y+，tau_w = mu U / 1e-8，等于刚性罚项的伪无滑移；且对 SLIP_WALL（隧道壁、
远场滑移面）同样施加壁面剪应力。现在：匹配点取在 owner 单元形心高度（Kawai & Larsson 2012），只作用于物理
无滑移壁面，不需要壁距场。
"""

from tests.unit._boundary_physics import ghost_provider
import math

import numpy as np
import pytest

from autoflowcfd.core.turbulence.wall_model.law import (
    KAPPA, B_LOG, solve_u_plus, spalding_y_plus, wall_shear_stress, wall_shear_stress_linearization,
)

LX, H, LZ = 0.4, 0.1, 0.08
NY = 3
U0, RHO, MU = 30.0, 1.2, 1.8e-5


# ---------------------------------------------------------------- 壁面律

def test_spalding_solve_accuracy():
    re = np.concatenate([[0.0], np.logspace(-8, 13, 300)])
    u, n_bad = solve_u_plus(np, re)
    assert n_bad == 0
    y, _ = spalding_y_plus(np, u)
    np.testing.assert_allclose((u * y)[1:], re[1:], rtol=1e-12)
    assert u[0] == 0.0


def test_spalding_limits():
    """粘性底层 u+ = y+；对数层趋于 u+ = ln(y+)/kappa + B。Spalding 式与对数律之差是 u+ 与指数展开前四项，
    相对量约 (kappa u+)^3 / 6 / e^(kappa u+)：y+ = 1e4 处 1e-3、1e6 处 1e-4。"""
    u = np.array([1e-3, 1e-2])
    y, _ = spalding_y_plus(np, u)
    np.testing.assert_allclose(y, u, rtol=1e-6)
    for y_plus, rel in ((1e4, 2e-3), (1e6, 2e-4)):
        u_log = np.log(y_plus) / KAPPA + B_LOG
        y_spalding, _ = spalding_y_plus(np, np.array([u_log]))
        assert y_spalding[0] == pytest.approx(y_plus, rel=rel)


def _exact_tail(x: float) -> float:
    """`e^x - 1 - x - x^2/2 - x^3/6` 的独立参照（级数逐项求和，小 x 上没有相消）。"""
    term = x ** 4 / 24.0
    terms = [term]
    for n in range(5, 40):
        term *= x / n
        terms.append(term)
    return math.fsum(terms)


@pytest.mark.parametrize("x", [1e-20, 1e-16, 1e-10, 1e-5, 1e-3, 9.99e-3, 1.001e-2, 0.05, 0.3, 1.0])
def test_spalding_tail_is_accurate_at_small_arguments(x):
    """小 u+ 上 y+ 相对精度到机器精度，且展开与直接相减在分界处连续。"""
    u = np.array([x / KAPPA])
    y_plus, _ = spalding_y_plus(np, u, KAPPA, B_LOG)
    want = float(u[0]) + math.exp(-KAPPA * B_LOG) * _exact_tail(x)
    assert abs(float(y_plus[0]) - want) <= 4e-16 * want


def test_solve_u_plus_covers_the_whole_range_of_re_y():
    """切向速度只剩舍入的壁面点（钝体迎风面，Re_y 低到 1e-29）与其余点同样解到相对精度，不报未收敛。"""
    re_y = 10.0 ** np.linspace(-300, 12, 6241)
    u, n_bad = solve_u_plus(np, re_y)
    assert n_bad == 0
    y_plus, _ = spalding_y_plus(np, u)
    assert np.max(np.abs(u * y_plus - re_y) / re_y) < 1e-12
    tiny = re_y < 1e-14
    np.testing.assert_allclose(u[tiny], np.sqrt(re_y[tiny]), rtol=1e-14)


def test_solve_u_plus_exact_perfect_squares_do_not_jump():
    """初值 sqrt(Re_y) 恰为精确根（g = 0，步长为零）：不能按"落在区间外"跳到区间中点。"""
    re_y = 4.0 ** -np.arange(20.0, 300.0)
    u, n_bad = solve_u_plus(np, re_y)
    assert n_bad == 0
    np.testing.assert_array_equal(u, np.sqrt(re_y))


def test_solve_u_plus_does_not_depend_on_the_batch():
    """一批里混有收敛慢的点时，已收敛的点继续迭代也不被弹开。"""
    rng = np.random.default_rng(4)
    re_y = np.concatenate([10.0 ** rng.uniform(-40, 12, 20000), np.zeros(10)])
    rng.shuffle(re_y)
    u_all, n_bad = solve_u_plus(np, re_y)
    assert n_bad == 0
    pick = rng.integers(0, re_y.size, 300)
    single = np.array([solve_u_plus(np, re_y[[k]])[0][0] for k in pick])
    np.testing.assert_allclose(u_all[pick], single, rtol=1e-13)


def test_roundoff_tangential_velocity_gives_viscous_sublayer_stress():
    """切向速度是舍入量级（迎风面均匀来流）：剪应力就是粘性底层 mu U / y，线性化同样有限。"""
    y, rho, mu = 1e-3, 1.225, 1.8e-5
    u_t = np.array([[1e-31, 0.0, 0.0], [0.0, 4e-15, 0.0], [0.0, 0.0, 0.0], [3e-28, -4e-28, 0.0]])
    n = u_t.shape[0]
    tau, y_plus = wall_shear_stress(np, u_t, np.full(n, y), np.full(n, rho), np.full(n, mu / rho))
    np.testing.assert_allclose(tau, -mu / y * u_t, rtol=1e-13, atol=0.0)
    assert np.all(np.isfinite(y_plus))
    tau2, dtau_du, dtau_drho = wall_shear_stress_linearization(np, u_t, np.full(n, y), np.full(n, rho), mu)
    np.testing.assert_allclose(tau2, tau, rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(dtau_du, np.broadcast_to(-mu / y * np.eye(3), (n, 3, 3)), rtol=1e-10,
                               atol=1e-14 * mu / y)
    assert np.all(np.isfinite(dtau_drho))


def test_traction_opposes_tangential_velocity_and_recovers_u_tau():
    u_t = np.array([[3.0, 4.0, 0.0]])
    tau, y_plus = wall_shear_stress(np, u_t, np.array([2e-3]), np.array([1.2]), np.array([1.5e-5]))
    assert np.dot(tau[0], u_t[0]) < 0.0
    assert np.allclose(np.cross(tau[0], u_t[0]), 0.0)
    u_plus = 5.0 / np.sqrt(np.linalg.norm(tau[0]) / 1.2)
    y_check, _ = spalding_y_plus(np, np.array([u_plus]))
    assert y_check[0] == pytest.approx(y_plus[0], rel=1e-10)


def test_buffer_layer_point_recovers_true_u_tau():
    """由已知 u_tau 在缓冲层（y+ = 12）构造匹配点速度，壁面律反解回同一个 u_tau。"""
    nu, u_tau, y_plus = 1.5e-5, 0.8, 12.0
    y = y_plus * nu / u_tau
    from scipy.optimize import brentq

    u_plus = brentq(lambda up: spalding_y_plus(np, np.array([up]))[0][0] - y_plus, 1e-6, 50.0, xtol=1e-14)
    U = u_plus * u_tau
    tau, _ = wall_shear_stress(np, np.array([[U, 0.0, 0.0]]), np.array([y]), np.array([1.0]), np.array([nu]))
    assert np.sqrt(-tau[0, 0]) == pytest.approx(u_tau, rel=1e-10)


# ---------------------------------------------------------------- 匹配点与残差

def _channel(order, top_is_slip=True):
    from autoflowcfd.core.fr_operators.face_kernels import get_flat_face_geometry
    from tests.validation._channel_mesh import build_channel_mesh_prism, build_face_exact_ghost_provider

    mesh = build_channel_mesh_prism(order, nx=3, ny=NY, nz=2, Lx=LX, H=H, Lz=LZ)
    bc = {n: {"type": "SYMMETRY"} for n in ("z_min", "z_max", "x_min", "x_max")}
    bc["wall_bottom"] = {"type": "WALL", "is_no_slip": False, "physical_no_slip": True}
    bc["wall_top"] = {"type": "WALL", "is_no_slip": False, "physical_no_slip": not top_is_slip}
    provider = build_face_exact_ghost_provider(mesh, LX, H, LZ, bc)
    return mesh, get_flat_face_geometry(mesh, mesh.operators), provider


def _linear_profile_U(mesh):
    """u = U0 y / H、rho 常数的守恒变量（能量列与本模型无关，取正值即可）。"""
    X = np.asarray(mesh.sps_coords)
    U = np.zeros(X.shape[:2] + (5,))
    U[..., 0] = RHO
    U[..., 1] = RHO * U0 * X[..., 1] / H
    U[..., 4] = 101325.0 / 0.4
    return U


@pytest.mark.parametrize("order", [0, 1, 2])
def test_matching_points_sit_at_owner_centroid_height(order):
    from autoflowcfd.core.turbulence.wall_model.model import EquilibriumWallModel

    mesh, flat, provider = _channel(order)
    m = EquilibriumWallModel().matching(np, mesh, flat, provider)
    assert m is not None and m.face.size > 0
    # 只有下壁（物理无滑移）；上壁是滑移壁，不施加壁面模型
    centers = np.asarray(mesh.face_connectivity.center)[m.face]
    assert np.allclose(centers[:, 1], 0.0)
    X = np.asarray(mesh.sps_coords)
    if order >= 1:
        x_m = np.einsum('ks,ksd->kd', m.E_m, X[m.owner])
        # 下壁法向 -y：匹配点 = 通量点 + h_wm * y_hat，y 坐标即 h_wm
        np.testing.assert_allclose(x_m[:, 1], m.h_wm, rtol=1e-10, atol=1e-14)
    # 均匀分层的棱柱：首层单元形心高度 = 首层厚度的一半
    np.testing.assert_allclose(m.h_wm, 0.5 * H / NY, rtol=1e-9)


@pytest.mark.parametrize("order", [1, 2])
def test_linear_profile_traction_uses_matching_velocity(order):
    """匹配点速度 = U0 h_wm / H，牵引等于壁面律在 (U(h_wm), h_wm) 处的值。"""
    from autoflowcfd.core.turbulence.wall_model.model import EquilibriumWallModel

    mesh, flat, provider = _channel(order)
    m, tau = EquilibriumWallModel().traction(np, mesh, flat, provider, _linear_profile_U(mesh), MU)
    u_m = U0 * m.h_wm / H
    ref, _ = wall_shear_stress(np, np.stack([u_m, 0 * u_m, 0 * u_m], axis=-1), m.h_wm, RHO + 0 * u_m, MU / RHO)
    np.testing.assert_allclose(tau, ref, rtol=1e-10)
    assert np.all(tau[:, 0] < 0.0)


def test_slip_walls_get_no_wall_model():
    from autoflowcfd.core.turbulence.wall_model.model import EquilibriumWallModel

    both = EquilibriumWallModel().matching(np, *_channel(1, top_is_slip=False))
    bottom_only = EquilibriumWallModel().matching(np, *_channel(1, top_is_slip=True))
    assert both.face.size == 2 * bottom_only.face.size


@pytest.mark.parametrize("order", [0, 1, 2])
def test_residual_correction_is_conservative_momentum_only(order):
    """修正只在动量分量；按解点积分权重对全域积分等于 sum A tau_w（壁面传给流体的动量，逐位守恒）。"""
    from autoflowcfd.core.turbulence.wall_model.model import EquilibriumWallModel

    mesh, flat, provider = _channel(order)
    U = _linear_profile_U(mesh)
    model = EquilibriumWallModel()
    corr = model.residual_correction(np, mesh, flat, provider, U, MU)
    m, tau = model.traction(np, mesh, flat, provider, U, MU)
    assert not corr[..., 0].any() and not corr[..., 4].any()
    from autoflowcfd.fr.native_padding import sp_integration_weights

    n_cells, n_sps = U.shape[:2]
    det = np.asarray(mesh.jacobians["det_jacs"]).reshape(n_cells, n_sps)
    W = sp_integration_weights(det, np.arange(n_cells) < mesh.n_prism_cells, order)
    total = np.einsum('cs,csd->d', W, corr[..., 1:4])
    expected = np.sum(m.area[:, None] * tau, axis=0)
    np.testing.assert_allclose(total, expected, rtol=1e-12, atol=1e-14 * np.abs(expected).max())


def test_native_tet_wall_face():
    """四面体 owner 的壁面通量点：匹配点反解走原生四面体节点基，修正有限、只落在该单元。"""
    from autoflowcfd.core.fr_operators.face_kernels import get_flat_face_geometry
    from autoflowcfd.core.fr_residual.inviscid import primitive_to_conserved
    from autoflowcfd.core.turbulence.wall_model.model import EquilibriumWallModel
    from autoflowcfd.fr.operators import generate_fr_operators
    from tests.unit._boundary_groups import tag_wall_cells
    from tests.unit.test_fr_residual_inviscid import _build_synthetic_mixed_mesh

    order = 2
    mesh = _build_synthetic_mixed_mesh(order)
    ops = generate_fr_operators(order)
    fc = mesh.face_connectivity
    tet_faces = np.nonzero(fc.is_boundary & (fc.owner_cell >= mesh.n_prism_cells))[0]
    wall_cell = int(fc.owner_cell[tet_faces[0]])
    tag_wall_cells(mesh, [wall_cell])
    provider = ghost_provider(mesh, {"rho_inf": RHO, "vel_inf": U0, "p_inf": 101325.0}, "WMLES", wall_modelled=True)
    U = np.tile(primitive_to_conserved(np.array([RHO, U0, 5.0, -3.0, 101325.0])),
                (mesh.n_cells, mesh.n_sps_per_cell, 1))
    model = EquilibriumWallModel()
    corr = model.residual_correction(np, mesh, get_flat_face_geometry(mesh, ops), provider, U, MU)
    assert corr is not None and np.all(np.isfinite(corr))
    others = np.arange(mesh.n_cells) != wall_cell
    assert not corr[others].any()
    assert np.any(corr[wall_cell, :, 1:4] != 0.0)
    m = model.matching(np, mesh, get_flat_face_geometry(mesh, ops), provider)
    assert np.all(m.h_wm > 0.0) and np.all(m.owner == wall_cell)


def _host(mesh, provider, U, wmles):
    import types

    from autoflowcfd.core.fr_residual.inviscid import conserved_to_primitive

    return types.SimpleNamespace(
        mesh=mesh, ops=mesh.operators, boundary_ghost_provider=provider, wall_model=wmles, mu_molecular=MU,
        freestream={"mach_ref": 0.1, "p_inf": 101325.0},
        state=types.SimpleNamespace(U=U, Q=conserved_to_primitive(U)),
        _get_turbulent_viscosity_field=lambda: None)


def test_wall_forces_use_wall_model_traction():
    """壁面力积分：物理无滑移壁面的摩擦来自壁面模型牵引（物体受力 -sum A tau_w），与残差同一个；滑移镜像的
    粘性公共通量在壁面上没有切向分量。"""
    from autoflowcfd.core.turbulence.wall_model.model import EquilibriumWallModel
    from autoflowcfd.postprocess.wall_forces import sample_wall, wall_group_codes

    mesh, flat, provider = _channel(1)
    U = _linear_profile_U(mesh)
    codes = list(wall_group_codes(provider))
    with_model = sample_wall(_host(mesh, provider, U, EquilibriumWallModel()), codes)
    without = sample_wall(_host(mesh, provider, U, None), codes)
    m, tau = EquilibriumWallModel().traction(np, mesh, flat, provider, U, MU)
    friction = with_model.force_viscous.sum(axis=0) - without.force_viscous.sum(axis=0)
    np.testing.assert_allclose(friction, -np.sum(m.area[:, None] * tau, axis=0), rtol=1e-12)
    assert abs(without.force_viscous[:, 0].sum()) < 1e-12 * abs(friction[0])
    assert friction[0] > 0.0                       # 流向 +x 的剪切把物体往 +x 拖


def test_default_force_groups_exclude_slip_walls():
    from autoflowcfd.postprocess.wall_forces import wall_group_codes

    _, _, provider = _channel(1, top_is_slip=True)
    assert sorted(wall_group_codes(provider).values()) == ["wall_bottom"]
    assert sorted(wall_group_codes(provider, ["wall_top"]).values()) == ["wall_top"]
