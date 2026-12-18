"""时间精确的显式推进（瞬态命令的 rk3 档，`core/time_integration/time_accurate.py`）。

修复前：瞬态命令默认 rk3，走的是稳态的逐单元局部时间步——忽略 `--dt`，各单元推进的物理时间不同，结果不是
时间精确解；全场同一步长只在验证算例里靠替换求解器方法实现。现在每个物理步切成全场同步长的子步
（子步长 = min(剩余时间, 全场显式稳定步长)），最后一个子步恰好落在 t + dt；固定 CFL、关低马赫预处理。
"""

import numpy as np
import pytest

from autoflowcfd.core.freestream_defaults import MU_MOLECULAR, P_INF, RHO_INF, VEL_INF
from autoflowcfd.core.time_integration import TimeIntegrationScheme
from autoflowcfd.core.time_integration.time_accurate import advance, configure_time_stepping
from tests.unit.test_gpu_solver_order_continuation import _patch_gpu_modules  # noqa: F401（自动夹具）
from tests.validation._channel_mesh import build_channel_mesh_prism

LX, H, LZ = 0.4, 0.1, 0.08
_BC = {"x_min": "VELOCITY_INLET", "x_max": "PRESSURE_OUTLET", "wall_bottom": "WALL", "wall_top": "WALL",
       "z_min": "SYMMETRY", "z_max": "SYMMETRY"}


def _mesh(order):
    m = build_channel_mesh_prism(order, 3, 3, 2, LX, H, LZ)
    m.boundary_bc_types = dict(_BC)
    return m


def _perturbed(solver, seed=5):
    rng = np.random.default_rng(seed)
    U = solver.state.U.copy()
    U[..., 1:4] += 2.0 * rng.standard_normal(U[..., 1:4].shape) * U[..., :1]
    return U


def _cpu(order=1, **kw):
    from autoflowcfd.core.fr_solver import FRSolver

    s = FRSolver(mesh=_mesh(order), order=order, turb_model_name="NONE", time_scheme=TimeIntegrationScheme.SSP_RK3,
                 vel_inf=30.0, rho_inf=RHO_INF, p_inf=P_INF, mu_molecular=MU_MOLECULAR, **kw)
    s.order_continuation_enabled = False
    return s


def test_substeps_are_uniform_and_land_exactly_on_t_plus_dt():
    """子步各自全场同一步长、总和恰为 dt；结果与"逐子步把局部步长换成全场同一值"的独立实现逐位相同。"""
    a = _cpu(time_accurate=True)
    b = _cpu(adaptive_cfl=False, low_mach_precond=False)      # 独立参照：同一固定 CFL 的普通显式步
    U0 = _perturbed(a)
    for s in (a, b):
        s.state.U = U0.copy()
        s.state._update_primitives()
    h0 = float(a._compute_local_time_step().min())
    dt = 2.6 * h0

    taken = []
    orig_step = a.step

    def recording_step(d):
        out = orig_step(d)
        taken.append(a._ta_h)
        return out
    a.step = recording_step
    advance(a, dt)
    assert len(taken) == a.last_substeps >= 3
    assert sum(taken) == pytest.approx(dt, rel=1e-13)
    assert all(h <= dt for h in taken)

    # 参照：每个子步用同一个 h，局部步长函数换成返回常数场
    remaining = dt
    orig_dt = b._compute_local_time_step
    for h_ref in taken:
        stable = float(orig_dt().min())
        assert min(remaining, stable) == pytest.approx(h_ref, rel=1e-14)
        b._compute_local_time_step = (lambda h: (lambda return_physical_too=False, nu_av=None: (
            (np.full_like(orig_dt(), h),) * 2 if return_physical_too else np.full_like(orig_dt(), h))))(h_ref)
        b.step(h_ref)
        b._compute_local_time_step = orig_dt
        remaining -= h_ref
    np.testing.assert_array_equal(a.state.U, b.state.U)


def test_time_accurate_mode_fixes_cfl_and_disables_preconditioning():
    s = _cpu(time_accurate=True, cfl_start=0.02)
    assert s._cfl_controller is None and s.fixed_cfl_number == pytest.approx(0.02)
    assert not s.low_mach_precond_enabled


def test_time_accurate_needs_an_explicit_scheme():
    class Stub:
        pass
    with pytest.raises(ValueError, match="显式"):
        configure_time_stepping(Stub(), TimeIntegrationScheme.DUAL_TIME, time_accurate=True)


def test_single_gpu_matches_cpu():
    """单 GPU（numpy 替身）的时间精确推进与 CPU 子步数相同、状态一致到舍入。"""
    from autoflowcfd.core.gpu.solver.gpu_solver import GPUFRSolver

    cpu = _cpu(time_accurate=True)
    gpu = GPUFRSolver(mesh=_mesh(1), order=1, turb_model_name="NONE", time_scheme=TimeIntegrationScheme.SSP_RK3,
                      vel_inf=30.0, time_accurate=True, rho_inf=RHO_INF, p_inf=P_INF, mu_molecular=MU_MOLECULAR)
    gpu.order_continuation_enabled = False
    U0 = _perturbed(cpu)
    cpu.state.U = U0.copy()
    cpu.state._update_primitives()
    gpu.U_gpu = U0.copy()
    gpu._update_primitives_gpu()
    dt = 2.6 * float(cpu._compute_local_time_step().min())
    advance(cpu, dt)
    advance(gpu, dt)
    assert gpu.last_substeps == cpu.last_substeps
    scale = np.abs(cpu.state.U).max(axis=(0, 1))
    assert (np.abs(np.asarray(gpu.U_gpu) - cpu.state.U) / scale).max() < 1e-11


def test_residual_norm_is_rms_over_real_dofs_and_matches_across_backends():
    """监控残差范数（I-99）：真实自由度上的 RMS（此前单机/单 GPU 含填充槽位，CPU 分布式是不除自由度数的 L2），
    CPU 单机、单 GPU 与 CPU 分布式给出同一个值。"""
    from autoflowcfd.core.fr_residual.inviscid import conserved_to_primitive
    from autoflowcfd.core.gpu.solver.gpu_solver import GPUFRSolver
    from autoflowcfd.core.mpi.distributed_solver import DistributedFRSolver
    from autoflowcfd.fr.native_padding import real_row_mask
    from tests.unit.test_fr_residual_inviscid import _build_synthetic_mixed_mesh

    order = 2
    mesh = _build_synthetic_mixed_mesh(order)
    kw = dict(turb_model_name="NONE", time_scheme=TimeIntegrationScheme.SSP_RK3, adaptive_cfl=False,
              low_mach_precond=False, rho_inf=RHO_INF, vel_inf=VEL_INF, p_inf=P_INF, mu_molecular=MU_MOLECULAR)
    cpu = __import__("autoflowcfd.core.fr_solver", fromlist=["FRSolver"]).FRSolver(mesh, order=order, **kw)
    gpu = GPUFRSolver(mesh=mesh, order=order, **kw)
    dist = DistributedFRSolver(mesh=mesh, ops=mesh.operators, face_connectivity=mesh.face_connectivity, n_ranks=1,
                               order=order, **kw)
    for s in (cpu, gpu):
        s.order_continuation_enabled = False
    U0 = _perturbed(cpu, seed=9)
    cpu.state.U = U0.copy()
    cpu.state._update_primitives()
    gpu.U_gpu = U0.copy()
    gpu._update_primitives_gpu()
    n = mesh.n_cells
    dist.state.U[:n] = U0
    dist.state.Q[:n] = conserved_to_primitive(U0[..., :5])

    r_cpu = cpu.step(1e-6)
    mask = real_row_mask(np.arange(n) < mesh.n_prism_cells, U0.shape[1], order)
    rows = cpu.state.dU_dt.reshape(-1, 5)
    from autoflowcfd.core.fr_solver.residual_diagnostics import _reference_scales

    per_eq = np.sqrt(np.mean(rows[mask] ** 2, axis=0))
    scaled = per_eq / _reference_scales(cpu.freestream, 5)
    assert r_cpu == pytest.approx(float(np.sqrt(np.mean(scaled ** 2))), rel=1e-14)
    assert mask.sum() < mask.size                    # 网格含四面体，确有填充槽位被排除
    assert gpu.step(1e-6) == pytest.approx(r_cpu, rel=1e-11)
    assert dist.step(1e-6) == pytest.approx(r_cpu, rel=1e-11)


def _fake_explicit(h):
    """只有子步机制的替身：每个子步取 min(剩余, h)。"""
    from types import SimpleNamespace

    s = SimpleNamespace(time_accurate=True, fixed_cfl_number=0.03, time_integrator=SimpleNamespace(current_time=0.0))

    def step(remaining):
        s._ta_h = min(remaining, h)
        return 1.0
    s.step = step
    return s


@pytest.fixture
def log_records():
    from loguru import logger

    records = []
    hid = logger.add(lambda m: records.append((m.record["level"].name, m.record["message"])), level="INFO")
    yield records
    logger.remove(hid)


def test_first_physical_step_reports_the_substep_count_and_warns_when_explicit_is_hopeless(log_records):
    """子步数由最小单元的显式稳定条件决定、与 --dt 无关，物理步监控行要等整步结束（2026-12-18：cube_demo 79 万单元
    P2 DDES，h = 5.6e-9 s、每个物理步 1791 个子步、约 19 小时没有任何输出）。第一个子步之后报告，达到
    SUBSTEP_WARNING 告警并指向 dual-time；只报告一次。"""
    from autoflowcfd.core.time_integration.time_accurate import SUBSTEP_WARNING

    s = _fake_explicit(1e-3)
    advance(s, 2.0)
    advance(s, 2.0)
    reports = [(lvl, msg) for lvl, msg in log_records if "显式子步长" in msg]
    assert len(reports) == 1 and s.last_substeps == 2000 >= SUBSTEP_WARNING
    assert reports[0][0] == "WARNING" and "约需 2000 个子步" in reports[0][1] and "dual-time" in reports[0][1]


def test_few_substeps_are_reported_as_info(log_records):
    advance(_fake_explicit(0.1), 0.4)
    reports = [(lvl, msg) for lvl, msg in log_records if "显式子步长" in msg]
    assert len(reports) == 1 and reports[0][0] == "INFO" and "约需 4 个子步" in reports[0][1]


def test_long_physical_steps_report_progress(log_records, monkeypatch):
    from autoflowcfd.core.time_integration import time_accurate

    monkeypatch.setattr(time_accurate, "PROGRESS_INTERVAL_S", 0.0)
    advance(_fake_explicit(0.25), 1.0)
    progress = [msg for _, msg in log_records if "物理步内第" in msg]
    assert len(progress) == 4 and "100.00%" in progress[-1]
