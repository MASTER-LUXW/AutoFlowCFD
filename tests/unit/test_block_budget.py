"""单元块预处理的内存预算与分档（`blocks/block_budget.py`）：两个缓存共享一个预算、按可用内存定档、缩短 GMRES 重启长度
换内存。"""

import numpy as np

from autoflowcfd.core.time_integration.implicit.blocks import block_budget as bb


def test_block_modes_share_one_budget_with_mean_flow_first():
    """平均流与湍流两个缓存共享一个预算，平均流优先（plate_demo P3 实测：各自按自己的上限选档时湍流 ILU
    8.38 GiB + 平均流单份 8.9 GiB 叠加 OOM）。"""
    sizes = (19872, 159365, 40, 20)                    # plate_demo P3
    single_mean = bb.block_mode_bytes("single", *sizes, 5)
    single_turb = bb.block_mode_bytes("single", *sizes, 2)
    assert bb.plan_block_modes(sizes, 5, 2, single_mean + single_turb) == ("single", "single")
    # 预算不够两者都放单份：平均流仍然拿到单份，湍流退回对角预处理
    assert bb.plan_block_modes(sizes, 5, 2, single_mean + single_turb - 1) == ("single", None)
    # 合计不超预算
    budget = 12 * 2 ** 30
    m, t = bb.plan_block_modes(sizes, 5, 2, budget)
    assert bb.block_mode_bytes(m, *sizes, 5) + bb.block_mode_bytes(t, *sizes, 2) <= budget
    # 层流：平均流独占预算
    assert bb.plan_block_modes(sizes, 5, 0, single_mean) == ("single", None)


def test_one_equation_turbulence_shares_the_budget():
    """SA（1 个湍流未知量）与 SST 一样在合计预算内：平均流按 1 个变量的湍流单份预留，两者合计不超预算。

    2026-10-15 以前按"湍流就是 2 个变量"写死：n_var=1 的湍流缓存走"不在合计预算内"的分支、独占全部预算，
    平均流给它预留的又是 2 个变量的单份——cube_demo 粗网格 SA P2 两个缓存合计 10.2 GiB（平均流两份 9.12 +
    湍流 ILU 1.07），只是恰好没超过写死的 11 GiB。"""
    sizes = (90649, 195744, 18, 10)                    # cube_demo 粗网格 P2（28.6 万单元）
    single_mean = bb.block_mode_bytes("single", *sizes, 5)
    single_sa = bb.block_mode_bytes("single", *sizes, 1)
    assert bb.plan_block_modes(sizes, 5, 1, single_mean + single_sa) == ("single", "single")
    for budget in (single_mean + single_sa, 6 * 2 ** 30, 9 * 2 ** 30, 11 * 2 ** 30, 40 * 2 ** 30):
        m, t = bb.plan_block_modes(sizes, 5, 1, budget)
        used = sum(bb.block_mode_bytes(mode, *sizes, n) for mode, n in ((m, 5), (t, 1)) if mode is not None)
        assert used <= budget, (budget, m, t)


def test_budget_follows_available_memory(monkeypatch):
    """预算 = 可用内存 − Krylov 基 − 残差求值工作数组 − 余量；可用内存少时降到单份而不是照样选最贵的档。

    cube_demo 粗网格 SA P2：写死的 11 GiB 选了平均流两份（9.12 GiB），第 2 步 GMRES 时进程 29.4 GB 内存不足。"""
    from autoflowcfd.core.time_integration.implicit.krylov.linear_solve import krylov_basis_bytes
    from autoflowcfd.core.time_integration.implicit.reductions import LocalReductions
    import autoflowcfd.core.utils.system_memory as sm

    red = LocalReductions()
    cip = np.arange(286393) < 90649                    # cube_demo 粗网格：9.06 万棱柱 + 19.6 万四面体
    sizes = (90649, 195744, 18, 10)
    real_entries = (90649 * 18 + 195744 * 10) * 6
    fixed = bb.RESIDUAL_WORK_FACTOR * 286393 * 27 * 6 * 8 + bb.MEMORY_HEADROOM
    # 平均流不是块 ILU 时它的预处理线性，只有 SA 那 1 列要存预处理向量（`gmres.py` 模块文档"部分灵活"）
    reserve = krylov_basis_bytes(real_entries, red, flexible=1 / 6) + fixed
    reserve_all = krylov_basis_bytes(real_entries, red, flexible=1.0) + fixed
    assert reserve < reserve_all

    def plan(available):
        monkeypatch.setattr(sm, "available_bytes", lambda xp: available)
        return bb.plan_block_memory(red, cip, 27, 18, 10, 5, 1)

    two_mean = bb.block_mode_bytes("two", *sizes, 5)
    ilu_sa = bb.block_mode_bytes("ilu", *sizes, 1)
    roomy = plan(reserve + two_mean + ilu_sa + 2 ** 30)
    assert (roomy.mean, roomy.turbulence) == ("two", "ilu") and roomy.reserve == reserve
    tight = plan(reserve + two_mean - 2 ** 30)
    assert tight.mean == "single" and tight.budget == two_mean - 2 ** 30
    assert plan(reserve // 2).budget == 0 and plan(reserve // 2).mean is None
    # 平均流放得下块 ILU 时它也变成非线性：按整份灵活预留
    ilu_mean = bb.block_mode_bytes("ilu", *sizes, 5)
    rich = plan(reserve_all + ilu_mean + ilu_sa + 2 ** 30)
    assert (rich.mean, rich.turbulence) == ("ilu", "ilu") and rich.reserve == reserve_all
    assert "可用" in roomy.describe() and "预留" in roomy.describe()


def test_small_problem_keeps_block_ilu_when_free_memory_is_below_the_headroom_cap(monkeypatch):
    """余量取 `MEMORY_HEADROOM` 与本次最多分配量中较小者（I-217）：小问题在系统空闲内存低于 2 GiB 时仍取块 ILU，
    档位不随机器上另一个大算例的内存占用而变。此前固定 2 GiB 余量，空闲 1.6 GiB 时 KB 级的块也被拒绝、退回对角
    预处理（跨后端逐步比对的测试因此偶发失败）。"""
    from autoflowcfd.core.time_integration.implicit.krylov.linear_solve import krylov_basis_bytes
    from autoflowcfd.core.time_integration.implicit.reductions import LocalReductions
    import autoflowcfd.core.utils.system_memory as sm

    red = LocalReductions()
    cip = np.arange(48) < 32
    for available in (int(1.6 * 2 ** 30), 64 * 2 ** 20):
        monkeypatch.setattr(sm, "available_bytes", lambda xp, a=available: a)
        p = bb.plan_block_memory(red, cip, 27, 18, 10, 5, 2)
        assert (p.mean, p.turbulence) == ("ilu", "ilu"), available
        allocation = (krylov_basis_bytes((32 * 18 + 16 * 10) * 7, red, flexible=1.0)
                      + bb.RESIDUAL_WORK_FACTOR * 48 * 27 * 7 * 8)
        assert allocation <= p.reserve <= 2 * allocation + bb.block_mode_bytes("ilu", 32, 16, 18, 10, 5) \
            + bb.block_mode_bytes("ilu", 32, 16, 18, 10, 2)


def test_available_memory_query_is_positive_and_below_physical():
    from autoflowcfd.core.utils.system_memory import available_bytes

    got = available_bytes(np)
    assert 0 < got < 2 ** 50


def test_restart_is_shortened_only_as_far_as_needed_to_fit_every_cache(monkeypatch):
    """湍流块差一点放不下单份时缩短 GMRES 重启长度换内存（只缩到刚好放得下）；缩到下限仍放不下则保持默认
    长度、退回对角预处理。Newton 步的重启长度按规划给出的上限截断。

    cube_demo 粗网格 SA P2：规划时可用 17.9 GiB，重启 60 时平均流单份之后湍流差 0.08 GiB 退回对角预处理。"""
    from autoflowcfd.core.time_integration.implicit.krylov.linear_solve import krylov_basis_bytes, krylov_restart
    from autoflowcfd.core.time_integration.implicit.reductions import LocalReductions
    import autoflowcfd.core.utils.system_memory as sm

    red = LocalReductions()
    cip = np.arange(286393) < 90649
    sizes = (90649, 195744, 18, 10)
    real_entries = (90649 * 18 + 195744 * 10) * 6
    fixed = bb.RESIDUAL_WORK_FACTOR * 286393 * 27 * 6 * 8 + bb.MEMORY_HEADROOM
    single_mean = bb.block_mode_bytes("single", *sizes, 5)
    single_sa = bb.block_mode_bytes("single", *sizes, 1)
    default_m = krylov_restart(real_entries, red, flexible=1.0, itemsize=4)

    def plan(available):
        monkeypatch.setattr(sm, "available_bytes", lambda xp: int(available))
        return bb.plan_block_memory(red, cip, 27, 18, 10, 5, 1)

    # 默认重启长度下差 1 MiB：缩一档就放得下
    short_by = krylov_basis_bytes(real_entries, red, flexible=1 / 6) + fixed + single_mean + single_sa - 2 ** 20
    p = plan(short_by)
    assert p.mean == "single" and p.turbulence is not None     # 缩一档腾出的内存够湍流取更好的档
    assert p.restart_cap == default_m - bb.RESTART_STEP and "重启长度缩到" in p.describe()
    assert krylov_restart(real_entries, red, flexible=1 / 6, itemsize=4, cap=p.restart_cap) == p.restart_cap
    # 缩到下限也放不下：保持默认长度
    floor = krylov_basis_bytes(real_entries, red, flexible=1 / 6, restart=bb.RESTART_FLOOR_FOR_BLOCKS) + fixed
    hopeless = plan(floor + single_mean - 2 ** 20)
    assert hopeless.restart_cap is None and (hopeless.mean is None or hopeless.turbulence is None)
    # 放得下时不缩
    assert plan(short_by + 2 ** 30).restart_cap is None


def test_restart_is_shortened_to_fit_the_coarse_correction(monkeypatch):
    """平均流放不下粗校正时同样缩短重启长度换内存（cube_demo 粗网格 SA P2 规划时可用 20.04 GiB：重启 60 时预算
    7.41 GiB，放不下单份 + 粗校正 + 湍流块 ILU 的 9.43 GiB）；缩到下限仍放不下则保持默认长度、不带粗校正。"""
    from autoflowcfd.core.time_integration.implicit.reductions import LocalReductions
    import autoflowcfd.core.utils.system_memory as sm

    red = LocalReductions()
    cip = np.arange(286393) < 90649
    gib = 2 ** 30

    def plan(available, mean_coarse=True):
        monkeypatch.setattr(sm, "available_bytes", lambda xp: int(available * gib))
        return bb.plan_block_memory(red, cip, 18, 18, 10, 5, 1, mean_coarse=mean_coarse)

    assert plan(20.04, mean_coarse=False).restart_cap is None
    p = plan(20.04)
    assert p.mean == "single+cc" and p.turbulence == "ilu"
    assert bb.RESTART_FLOOR_FOR_BLOCKS <= p.restart_cap < 60
    assert plan(30.0).restart_cap is None and plan(30.0).mean.endswith(bb.COARSE_SUFFIX)
    hopeless = plan(17.5)
    assert hopeless.restart_cap is None and hopeless.mean == "single"


def test_joint_planning_keeps_turbulence_ilu_over_a_mean_flow_upgrade():
    """两档联合选取：湍流块 ILU 优先于平均流从单份升到两份（2026-10-24 实测：cube_demo 粗网格 SA P2 同一状态，
    平均流两份 + 湍流两份每步 GMRES 59~71 次，平均流单份 + 湍流块 ILU 20~35 次；此前"平均流先取最好一档"在可用
    预算 9.54 GiB 时选成前者）。平均流档位类别（块 ILU > 粗校正 > 块 Jacobi）仍排在湍流之前。"""
    sizes = (90649, 195744, 18, 10)                    # cube_demo 粗网格 P2
    gib = 2 ** 30
    assert bb.plan_block_modes(sizes, 5, 1, int(9.54 * gib)) == ("single", "ilu")
    assert bb.plan_block_modes(sizes, 5, 1, int(9.54 * gib), mean_coarse=True) == ("single+cc", "ilu")
    # 两份 + 粗校正放得下但挤掉湍流块 ILU 时取单份 + 粗校正 + 湍流块 ILU
    two_cc, turb_ilu = bb.block_mode_bytes("two+cc", *sizes, 5), bb.block_mode_bytes("ilu", *sizes, 1)
    assert bb.plan_block_modes(sizes, 5, 1, two_cc + turb_ilu - 1, mean_coarse=True) == ("single+cc", "ilu")
    assert bb.plan_block_modes(sizes, 5, 1, two_cc + turb_ilu, mean_coarse=True) == ("two+cc", "ilu")
    # 平均流档位类别优先：块 ILU 放得下就用，哪怕湍流只能单份
    mean_ilu, turb_single = bb.block_mode_bytes("ilu", *sizes, 5), bb.block_mode_bytes("single", *sizes, 1)
    assert bb.plan_block_modes(sizes, 5, 1, mean_ilu + turb_single, mean_coarse=True) == ("ilu", "single")
