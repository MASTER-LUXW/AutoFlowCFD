"""AutoFlowCFD V2.0 - 单元块预处理的内存预算与分档（平均流与湍流两个缓存共享）。

档位偏好：块 ILU（对角块 + 逆 + 面邻居耦合块）> 块 Jacobi 两份（`J_cc` 与逆）> 单份
（冻结 dtau，`block_jacobi.py` 模块文档"内存"）> 不装配（对角预处理）。块 ILU 档多层预处理的粗层
（`coarse/`）只有单元均值量级的未知量，不进预算。

P>=1 平均流（`mean_coarse`）在块 ILU 与两份之间另有两档"两份 / 单份 + 叠加性粗校正"（`two+cc`、`single+cc`，
`coarse/cell_coarse.py`）：粗校正在大 CFL 下把块 Jacobi 停滞的线性求解变成可解（模块文档有数据），比块 Jacobi
两份与单份之间的差别大得多，所以单份 + 粗校正排在两份之前。它的内存（`estimate_cell_coarse_bytes`）是 P1 层的块
ILU 加节点层，P2 以上不随阶数增长。

## 预算按实际可用内存定（2026-10-15）

合计预算 = 规划时本 rank 可用内存（`core/utils/system_memory.py`）− 之后还要分配的其余部分：

* Krylov 基：按 `linear_solve.py::krylov_basis_bytes` 给出（重启长度、灵活模式、单精度存储都在那里定；需要存
  预处理向量的列按所选档位定，见 `plan_block_memory`）；
* 残差求值与 Newton 步工作数组：`RESIDUAL_WORK_FACTOR` 个按统一槽位存的 float64 状态数组；
* 余量：操作系统与其余进程的波动，取 `MEMORY_HEADROOM` 与本次最多要分配的量（Krylov 基 + 工作数组 + 两个缓存都取
  最好一档）中较小者——防的是这次分配把机器压到换页，风险与分配量同阶。2026-10-22（I-217）以前固定 2 GiB：小问题
  的块只要 KB 级内存，系统空闲内存一低于 2 GiB 就整体退回对角预处理（大 CFL 下 GMRES 迭代数显著上升），同一算例
  的线性求解路径随机器当时的空闲内存而变（跨后端逐步比对的测试在机器另有大算例运行时因此偶发失败：两个求解器
  先后规划时可用内存 1.6~2.15 GiB，一个得到块 ILU、一个得到对角预处理）。大算例的分配量远超 2 GiB，余量不变。

此前是写死的 11 GiB（按 plate_demo P3 在 31.5 GB 机器上的一次实测定的），不看求解器其余部分占了多少：
cube_demo 粗网格（28.6 万单元：9.06 万棱柱 + 19.6 万四面体）SA P2 平均流选了"两份块 Jacobi"（9.12 GiB），加上湍流块 ILU 1.07 GiB、
常驻约 8.5 GiB、Krylov 基约 7.7 GiB、残差求值瞬时约 3.8 GiB，第 2 步 GMRES 时进程 29.4 GB、内存不足；
"单份"档（4.56 GiB）放得下。在大内存机器上，写死的上限又把本可以用块 ILU 的算例压在更弱的档上。

档位只影响线性求解的迭代数，不影响收敛到的解；可用内存随机器负载变化时档位可能不同，所选档与预算
在日志里写明。

## 两个缓存共享一个预算

两个缓存的档位联合选取（`plan_block_modes`，两个缓存由调用方一次规划）：在预算内枚举全部组合，按下列次序
逐项比较取最好的一组——

1. 平均流有块预处理；2. 湍流有块预处理（给湍流留出单份优先于平均流升档）；
3. 平均流档位类别：块 ILU > 粗校正（`+cc`）> 块 Jacobi；
4. 湍流是否块 ILU；5. 平均流两份 > 单份；6. 湍流两份 > 单份。

第 4 条排在第 5 条之前是实测（2026-10-24，cube_demo 粗网格 SA P2 第 300 步状态、CFL 400 起 15 步）：此前
"平均流先在留出湍流单份后的预算里取最好一档、湍流取剩余"，可用内存 20.7 GiB 时选成平均流两份（9.12 GiB）+
湍流两份（0.36 GiB），每步 GMRES 59~71 次；平均流单份 + 湍流块 ILU（1.07 GiB，更省内存）同一状态 20~35 次。
湍流块 ILU 的多层 K 循环远比平均流两份与单份（只差冻结 dtau）之间的差别大。湍流未知量个数由模型给出（SA 1 个、SST 2 个）。
2026-10-15 以前这里按"湍流就是 2 个变量"写死，SA（1 个变量）的湍流缓存走"不在合计预算内"的分支、
独占全部预算，平均流给它预留的又是 2 个变量的单份。
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

#: 档位偏好顺序：块 ILU > 块 Jacobi 两份 > 单份（冻结 dtau）> 不装配（对角预处理）。
BLOCK_MODES = ("ilu", "two", "single")

#: P>=1 平均流的档位偏好（模块文档）：`+cc` 为叠加粗校正。
MEAN_COARSE_MODES = ("ilu", "two+cc", "single+cc", "two", "single")

#: 粗校正标记（档位名后缀）。
COARSE_SUFFIX = "+cc"

#: 估计耦合块数用的每单元平均面邻居数（四面体 4、棱柱 5，内部单元为主）。
_MEAN_FACE_NEIGHBORS = 4.2

#: 残差求值与 Newton 步工作数组占用的内存，以"一个按统一槽位存的 float64 状态数组"（`n_cells × n_sps ×
#: n_vars × 8` 字节）为单位。标定（cube_demo 粗网格 28.6 万单元 SA P2，状态数组 0.346 GiB，分段内存探针）：
#: 峰值在 GMRES 阶段——除 Krylov 基之外的瞬时量 5.8 GiB（矩阵向量乘里的残差求值 3.77 GiB、预处理作用与
#: 真实行展开的全尺寸临时数组），比值 16.8，取 17。只按残差接受判据处的 3.77 GiB 标定（比值 10.9、取 12）
#: 低估了 2 GiB：同一算例平均流单份 + 湍流 ILU 时进程 27.6 GB，约 4 GB 被换出到磁盘，一步 GMRES 超过一小时。
#: 2026-10-15 重新标定（残差求值改为逐单元融合核、矩阵自由乘与线性求解包装复用工作数组之后，同一算例同一探针）：
#: 块装配结束到 GMRES 开始常驻增量 0.6 GiB（矩阵自由乘两个工作数组、真实行展开缓冲区、对角项向量等），GMRES
#: 阶段峰值增量 5.28 GiB 里除去 8 次迭代的 Krylov 基约 0.9 GiB 为 4.4 GiB，合计 5.0 GiB、比值 14.5，取 15；进程
#: 私有字节采样（含 numba 内部分配）给出的矩阵自由乘峰值增量（3.15 GiB）低于 tracemalloc（3.99 GiB），后者偏保守。
#: 仍按 17 时，可用内存比基线少 1.2 GiB 的一次运行把湍流块从块 ILU（多层 K 循环）降到"两份"，P2 第 2 步 GMRES
#: 219 次未达容差（块 ILU 时 68 次达到）。
RESIDUAL_WORK_FACTOR = 15

#: 为让每个块缓存都至少放得下单份，GMRES 重启长度最多缩到这里（`plan_block_memory`）。对角预处理在大 CFL 下
#: 几乎不起作用（迭代数随 CFL 增长），缩短重启长度只多几次迭代——但缩得太多同样会停滞（cube_demo 同一线性
#: 系统 GMRES(30) 198 次、GMRES(60) 46 次，`gmres.py` 模块文档），所以不低于 30、并且只缩到刚好放得下为止。
RESTART_FLOOR_FOR_BLOCKS = 30

#: 缩短重启长度的步长。
RESTART_STEP = 5

#: 预留给操作系统、其余进程与分配碎片的余量上限（字节）；实际余量取它与本次最多分配量中较小者（模块文档）。
MEMORY_HEADROOM = 2 * 2 ** 30


def estimate_block_bytes(n_prism: int, n_tet: int, n_real_prism: int,
                         n_real_tet: int, n_var: int) -> int:
    """`J_cc` + 逆两份（float32）的总字节数。"""
    bp, bt = n_real_prism * n_var, n_real_tet * n_var
    return 2 * 4 * (n_prism * bp * bp + n_tet * bt * bt)


def estimate_ilu_bytes(n_prism: int, n_tet: int, n_real_prism: int,
                       n_real_tet: int, n_var: int) -> int:
    """块 ILU 的总字节数（对角块、对角逆、面邻居耦合块，float32）。"""
    n = n_prism + n_tet
    if n == 0:
        return 0
    mean_dof = (n_prism * n_real_prism + n_tet * n_real_tet) * n_var / n
    coupling = int(_MEAN_FACE_NEIGHBORS * n * mean_dof * mean_dof * 4)
    return estimate_block_bytes(n_prism, n_tet, n_real_prism, n_real_tet, n_var) + coupling


#: `(n_prism, n_tet, n_real_prism, n_real_tet)`：两类单元数与各自每单元真实解点数
BlockSizes = Tuple[int, int, int, int]


#: 粗校正节点层（P1 层 p 粗化之后的每单元一个节点）常驻内存的系数（字节 / 单元）：对角块、面邻居耦合块、ILU 分解。
_COARSE_RESIDENT_PER_CELL = 25 * (8 + _MEAN_FACE_NEIGHBORS * 4 + 4)


def estimate_cell_coarse_bytes(n_prism: int, n_tet: int, n_real_prism: int, n_real_tet: int) -> int:
    """粗校正（`coarse/cell_coarse.py`）的常驻字节数：P1 层块 ILU（对角块、对角逆、耦合块，P0 层时就是节点层）+ 节点层。
    装配与构造的瞬时量（逐解点 `Gamma` 场、Galerkin 三元组，cube_demo 粗网格约 1.4 GiB）不计入：它们都在 GMRES 开始之前
    释放，与之同时存在的只有常驻量，Krylov 基的预留（同一算例约 6.7 GiB）那时还没有分配。"""
    from autoflowcfd.fr.coarse_transfer import coarse_real_sps
    from autoflowcfd.fr.native_padding import order_of_real_sps

    k_prism, k_tet = coarse_real_sps(order_of_real_sps(n_real_prism, n_real_tet))
    return int(estimate_ilu_bytes(n_prism, n_tet, k_prism, k_tet, 5) + (n_prism + n_tet) * _COARSE_RESIDENT_PER_CELL)


def block_mode_bytes(mode: str, n_prism: int, n_tet: int, n_real_prism: int, n_real_tet: int,
                     n_var: int) -> int:
    """某一档（`BLOCK_MODES` / `MEAN_COARSE_MODES`）的字节数。"""
    if mode == "ilu":
        return estimate_ilu_bytes(n_prism, n_tet, n_real_prism, n_real_tet, n_var)
    base, coarse = (mode[:-len(COARSE_SUFFIX)], True) if mode.endswith(COARSE_SUFFIX) else (mode, False)
    two = estimate_block_bytes(n_prism, n_tet, n_real_prism, n_real_tet, n_var)
    extra = estimate_cell_coarse_bytes(n_prism, n_tet, n_real_prism, n_real_tet) if coarse else 0
    return (two if base == "two" else two // 2) + extra


def _plan_key(mean: Optional[str], turb: Optional[str]):
    """组合的优劣（越小越好，次序见模块文档"两个缓存共享一个预算"）。"""
    mean_class = (3 if mean is None else 0 if mean == "ilu" else 1 if mean.endswith(COARSE_SUFFIX) else 2)
    return (mean is None, turb is None, mean_class, turb != "ilu",
            mean is not None and mean.startswith("single"), turb is not None and turb.startswith("single"))


def plan_block_modes(sizes: BlockSizes, n_mean: int, n_turb: int, budget: int,
                     mean_coarse: bool = False) -> Tuple[Optional[str], Optional[str]]:
    """在合计预算 `budget` 内为平均流（`n_mean` 个未知量）与湍流（`n_turb` 个，0 为没有湍流缓存）选档，
    返回 `(平均流档, 湍流档)`；None 表示一档也放不下（对角预处理）。`sizes = (n_prism, n_tet, n_real_prism,
    n_real_tet)`。`mean_coarse`：平均流可用粗校正档（模块文档）。两档联合选取（模块文档）。"""
    mean_modes = list(MEAN_COARSE_MODES if mean_coarse else BLOCK_MODES) + [None]
    turb_modes = list(BLOCK_MODES) + [None] if n_turb else [None]

    def cost(mode, n_var):
        return 0 if mode is None else block_mode_bytes(mode, *sizes, n_var)

    fits = [(m, t) for m in mean_modes for t in turb_modes if cost(m, n_mean) + cost(t, n_turb) <= budget]
    return min(fits, key=lambda mt: _plan_key(*mt))


@dataclass(frozen=True)
class BlockPlan:
    """一次规划的结果：两个缓存的档位，与定出它的内存账（日志用）。"""

    mean: Optional[str]
    turbulence: Optional[str]
    budget: int
    available: int
    reserve: int
    restart_cap: Optional[int] = None

    def describe(self) -> str:
        gib = 2 ** 30
        cap = "" if self.restart_cap is None else f"，GMRES 重启长度缩到 {self.restart_cap}"
        return (f"合计预算 {self.budget / gib:.2f} GiB = 可用 {self.available / gib:.2f} GiB − 预留 "
                f"{self.reserve / gib:.2f} GiB（Krylov 基、残差求值与 Newton 工作数组、余量）{cap}")


def plan_for_budget(cell_is_prism, n_real_prism: int, n_real_tet: int, n_mean: int, n_turb: int, budget: int,
                    available: Optional[int] = None, reserve: int = 0, restart_cap: Optional[int] = None,
                    mean_coarse: bool = False) -> BlockPlan:
    """在给定合计预算下为两个缓存定档（`plan_block_memory` 先由可用内存算出预算再调它；测试直接给预算）。"""
    cell_is_prism = np.asarray(cell_is_prism, dtype=bool)
    n_prism = int(cell_is_prism.sum())
    sizes = (n_prism, int(cell_is_prism.size - n_prism), n_real_prism, n_real_tet)
    mean, turb = plan_block_modes(sizes, n_mean, n_turb, int(budget), mean_coarse)
    return BlockPlan(mean, turb, int(budget), int(budget if available is None else available), int(reserve),
                     restart_cap)


def plan_block_memory(red, cell_is_prism, n_sps: int, n_real_prism: int, n_real_tet: int,
                      n_mean: int, n_turb: int, mean_coarse: bool = False) -> BlockPlan:
    """按本 rank 当前可用内存为两个块缓存定档（模块文档）。分布式下各 rank 的预算取全局最小，档位全局一致。

    Args:
        red: 全局归约（`red.xp` 决定查主机内存还是设备内存）。
        cell_is_prism: `(n_cells,)` 布尔掩码（本 rank 的单元）。
        n_sps: 每单元槽位数（原生基的统一槽位，含零填充）。
        n_real_prism, n_real_tet: 两类单元的真实解点数。
        n_mean, n_turb: 平均流与湍流未知量个数（没有湍流缓存时 `n_turb = 0`）。
        mean_coarse: 平均流可用粗校正档（模块文档）。
    """
    from autoflowcfd.core.utils.system_memory import available_bytes

    from ..newton.forcing import _ETA_MIN
    from ..krylov.gmres import basis_itemsize
    from ..krylov.linear_solve import krylov_basis_bytes, krylov_restart

    cell_is_prism = np.asarray(cell_is_prism, dtype=bool)
    n_prism = int(cell_is_prism.sum())
    n_tet = int(cell_is_prism.size - n_prism)
    n_vars = n_mean + n_turb
    real_entries = (n_prism * n_real_prism + n_tet * n_real_tet) * n_vars
    work = RESIDUAL_WORK_FACTOR * cell_is_prism.size * n_sps * n_vars * 8
    sizes = (n_prism, n_tet, n_real_prism, n_real_tet)
    best_blocks = block_mode_bytes("ilu", *sizes, n_mean) + (block_mode_bytes("ilu", *sizes, n_turb) if n_turb else 0)
    available = available_bytes(red.xp)

    def plan(flexible_fraction: float, restart_cap: Optional[int]) -> BlockPlan:
        allocation = krylov_basis_bytes(real_entries, red, flexible=flexible_fraction, restart=restart_cap) + work
        reserve = allocation + min(MEMORY_HEADROOM, allocation + best_blocks)
        budget = int(red.min(red.xp.asarray([float(max(available - reserve, 0))])))
        return plan_for_budget(cell_is_prism, n_real_prism, n_real_tet, n_mean, n_turb, budget, available, reserve,
                               restart_cap, mean_coarse)

    # 粗校正时平均流只为粗层向量（真实粗层解点上 n_mean 个数）存预处理向量（`gmres.py` 模块文档"部分灵活"）
    coarse_fraction = 0.0
    if mean_coarse:
        from autoflowcfd.fr.coarse_transfer import coarse_real_sps
        from autoflowcfd.fr.native_padding import order_of_real_sps

        k_prism, k_tet = coarse_real_sps(order_of_real_sps(n_real_prism, n_real_tet))
        coarse_fraction = (n_prism * k_prism + n_tet * k_tet) * n_mean / max(real_entries, 1)

    def plan_at(restart_cap: Optional[int]) -> BlockPlan:
        # 只有块 ILU 档的那一块会用多层（非线性）预处理、要存预处理向量（`gmres.py` 模块文档"部分灵活"）。先按
        # "平均流线性（或只有粗层向量）、湍流非线性"规划；平均流选到块 ILU 时它也变成非线性，按整份灵活重新规划
        # （结果再降档也安全：预留只多不少）。
        first = plan(n_turb / n_vars + coarse_fraction, restart_cap)
        return first if first.mean != "ilu" else plan(1.0, restart_cap)

    def complete(p: BlockPlan) -> bool:
        return p.mean is not None and (n_turb == 0 or p.turbulence is not None)

    def with_coarse_level(p: BlockPlan) -> bool:
        return not mean_coarse or (p.mean is not None and (p.mean == "ilu" or p.mean.endswith(COARSE_SUFFIX)))

    def preferred(p: BlockPlan) -> bool:
        """平均流有粗校正时湍流也保住块 ILU（放不下时规划会先降湍流，模块文档"两个缓存共享一个预算"第 4 条）。"""
        return with_coarse_level(p) and (not mean_coarse or p.mean == "ilu" or n_turb == 0 or p.turbulence == "ilu")

    full = plan_at(None)
    if complete(full) and preferred(full):
        return full
    # 有缓存连单份都放不下、或平均流放不下粗校正：缩短 GMRES 重启长度换内存，依次取第一个满足 `preferred`、
    # 带粗校正、让每个缓存都有块预处理的长度。粗校正值得这个代价：cube_demo 粗网格 SA P2 重启 60 -> 45 换 P1 层，
    # CFL 从封顶 8372 涨到 26967，同样耗时平均流残差每小时下降翻倍（`coarse/cell_coarse.py` 模块文档）
    default_restart = krylov_restart(real_entries, red, flexible=1.0, itemsize=basis_itemsize(_ETA_MIN))
    first_coarse = full if complete(full) and with_coarse_level(full) else None
    first_complete = full if complete(full) else None
    for m in range(default_restart - RESTART_STEP, RESTART_FLOOR_FOR_BLOCKS - 1, -RESTART_STEP):
        candidate = plan_at(m)
        if complete(candidate):
            if preferred(candidate):
                return candidate
            first_coarse = first_coarse or (candidate if with_coarse_level(candidate) else None)
            first_complete = first_complete or candidate
    return first_coarse or first_complete or full
