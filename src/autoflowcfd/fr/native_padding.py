"""AutoFlowCFD V2.0 - 原生基算子零填充到全局统一 SPs 宽度，及"只统计真实
自由度"的归约。

"零填充块对角"不变量（四面体的真实自由度零填充到全局统一宽度，填充行列恒为零）的单一填充实现，供 `fr/operators/build.py::generate_fr_operators` 消费，避免各处
各写一份、未来不一致。

**2026-09-18 起同时服务原生棱柱基**（见
`fr/native_prism/__init__.py`）。填充函数本身与单元类型无关（只是把矩阵某些轴补到
全局宽度），原先名字里带 `tet` 纯属历史，已正名；真正与单元类型绑定的只有
"真实自由度个数"，见 `real_sps_per_cell`。

**这一点是引入原生棱柱时必须同时改的**：本文件的
`reduce_rows_over_real_sps`/`reduce_per_cell_over_real_sps` 原先假设
**棱柱用满全部槽位**（只对四面体块切 `:n_native`）。原生棱柱一上线棱柱
也有填充槽位，那批消费点（checkpoint 的单元均值、人工粘性的尺度因子、
omega 壁面目标值里的 rho、GPU 局部 dt 的 min）会**静默算错**——填充槽位
冻结在初值、随推进变馊（实测 10 步后偏差 3.4%）。所以两个归约现在都按
`real_sps_per_cell` 给出的**两个**真实长度分别切片。

**存储宽度（2026-10-19 起）= 原生棱柱真实自由度**（`sps_width`）：此前恒为坍缩棱柱基的 `(p+1)^3`，原生棱柱
上线后两类单元都只用其中一部分（P2 棱柱 18/27、四面体 10/27），多出的槽位只占内存与算力。现在棱柱用满宽度、
只有四面体有填充槽位；归约仍按两个真实长度切片，与宽度取值无关。
"""

from typing import Tuple

import numpy as np


def pad_native_matrix_to_global(matrix: np.ndarray, n_sps: int, pad_axes: tuple) -> np.ndarray:
    """把原生基算子矩阵嵌入到全局统一宽度 `n_sps`（`sps_width(order)`）的零矩阵左上角，其余槽位
    （"填充行/列"）恒为零——Part8 文档"零填充块对角"不变量的具体实现：

    - 对体积->体积算子（如 `D_native_tet`，形状 `(n_native,n_native,3)`，
      前两个轴都需要填充）：`pad_axes=(0,1)`，产出 `(n_sps,n_sps,3)`，
      只有 `[:n_native,:n_native,:]` 块非零——"列填零"确保填充行里任何
      有限数值都不贡献真实输出，"行填零"确保填充槽位残差恒为零、不会
      被时间推进意外改写。
    - 对面提升算子（形状 `(n_native,n_fp)`，只有输出（体积）轴需要填充）：
      `pad_axes=(0,)`，产出 `(n_sps,n_fp)`。
    - 对体积->面外插算子（形状 `(n_fp,n_native)`，只有输入（体积）轴需要
      填充）：`pad_axes=(1,)`，产出 `(n_fp,n_sps)`——两者都由
      `fr/operators/face_ops.py::build_face_op_tables` 调用；跨单元插值
      （`build_cross_interp`/`_native_interp_matrix_nb`）各自按需
      现场填充到 `n_sps` 宽度（Part6/7 既有设计），这里保持三种矩阵形状
      的调用方同一个实现来源，供未来
      需要"预先"（而非现场）填充时直接复用，不需要再写一份。

    Args:
        matrix: 待填充矩阵，`pad_axes` 指定的轴当前长度必须是
            `n_native`（<=`n_sps`），未列出的轴（如 `D_native_tet` 的
            第三个"方向"轴）原样保留。
        n_sps: 全局统一宽度（`sps_width(order)`）。
        pad_axes: 需要从 `n_native` 填充到 `n_sps` 的轴下标元组。

    Returns:
        padded: 与 `matrix` 同 dtype、`pad_axes` 指定轴长度变为
            `n_sps`、其余槽位为 0 的新数组。
    """
    n_native = matrix.shape[pad_axes[0]]
    for ax in pad_axes:
        if matrix.shape[ax] != n_native:
            raise ValueError(
                f"pad_native_matrix_to_global: 待填充的轴长度不一致（axes={pad_axes}，"
                f"shape={matrix.shape}）——同一个矩阵里被要求填充的几个轴理应是同一个"
                f"n_native_sps，不一致说明调用方传错了矩阵或轴下标。"
            )
    if n_sps < n_native:
        raise ValueError(
            f"pad_native_matrix_to_global: n_sps={n_sps} 小于 n_native={n_native}——"
            "原生基自由度理应不多于全局统一宽度 sps_width(order)，出现相反的情形说明上游传错了参数，"
            "不应该静默截断。"
        )

    new_shape = list(matrix.shape)
    for ax in pad_axes:
        new_shape[ax] = n_sps
    padded = np.zeros(tuple(new_shape), dtype=matrix.dtype)

    slices = tuple(slice(0, n_native) if ax in pad_axes else slice(None) for ax in range(matrix.ndim))
    padded[slices] = matrix
    return padded


def native_tet_n_real_sps(order: int) -> int:
    """native 四面体的**真实自由度**个数 `(p+1)(p+2)(p+3)/6`。

    其余槽位是零填充（见 `pad_native_matrix_to_global` 的"零填充块
    对角"不变量）：它们不贡献任何真实输出，但**值本身会变馊**——按
    `high_order_mesh_order.py::build_order_geometry` 的约定它们在初始化时
    复制真实 SP #0，之后残差行填零、滤波行是单位阵，于是永远冻结在初值。
    实测 79 万单元合成算例推进 10 步后，填充块与真实 SP#0 已相差 3.4%。
    """
    return (order + 1) * (order + 2) * (order + 3) // 6


def native_prism_n_real_sps(order: int) -> int:
    """原生棱柱的**真实自由度**个数 `(p+1)^2 (p+2)/2`。

    公式**读** `fr/native_prism/basis.py::native_prism_n_sps`，不在这里
    再写一遍——同一语义只允许一个事实来源（自由度数同时决定节点生成、
    Vandermonde 尺寸、填充布局与这里的归约切片，任何一处与其它处不一致
    都会静默算错）。
    """
    from .native_prism.basis import native_prism_n_sps

    return native_prism_n_sps(order)


def real_sps_per_cell(order: int) -> Tuple[int, int]:
    """`(棱柱真实自由度, 四面体真实自由度)`。

    这两个数是全局统一宽度 `sps_width(order)` 里真正携带自由度的前缀长度，其余是零填充：棱柱
    `(p+1)^2(p+2)/2` 用满宽度，四面体 `(p+1)(p+2)(p+3)/6`。

    这是"哪些槽位是真的"的**唯一判据来源**：归约、checkpoint 的单元均值、
    人工粘性尺度、GPU 局部 dt 全都读它，任何一处自己判断都会在切换基的
    时候漏改。
    """
    return native_prism_n_real_sps(order), native_tet_n_real_sps(order)


def order_of_real_sps(n_real_prism: int, n_real_tet: int) -> int:
    """由每单元真实解点数反解阶数（`real_sps_per_cell` 的逆）。"""
    for p in range(16):
        if real_sps_per_cell(p) == (n_real_prism, n_real_tet):
            return p
    raise ValueError(f"每单元真实自由度 ({n_real_prism}, {n_real_tet}) 不对应任何阶数")


def sps_width(order: int) -> int:
    """每单元解点的存储宽度（全部 `(n_cells, n_sps[, ...])` 场的 SP 轴长度），唯一定义。

    取两类单元真实自由度的较大者，即原生棱柱的 `(p+1)^2(p+2)/2`：棱柱与四面体之比 `3(p+1)/(p+3) >= 1`
    （P0 相等、均为 1）。P0..P3 依次为 1/6/18/40。2026-10-19 之前是坍缩棱柱基留下的 `(p+1)^3`（1/8/27/64）。
    """
    if order < 0:
        raise ValueError(f"sps_width: 阶数必须非负，收到 {order}")
    return native_prism_n_real_sps(order)


def real_row_mask(cell_is_prism, n_sps: int, order: int) -> np.ndarray:
    """逐行（`cell * n_sps + sp` 排列）布尔掩码：该行是否是真实自由度（`real_sps_per_cell`）。"""
    n_real_prism, n_real_tet = real_sps_per_cell(int(order))
    n_real = np.where(np.asarray(cell_is_prism, dtype=bool), n_real_prism, n_real_tet)
    return (np.arange(int(n_sps))[None, :] < n_real[:, None]).ravel()


def order_from_n_sps(n_sps: int) -> int:
    """从每单元解点数反解多项式阶数：`n_sps = sps_width(p)` => `p`。

    为什么优先用这个而不是 `solver.current_order`/`solver.order`：本项目
    的填充/真实自由度划分完全由**数组自身的 SP 轴长度**决定，而 solver
    上的阶数属性是另一条信息来源——两者在 Order Continuation 期间可以
    短暂不一致，而且不是所有调用点都拿得到一个完整的 solver（GPU 侧只有
    数组与 flat face，分布式 checkpoint 只有 gather 出来的全局数组，测试
    替身更是只有必需的几个属性）。从数组反解则**恒与被归约的数组自洽**。

    Raises:
        ValueError: `n_sps` 不是任何阶数的存储宽度——调用方传进来的不是解点布局的数组，不能猜。
    """
    n_sps = int(n_sps)
    p = 0
    while sps_width(p) < n_sps:  # 宽度随阶数严格递增
        p += 1
    if sps_width(p) != n_sps:
        raise ValueError(
            f"order_from_n_sps: n_sps={n_sps} 不是任何阶数的存储宽度 sps_width(order)"
            f"（P0..P3 为 1/6/18/40），无法反解阶数")
    return p


def _check_order_matches_n_sps(order: int, n_sps: int, who: str) -> int:
    """确认传入的 `order` 与数组的 SP 轴长度自洽，并返回真实自由度个数。

    零填充的行数是 `n_sps - n_native`，两者都由**当前解阶数**决定
    (`n_sps=sps_width(p)`)。调用方通常从 solver 上取 `current_order`，而在
    Order Continuation 期间网格几何量的 `n_sps` 可以短暂地属于另一个
    阶数——那种情形下按错的 `n_native` 切片会静默地把真实解点当成填充
    丢掉（或反过来把填充当真实算进去），是一个无声的精度损失。本项目
    在跨阶数缓存上已经复现过同一类真实 bug（见
    `gpu_solver/timestep.py::_compute_local_time_step_gpu` 里 metric_flux_scale
    缓存那段注释），所以这里显式报错而不是静默继续。
    """
    if sps_width(order) != n_sps:
        raise ValueError(
            f"{who}: order={order} 对应 n_sps=sps_width(order)={sps_width(order)}，"
            f"但数组的 SP 轴长度是 {n_sps}——阶数与数组不自洽，"
            f"不能静默按其中之一继续（会把真实解点当填充丢掉，或反之）")
    return native_tet_n_real_sps(order)


def reduce_rows_over_real_sps(field, row_is_prism, order: int, how: str,
                              xp=None):
    """`reduce_per_cell_over_real_sps` 的**逐行掩码**版。

    用于行不是"棱柱在前"排列的情形——典型是按 `owner_cell` 索引出来的
    逐面数组（`rho[owner_cells]`，每行的单元类型任意混合），这时按
    `n_prism` 切片没有意义。

    Args:
        field: `(n_rows, n_sps[, ...])`（SP 轴之后的轴原样保留）
        row_is_prism: `(n_rows,)` 布尔，True=该行对应棱柱单元
        order, how, xp: 同 `reduce_per_cell_over_real_sps`
    """
    if xp is None:
        import numpy as _np
        xp = _np
    if how not in ('mean', 'min', 'max', 'sum'):
        raise ValueError(f"reduce_rows_over_real_sps: how={how!r} 不支持")
    n_sps = field.shape[1]
    _check_order_matches_n_sps(order, n_sps, 'reduce_rows_over_real_sps')
    n_prism_real, n_tet_real = real_sps_per_cell(order)
    fn = getattr(xp, how)
    if n_prism_real >= n_sps and n_tet_real >= n_sps:
        return fn(field, axis=1)
    prism_val = (fn(field, axis=1) if n_prism_real >= n_sps
                 else fn(field[:, :n_prism_real], axis=1))
    tet_val = (fn(field, axis=1) if n_tet_real >= n_sps
               else fn(field[:, :n_tet_real], axis=1))
    mask = xp.asarray(row_is_prism).reshape((-1,) + (1,) * (prism_val.ndim - 1))
    return xp.where(mask, prism_val, tet_val)


def reduce_per_cell_over_real_sps(field, n_prism: int, order: int, how: str,
                                  xp=None):
    """对 `(n_cells, n_sps[, ...])` 的逐单元场在 **SP 轴**做归约，**只统计
    真实自由度**。

    **为什么必须有这个函数（2026-09-15 系统性审计）**：对 SP 轴直接做
    `.mean(axis=1)` / `.min(axis=1)` 会把 native 四面体的零填充槽位一起
    算进去，而那些槽位冻结在初值、会随推进变馊（见
    `native_tet_n_real_sps`）。审计中确认受影响的真实调用点：

    - `core/mpi/distributed_checkpoint/`：写进检查点/后处理的**单元
      平均**被污染（填充占一半槽位、实测偏差 3.4%）；
    - `core/fr_operators/artificial_viscosity/`：`rho_local`/`vel_local`
      （人工粘性上限的尺度因子）；
    - `core/turbulence/transport/` 与 GPU 对应处：`rho_owner`
      （omega 壁面目标值里的 nu = mu/rho）；
    - `core/gpu/solver/gpu_solver/` 与多 GPU 对应处：局部 dt 的
      `min(axis=1)`（会被填充槽位的馊状态过度限制）。

    注意 `mean` 与 `min/max` 的差别：把填充同步成 SP#0 的副本能让
    `min/max` 恰好正确（重复一个真实值不改变极值），但**修不了 `mean`**
    ——权重会变成"4 个真实 + 4 份 SP#0 副本"。所以统一按掩码处理，而不是
    去维护填充值。

    单元存储是"棱柱在前、四面体在后"（本项目的既有不变量），所以直接切片
    就够，不需要构造布尔掩码。**两段各按自己的真实长度切**（见
    `real_sps_per_cell`），不假设哪一段用满宽度。

    Args:
        field: `(n_cells, n_sps)` 或 `(n_cells, n_sps, V)`
        n_prism: 棱柱单元数（前 n_prism 个）
        order: 多项式阶数
        how: 'mean' | 'min' | 'max' | 'sum'
        xp: 数组模块（numpy 或 cupy）；None 时按 numpy

    Returns:
        `(n_cells,)` 或 `(n_cells, V)`
    """
    if xp is None:
        import numpy as _np
        xp = _np
    if how not in ('mean', 'min', 'max', 'sum'):
        raise ValueError(f"reduce_per_cell_over_real_sps: how={how!r} 不支持"
                         f"（mean | min | max | sum）")
    n_cells = field.shape[0]
    n_sps = field.shape[1]
    _check_order_matches_n_sps(
        order, n_sps, 'reduce_per_cell_over_real_sps')
    # 两个真实长度都从 `real_sps_per_cell` 取，与存储宽度的取值无关（宽度改过一次，见本模块文档）。
    n_prism_real, n_tet_real = real_sps_per_cell(order)
    fn = getattr(xp, how)
    out_prism = (fn(field[:n_prism, :n_prism_real], axis=1)
                 if n_prism > 0 else None)
    out_tet = (fn(field[n_prism:, :n_tet_real], axis=1)
               if n_cells > n_prism else None)
    if out_prism is None:
        return out_tet
    if out_tet is None:
        return out_prism
    return xp.concatenate([out_prism, out_tet], axis=0)


def sp_integration_weights(det_jacs, cell_is_prism, order: int) -> np.ndarray:
    """解点上的积分权重 W：`sum_s W[c, s] f[c, s]` 是 f 的插值多项式在单元 c 上的积分（填充槽位为 0）。

    W = 参考单元求积权重（原生棱柱/四面体解点上的精确多项式积分权重）x det(J)。
    单元平均（输出、统计）与守恒正性限制器共用这一份。

    Args:
        det_jacs: `(n_cells, n_sps)` 解点上的 det(J)
        cell_is_prism: `(n_cells,)` 布尔，与 det_jacs 同一单元顺序
        order: 多项式阶数
    """
    from autoflowcfd.fr.native_prism.quadrature import build_native_prism_sp_weights
    from autoflowcfd.fr.native_tet.quadrature import build_native_tet_sp_weights

    det = np.asarray(det_jacs, dtype=np.float64)
    is_prism = np.asarray(cell_is_prism, dtype=np.bool_)
    n_cells, n_sps = det.shape
    if is_prism.shape != (n_cells,):
        raise ValueError(f"cell_is_prism 形状 {is_prism.shape} 与 det_jacs 的单元数 {n_cells} 不符")
    _check_order_matches_n_sps(order, n_sps, 'sp_integration_weights')
    n_real_prism, n_real_tet = real_sps_per_cell(order)
    w = np.zeros((n_cells, n_sps))
    w[is_prism, :n_real_prism] = build_native_prism_sp_weights(order)[None, :]
    w[~is_prism, :n_real_tet] = build_native_tet_sp_weights(order)[None, :]
    return np.ascontiguousarray(w * det)


def weighted_cell_average(field, W: np.ndarray) -> np.ndarray:
    """单元积分平均 `sum_s W f / sum_s W`。

    Args:
        field: `(n_cells, n_sps)` 或 `(n_cells, n_sps, V)`
        W: `sp_integration_weights` 给出的 `(n_cells, n_sps)`
    """
    f = np.asarray(field, dtype=np.float64)
    vol = W.sum(axis=1)
    if f.ndim == 2:
        return (W * f).sum(axis=1) / vol
    return np.einsum('cs,csv->cv', W, f) / vol[:, None]


def cell_integration_weights(solver) -> np.ndarray:
    """单机求解器（主机视图）当前阶数下的解点积分权重 `(n_cells, n_sps)`。

    P0 每单元一个解点、权重即单元体积；没有网格对象的 P0 调用方（只带状态的测试替身）取单位权重——
    单元平均就是该解点本身，与权重取值无关。
    """
    n_cells, n_sps = solver.state.U.shape[:2]
    if n_sps == 1 and getattr(solver, "mesh", None) is None:
        return np.ones((n_cells, 1))
    det = np.asarray(solver.mesh.jacobians["det_jacs"]).reshape(n_cells, n_sps)
    return sp_integration_weights(det, np.arange(n_cells) < int(solver.mesh.n_prism_cells), order_from_n_sps(n_sps))
