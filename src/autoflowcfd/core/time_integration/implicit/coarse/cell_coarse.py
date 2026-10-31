"""AutoFlowCFD V2.0 - 块 Jacobi 档的叠加性粗校正（P>=1 平均流）：P1 层（P1 细层为 P0 层）。

## 为什么需要

P2 大网格上平均流的面邻居耦合块放不下（每对单元 90x90 量级，合计几十 GB），平均流只能用块 Jacobi
（`block_budget.py` 的"两份 / 单份"档），没有块 ILU 档的多层粗空间（`multilevel.py`）。块 Jacobi 只在单元内
起作用，大 CFL 下全局模态（低马赫下的压力-速度耦合、尾迹里的长程对流）只能靠 GMRES 一次一层地传。cube_demo
粗网格 SA P2 第 390 步状态（只平均流的同一线性系统）：湍流块 10~16 次，平均流 74 次（CFL 2000）、200 次停在 0.29
（CFL 8000），平均流预处理是整个线性求解的瓶颈。

## 为什么是 P1 层，不是每单元一个节点

此前（2026-10-16 至 10-31）粗空间只有单元均值：块 Jacobi 管单元内、粗校正管单元均值，单元间耦合里的**单元内线性
分布**没人管——它恰恰是高阶格式的主要单元间耦合（迹由单元内分布决定）。同一 Newton 线性系统、`rtol` 0.1（原型，
P0 / P1 层都按同一块组装；P0 粗层为精确解，P1 层为多层 K 循环）：

    方柱 SA P2（2.46 万棱柱）          CFL 5000    CFL 5e4
      块 Jacobi                         0.75 停滞   0.80 停滞
      + P0 粗校正                       106 次      227 次
      + P1 层粗校正                     35 次       60 次
      完整块 ILU 多层（参照，放不下）   21 次       39 次

    混合网格（7968 棱柱 + 4.98 万四面体）CFL 2000   CFL 2e4
      块 Jacobi                         0.87 停滞   0.87 停滞
      + P0 粗校正                       0.82 停滞   0.95 停滞
      + P1 层粗校正                     69 次       185 次到 0.45
      完整块 ILU 多层                   60 次       289 次

生产对比（2026-10-31，cube_demo 粗网格 28.6 万单元 SA P2，同一 checkpoint 第 390 步起 30 步，CFL 1700 起，墙钟相同）：

                                 P0 粗校正（重启 60）   P1 层（重启 45）
    耗时                         19148 s                19239 s
    CFL 终值                     8372（线性用满被封顶） 26967（线性全部达到容差）
    GMRES 合计                   3260 次                2812 次
    平均流残差每小时下降         0.018 个数量级         0.037 个数量级
    湍流残差每小时下降           0.041 个数量级         0.056 个数量级

低 CFL 段（到约 5000）GMRES 次数与 P0 相当、每步更贵（装配更慢、内存压力大），收益在 CFL 约 6000 之后：每步残差下降
与 CFL 大致成正比（CFL 1700~5300 比值约 4e-6），线性求解不再封顶 CFL 才是提速的来源。

上表两臂对角位移（`blocks/precond_shift.py`）的状态不同：P1 层一臂第 404 步线性求解失败后启用，P0 一臂的线性残差没到
补救门槛、未启用。把它分开的受控对比（同一 checkpoint，两臂都从第一步启用位移、CFL 8000 起 15 步）：

                                 P0 粗校正 + 位移      P1 层 + 位移
    同 CFL（8000~11700）GMRES    152~200 次            61~81 次
    每步残差下降（同 CFL）       约 4.5%               约 4.5%
    CFL 终值                     11713（线性用满封顶） 30380（线性全部达到容差）
    |R_turb| 到 1.05e-2 的耗时   16636 s               8703 s
    |R_mean| 终值（耗时）        3.07e-3（17848 s）    2.69e-3（11043 s）

P1 层块的内存约为完整块 ILU 的 1/7（cube_demo 粗网格约 3.8 GiB 对 26.7 GiB），放不下时缩短 GMRES 重启长度换内存
（`blocks/block_budget.py::plan_block_memory`）。小问题大 `dtau` 时不一定占优（108 四面体 P2 强刚度系统：`dtau` 5e-3 /
2e-2 / 5e-2 时 P0 精确解 33 / 90 / 200 次，P1 层 23 / 107 / 241 次未达容差）。P1 细层没有更低的 P1 层，退到 P0 层（每单元
一个节点，`fr/coarse_transfer.py::coarse_order`）。

## 粗空间

延拓 `P`（P1 多项式在 P2 解点上求值）与投影 `Pi`（参考单元精确 L2 投影，`Pi P = I`）见 `fr/coarse_transfer.py`，投影
方式决定成败（那里的模块文档）。粗层矩阵

    A_1 = Pi (J + I/dtau) P：对角块 Pi_c J_cc P_c + I/dtau_1，耦合块 Pi_c J_cy P_y（面邻居单元对）

由解析装配器在面核里流式约化、不存完整耦合块（`fr_residual/jacobian/coarse.py`）。伪时间项：`dtau` 在单元内一致时
`Pi diag(1/dtau) P = I/dtau` 严格成立；对角位移（`blocks/precond_shift.py`）让它逐解点不同时，取单元内 `1/dtau` 的
均值（`dtau_1`），近似只影响预处理。

## 粗层近似逆与组合

`A_1` 与块 ILU 档的细层同一种结构（对角块 + 耦合块 CSR + 逐节点 `dtau`），直接交给同一个工厂
（`selection.py`）：多层 K 循环（P1 层是"细层"，先 p 粗化到每单元一个节点，再聚合），分布式时外面叠全局粗校正
（跨 rank 粗块由装配器分布式分支给出，与块 ILU 档同一结构）。P1 层各节点的行是单位体积上的量，p 层与全局粗校正的
限制权重 `w_1 = P^T w`（`w` 是解点层合计为单元体积的权重，`multilevel.py` 模块文档"p 层的限制权重"）。

与细层块 Jacobi **加性**组合：

    z = M_bj^{-1} v + P W_1 Pi v

乘性（粗校正在前、块 Jacobi 后光滑，细层残差用矩阵自由 `J`）同一系统更差且每次作用多一次残差求值；粗层内再套 GMRES
解到 1e-2 没有收益（2026-10-16）。K 循环让作用非线性，但非线性部分落在 `P` 的值域里，GMRES 只为它存粗层向量
（真实粗层解点上的值，`krylov/gmres.py` 模块文档"部分灵活"）。
"""

from typing import Any, List, Tuple

import numpy as np

from autoflowcfd.core.utils.array_module import array_module, to_host
from autoflowcfd.fr.coarse_transfer import coarse_order_transfer, coarse_real_sps
from autoflowcfd.fr.native_padding import order_of_real_sps

from ..blocks.block_ilu import BlockCouplingStructure, flatten_cell_blocks
from ..blocks.cell_blocks import CellBlockJacobian
from ..blocks.preconditioner import PseudoTransientDiagonal
from ..krylov.gmres import add_prolonged


def mean_coarse_available(n_real_prism: int, n_real_tet: int) -> bool:
    """平均流块 Jacobi 档能否叠加粗校正：P>=1（每单元不止一个真实解点；P0 的块 Jacobi 本身就是单元级，有面邻居
    耦合块时走块 ILU）。单机与分布式都可用。"""
    return max(int(n_real_prism), int(n_real_tet)) > 1


class CellOrderTransfer:
    """逐单元的投影与延拓（`fr/coarse_transfer.py` 的参考矩阵按单元类型分组作用，与状态同一数组模块）。

    `groups`：每类单元一组 `(rows, coarse, P)`：`rows (n_T, m)` 细层场行号，`coarse (n_T, k)` 紧凑粗层向量（只含
    真实粗层解点）行号，`P (m, k)` 延拓。"""

    __slots__ = ("n_cells", "n_sps", "n_coarse_sps", "n_coarse_rows", "groups", "_project", "_real_coarse", "_xp")

    def __init__(self, cell_is_prism, n_sps: int, order: int, xp):
        cell_is_prism = np.asarray(cell_is_prism, dtype=bool)
        self.n_cells, self.n_sps, self._xp = cell_is_prism.size, int(n_sps), xp
        transfer = coarse_order_transfer(order)
        k_prism, k_tet = coarse_real_sps(order)
        self.n_coarse_sps = max(k_prism, k_tet)
        k_cell = np.where(cell_is_prism, k_prism, k_tet)
        start = np.concatenate([[0], np.cumsum(k_cell)[:-1]]).astype(np.int64)
        self.n_coarse_rows = int(k_cell.sum())
        self.groups: List[Tuple] = []
        self._project: List[Tuple] = []
        real_coarse = []
        for is_prism in (True, False):
            cells = np.nonzero(cell_is_prism == is_prism)[0]
            if not cells.size:
                continue
            prolong, project = transfer.prolong(is_prism), transfer.project(is_prism)
            m, k = prolong.shape
            rows = cells[:, None] * self.n_sps + np.arange(m)[None, :]
            coarse = start[cells][:, None] + np.arange(k)[None, :]
            self.groups.append((xp.asarray(rows), xp.asarray(coarse), xp.asarray(np.array(prolong))))
            self._project.append((xp.asarray(cells), xp.asarray(np.array(project)), m, k))
            real_coarse.append((coarse.ravel(), (cells[:, None] * self.n_coarse_sps + np.arange(k)[None, :]).ravel()))
        order_idx = np.empty(self.n_coarse_rows, dtype=np.int64)
        for compact, padded in real_coarse:
            order_idx[compact] = padded
        self._real_coarse = order_idx

    def restrict(self, v):
        """`Pi v`：`(n_cells * n_sps, n_var)` -> 主机 `(n_cells * n_coarse_sps, n_var)`（零填充槽位为 0）。"""
        xp = self._xp
        nv = v.shape[1]
        v3 = v.reshape(self.n_cells, self.n_sps, nv)
        out = xp.zeros((self.n_cells, self.n_coarse_sps, nv))
        for cells, project, m, k in self._project:
            out[cells, :k] = project @ v3[cells, :m]
        return np.ascontiguousarray(to_host(out), dtype=np.float64).reshape(-1, nv)

    def compact(self, c_padded):
        """粗层向量（主机，含零填充槽位）-> 紧凑粗层向量（与状态同一数组模块）。"""
        c = c_padded[self._real_coarse]
        return c if self._xp is np else self._xp.asarray(c)

    def weights(self, row_weights_host):
        """解点层限制权重 `(n_cells, n_sps)` -> 粗层 `w_1 = P^T w`（主机 `(n_cells, n_coarse_sps)`，合计不变）。"""
        out = np.zeros((self.n_cells, self.n_coarse_sps))
        for (rows, _, prolong), (cells, _, m, k) in zip(self.groups, self._project):
            c = to_host(cells)
            out[c, :k] = row_weights_host[c, :m] @ to_host(prolong)
        return out

    def mean_inverse_dtau(self, dtau_flat):
        """粗层 `dtau_1`（主机，`(n_cells * n_coarse_sps,)`）：单元内 `1/dtau` 在真实解点上的均值（模块文档）。"""
        inv = 1.0 / np.asarray(to_host(dtau_flat), dtype=np.float64).reshape(self.n_cells, self.n_sps)
        out = np.empty((self.n_cells, self.n_coarse_sps))
        for cells, _, m, _ in self._project:
            c = to_host(cells)
            out[c] = 1.0 / inv[c, :m].mean(axis=1, keepdims=True)
        return out.reshape(-1)


class CellCoarseCorrection:
    """块缓存持有的粗校正状态：转移算子与工厂跨装配复用（拓扑量），粗层块每次装配更新，粗层近似逆按 `dtau` 复用
    （判据在 `BlockJacobiCache._stale_against`）。"""

    __slots__ = ("transfer", "factory", "cell_is_prism", "n_var", "k_prism", "k_tet", "fraction", "diag", "off",
                 "struct", "cross", "op", "op_dtau")

    def __init__(self, cell_is_prism, n_sps: int, n_real_prism: int, n_real_tet: int, row_weights_host, ctx, xp,
                 n_var: int = 5):
        from .selection import CoarsePreconditionerFactory

        order = order_of_real_sps(n_real_prism, n_real_tet)
        self.cell_is_prism = np.asarray(cell_is_prism, dtype=bool)
        self.n_var = int(n_var)
        self.k_prism, self.k_tet = coarse_real_sps(order)
        self.transfer = CellOrderTransfer(self.cell_is_prism, n_sps, order, xp)
        n_fine = np.where(self.cell_is_prism, n_real_prism, n_real_tet).sum()
        self.fraction = float(self.transfer.n_coarse_rows / n_fine)
        self.factory = CoarsePreconditionerFactory(self.transfer.n_coarse_sps > 1, ctx,
                                                   self.transfer.weights(row_weights_host))
        self.diag: Any = None           # 粗层块（每次装配更新）
        self.off: Any = None
        self.struct: Any = None
        self.cross: Any = None
        self.op: Any = None             # 按 `op_dtau` 构造的粗层近似逆
        self.op_dtau: Any = None

    def clear(self) -> None:
        self.diag = self.off = self.struct = self.cross = self.op = self.op_dtau = None

    def set_blocks(self, diag_prism, diag_tet, coupling, cross_blocks=None) -> None:
        """一次装配给出的粗层块（分布式另有跨 rank 粗块）。"""
        self.clear()
        n_k = np.where(self.cell_is_prism, self.k_prism, self.k_tet)
        self.struct = BlockCouplingStructure(coupling, self.cell_is_prism.size, n_k, self.n_var)
        self.cross = self.factory.cross_coupling(cross_blocks, self.struct)
        jac = CellBlockJacobian.from_blocks(diag_prism, diag_tet, n_sps=self.transfer.n_coarse_sps, n_var=self.n_var,
                                            cell_is_prism=self.cell_is_prism, n_real_prism=self.k_prism,
                                            n_real_tet=self.k_tet)
        self.diag, self.off = flatten_cell_blocks(jac)

    def build(self, dtau_flat) -> None:
        """按 `dtau_flat` 构造粗层近似逆（先释放旧的，不同时持有两份）。"""
        self.op = None
        self.op = self.factory.make_flat(self.diag, self.off, self.transfer.n_coarse_sps, self.struct, self.cross,
                                         self.transfer.mean_inverse_dtau(dtau_flat))


class CoarseCorrectedPreconditioner:
    """`z = M_base^{-1} v + P W_1 Pi v`（模块文档"粗层近似逆与组合"）；接口与 `PseudoTransientDiagonal` 相同，
    另给出部分灵活的拆分（`apply_split` / `apply_linear` / `coarse_groups`，`krylov/linear_solve.py`）。
    做成类而不是闭包：在整个 Krylov 求解期间存活（项目规范）。"""

    __slots__ = ("base", "correction", "coarse_groups", "n_coarse_cols")

    flexible = True
    nonlinear_columns = None

    def __init__(self, base: PseudoTransientDiagonal, correction: CellCoarseCorrection):
        self.base, self.correction = base, correction
        self.coarse_groups = correction.transfer.groups
        self.n_coarse_cols = correction.n_var

    @property
    def dtau(self):
        return self.base.dtau

    def _coarse_vector(self, v):
        c = self.correction
        return c.transfer.compact(np.asarray(c.op.apply(c.transfer.restrict(v))))

    def apply_split(self, v):
        return self.base.apply(v), self._coarse_vector(v)

    def apply_linear(self, v):
        return self.base.apply(v)

    def apply(self, v):
        z, c = self.apply_split(v)
        add_prolonged(array_module(z), z, self.coarse_groups, c)
        return z
