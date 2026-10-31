"""AutoFlowCFD V2.0 - 多层预处理：聚合粗空间 + 粗层 K 循环 + 各层块 ILU 光滑。

## 为什么需要（plate_demo P0，17.9 万单元，检查点续跑 12 步，CFL 1e3 -> 1e4）

大 CFL 下 `I/dtau + J` 由 `J` 主导，全局的光滑模态（低马赫下的压力-速度椭圆型耦合、
对流的长程传播）块 ILU 只能一层一层地传。接近收敛时残差里剩下的恰恰是这些模态：

    CFL 1e4、eta = 0.1        块 ILU      多层（本文件）
    每步 GMRES 次数             155~164      48~52
    每步墙钟                    43~46 s      18~19 s
    11 步合计                   498 s        226 s

**判断难度必须用真实右端项 `-R`**：用随机解造的右端项，块 ILU 在同一矩阵上 9 次就到
1e-1，真实运行却要 160 次——慢模态在随机向量里只占很小的分量。Blasius P2（1152 单元，
只有 p 层）CFL 1e4 段 GMRES 合计 413 -> 293 次，但单次残差求值太便宜，墙钟不降
（62 s -> 66 s）；plate_demo P1 在其真实 CFL（约 30）下块 ILU 6 次就到 1e-2，两者持平。

## 层次（`preconditioner_hierarchy`）

P>=1 先做一层 p 粗化（每单元一个节点：单元内全部真实解点上取同一值），再在单元面邻接
图上逐层聚合（每层约 6 倍粗化，`aggregation.py`），最粗层不超过 `COARSEST_DOF` 个未知量、
做稀疏直接解。`A_0` 是块预处理已经装配好的矩阵（对角块 + 面邻居耦合块 + `I/dtau`），
`A_{k+1} = P_k^T A_k P_k`（Galerkin，`galerkin.py`），粗层每节点 `n_var` 个未知量、PTC 项
已并进对角块。各层矩阵依赖 `dtau`，每个 `dtau` 档重新构造与分解；层次只依赖拓扑。

## p 层的限制权重

细层的行是逐解点残差（单位体积上的量），p 层把一个单元的全部真实解点限制成一个节点：不加权求和（`P^T`）让
各解点等权，与单元积分不相称。p 层改用限制权重 `R = P^T diag(w)`、`A_1 = R A_0 P`（`w` 合计为单元体积：真实解点上
的均匀权重，就是正性限制器给 Newton 残差范数的那一组 `norm_weights`），粗层的行都是单元积分这同一种量；之后的
聚合层是节点层，`R = P^T`。合计为单元体积而不是取 1：粗层 K 循环的内层 GMRES 在粗层残差的 2 范数里最小化，各单元的
行须是同一种量。

单元积分权重（解点求积权重 x det J）不用：P2 四面体顶点是 -V/20，负权重让 `R` 不再是正的平均；P2 棱柱三角形顶点是
0。2026-10-31 同一线性系统（cube_demo 粗网格 P2 第 390 步状态，只平均流）对照棱柱积分权重 + 四面体均匀：CFL 2000
GMRES 68 次对 74 次，CFL 8000 都用满 200 次（0.305 对 0.289），没有实质差别，留一条规则。

2026-10-25 方柱 SA P2 薄片（2.46 万棱柱，平均流与湍流都是本档），从同一状态出发的稳态 Newton 首步（同一线性
系统）GMRES 次数：

    CFL       不加权   加权
    2000         9       9
    5e4         44      34
    5e5        102      58（第二步：313 次停在 0.12 / 263 次达到容差）

小 CFL 下两者相同，大 CFL 下全局慢模态主导时加权明显更好。P0 细层没有 p 层，不加权（多层在 P0 上的验证数据都是
该口径）；块 Jacobi 档粗校正的粗层（`cell_coarse.py`）按粗层权重 `P^T w` 加权。

## 作用：K 循环（Notay & Vassilevski 2008）

    第 k 层两层作用    T_k(r) = z1 + M_k^{-1}(r - A_k z1)，  z1 = P_k W_{k+1}(P_k^T r)
    粗层近似逆         W_k   = 以 T_k 为预处理的 K_CYCLE_INNER 步灵活 GMRES（k >= 1）
    最粗层             W_L   = A_L^{-1}（稀疏 LU）

细层只做一次两层作用，不在细层上再套内层 Krylov。试过（2026-10-10，cube_demo SA P1 双时间步 dt=1e-4，
37.4 万单元，细层以两层作用为预处理、对已装配矩阵做 4 步灵活 GMRES）：前两次内迭代外层 GMRES 从 5 / 13 次
降到 1 / 12 次，随后 Newton 残差不降反升（2.3e4 -> 3.0e4），外层升到 110~308 次，第一个物理步 12 次内迭代
后线性求解连续失败（不加内层时 6 次内迭代收敛、660 s）。已装配矩阵是真实 Jacobian 的近似（冻结涡粘、只含
面邻居耦合），系统贴近不定时把它解得更准，放大的是两者在近零模态上的差。

`M_k` 是该层的块 ILU（细层就是块 ILU 预处理子本身）。粗层只做一次 ILU 光滑时近似逆太弱：
粗层精确求解（25313 个聚合体，LU 构造 425 s）的两层法要 90 次，V(1,0) 循环 142 次，
V(1,1) 发散（ILU 的 Richardson 迭代谱半径大于 1），W 循环 145 次；K 循环 3 步内层 101 次、
8 步 90 次，与精确粗层持平。内层步数（plate_demo P0 后期系统，到 1e-1）：1 步 153 次、
2 步 58 次、3 步 51 次、5 步 45 次（单次作用更贵，墙钟反而多），取 3。内层 Krylov 让
预处理随右端项变化，外层 GMRES 走灵活模式（`gmres.py`，`flexible = True`）。
"""

from typing import Optional
import numpy as np

from ..blocks.block_ilu import BlockCouplingStructure, BlockILUPreconditioner, factor_block_ilu, solve_block_ilu
from ..krylov.gmres import gmres_right
from ..blocks.preconditioner import PseudoTransientDiagonal
from .galerkin import assembled_matvec, galerkin_coarse_matrix, prolong, restrict, unit_row_weights

#: 最粗层未知量上限：不超过它就做稀疏直接解（plate_demo P0 实测 8e3 量级的 LU 分解
#: 与回代都在 0.1 s 以内；聚合层次的最粗节点数按它除以 n_var 取）。
COARSEST_DOF = 8000

#: 粗层（第 1 层起、最粗层除外）上内层灵活 GMRES 的固定步数。
K_CYCLE_INNER = 3


def preconditioner_hierarchy(struct: BlockCouplingStructure, high_order: bool, coarsest_nodes: Optional[int] = None):
    """块预处理的聚合层次（拓扑量，缓存在 `BlockJacobiCache` 里跨步复用）。

    P>=1（`high_order`）先做一层 p 粗化：每单元一个节点（单元内全部真实解点上取同一值，
    即单元均值模态），再在单元面邻接图上逐层聚合，直到节点数不超过 `coarsest_nodes`
    （缺省 `COARSEST_DOF/n_var`）。返回空列表表示单元数已不超过最粗层上限且没有 p 层
    可做（P0 小网格），用块 ILU 本身。聚合是确定性的：上限更小时得到的层次以上限更大
    时的层次为前缀（分布式全局粗层据此与本 rank 的多层共用同一组聚合，`global_coarse.py`）。
    """
    from .aggregation import build_hierarchy

    if coarsest_nodes is None:
        coarsest_nodes = max(1, COARSEST_DOF // struct.n_var)
    n = struct.n_real.size
    levels = [(np.arange(n, dtype=np.int64), n)] if high_order else []
    return levels + build_hierarchy(struct.indptr, struct.cols, n, coarsest_nodes)


class _Level:
    """一层块稀疏矩阵（对角块扁平存储 + 耦合块 CSR）、限制到下一层的行权重（`galerkin.restrict`，None 为全 1）及其
    ILU 分解。"""

    __slots__ = ("diag", "off", "struct", "inv_dtau", "n_sps", "row_w", "inv")

    def __init__(self, diag, off, struct, inv_dtau, n_sps, factor: bool, row_w=None):
        self.diag, self.off, self.struct = diag, off, struct
        self.inv_dtau = inv_dtau
        self.n_sps = int(n_sps)
        self.row_w = (unit_row_weights(struct.row_dof.shape[0], self.n_sps) if row_w is None
                      else np.ascontiguousarray(row_w, dtype=np.float64).reshape(struct.row_dof.shape[0], self.n_sps))
        self.inv = factor_block_ilu(diag, off, struct, inv_dtau, self.n_sps) if factor else None

    def matvec(self, x):
        s = self.struct
        out = np.empty_like(x)
        assembled_matvec(x, self.diag, self.off, s.row_dof, self.inv_dtau, s.indptr, s.cols, s.offset, s.data,
                         self.n_sps, s.n_var, out)
        return out

    def coarse_matrix(self, agg, n_agg):
        s = self.struct
        return galerkin_coarse_matrix(self.diag, self.off, s.row_dof, self.inv_dtau, s, agg, n_agg,
                                      self.n_sps, s.n_var, self.row_w)


def _level_from_scipy(A, n_var: int) -> _Level:
    """Galerkin 粗矩阵（scipy）-> 块稀疏层（每节点 1 个解点，PTC 已在对角块里）。"""
    B = A.tobsr(blocksize=(n_var, n_var))
    B.sum_duplicates()
    B.sort_indices()
    n = B.shape[0] // n_var
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(B.indptr))
    cols = np.asarray(B.indices, dtype=np.int64)
    blocks = np.asarray(B.data, dtype=np.float64)
    on_diag = rows == cols
    diag = np.zeros((n, n_var, n_var))
    diag[rows[on_diag]] = blocks[on_diag]
    off_rows, off_cols, off_blocks = rows[~on_diag], cols[~on_diag], blocks[~on_diag]
    indptr = np.concatenate([[0], np.cumsum(np.bincount(off_rows, minlength=n))]).astype(np.int64)
    struct = BlockCouplingStructure.from_csr(
        indptr, off_cols, np.arange(off_cols.size, dtype=np.int64) * n_var * n_var, off_blocks.reshape(-1),
        np.ones(n, dtype=np.int64), n_var)
    off = np.arange(n, dtype=np.int64) * n_var * n_var
    return _Level(diag.reshape(-1).astype(np.float32), off, struct, np.zeros(n), 1, factor=True)


class MultilevelPreconditioner(PseudoTransientDiagonal):
    """接口与对角预处理相同（`apply`）；向量是 cupy 数组时在主机上作用。"""

    __slots__ = ("_fine", "_smoother", "_levels", "_hierarchy", "_lu", "_n_var", "_xp")

    @property
    def flexible(self) -> bool:
        """K 循环的粗层内层 Krylov 让作用随右端项变化。"""
        return True

    def __init__(self, diag, off, struct: BlockCouplingStructure, hierarchy, dtau_flat, n_sps: int,
                 row_weights=None):
        """`diag/off`：细层对角块（`block_ilu.flatten_cell_blocks`）；`hierarchy`：
        `preconditioner_hierarchy` 的结果（至少一层）；`row_weights`：细层 `(n_cells, n_sps)` 限制权重（模块文档
        "p 层的限制权重"），None 为不加权。"""
        from scipy.sparse.linalg import splu

        from autoflowcfd.core.utils.array_module import array_module

        if not hierarchy:
            raise ValueError("多层预处理至少需要一层聚合（单元数已不超过最粗层上限时用块 ILU 本身）")
        self._xp = array_module(dtau_flat)
        super().__init__(dtau_flat, struct.n_var)
        dtau_host = np.asarray(dtau_flat.get() if hasattr(dtau_flat, "get") else dtau_flat,
                               dtype=np.float64).ravel()
        self._n_var = struct.n_var
        self._fine = _Level(diag, off, struct, 1.0 / dtau_host, n_sps, factor=False, row_w=row_weights)
        # 细层光滑沿用块 ILU 预处理子（它处理零填充槽位：dtau * v）
        self._smoother = BlockILUPreconditioner(diag, off, struct, dtau_host, n_sps)
        self._hierarchy = hierarchy
        self._levels = []
        level = self._fine
        for k, (agg, n_agg) in enumerate(hierarchy):
            A_c = level.coarse_matrix(agg, n_agg)
            if k == len(hierarchy) - 1:
                self._lu = splu(A_c.tocsc())
            else:
                level = _level_from_scipy(A_c, self._n_var)
                self._levels.append(level)

    def _smooth(self, k: int, level, r):
        if k == 0:
            return self._smoother.apply(r.reshape(-1, self._n_var)).reshape(-1)
        return solve_block_ilu(level.inv, level.off, level.struct, r, np.zeros_like(r), 1)

    def _two_grid(self, k: int, level, r):
        """第 k 层的一次两层作用：粗校正在前、一次 ILU 后光滑（见模块文档）。"""
        agg, n_agg = self._hierarchy[k]
        s = level.struct
        rc = restrict(r, s.row_dof, agg, n_agg, level.n_sps, s.n_var, level.row_w)
        z = np.empty_like(r)
        prolong(self._solve_level(k + 1, rc), s.row_dof, agg, level.n_sps, s.n_var, z)
        return z + self._smooth(k, level, r - level.matvec(z))

    def _solve_level(self, k: int, r):
        """近似 `A_k^{-1} r`（k >= 1）：最粗层直接解，其余层做 `K_CYCLE_INNER` 步以本层
        两层作用为预处理的灵活 GMRES（K 循环）。"""
        if k == len(self._hierarchy):
            return self._lu.solve(r)
        level = self._levels[k - 1]
        x, _, info, _ = gmres_right(level.matvec, r, lambda v: self._two_grid(k, level, v), rtol=0.0,
                                    restart=K_CYCLE_INNER, max_iter=K_CYCLE_INNER, flexible=True)
        if info < 0:
            # 粗层出现非有限值：如实传给外层 GMRES（它据此判线性求解失败、缩 dtau），
            # 不以零校正之类的值静默顶替
            return np.full_like(r, np.nan)
        return x

    def apply(self, v_flat):
        shape = v_flat.shape
        x = v_flat.get() if self._xp is not np else v_flat
        z = self._two_grid(0, self._fine, np.ascontiguousarray(x, dtype=np.float64).reshape(-1)).reshape(shape)
        return z if self._xp is np else self._xp.asarray(z)
