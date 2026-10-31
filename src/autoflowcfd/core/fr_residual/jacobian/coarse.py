"""AutoFlowCFD V2.0 - 平均流单元块装配的粗层约化（块 Jacobi 档的粗校正用）。

粗校正（`time_integration/implicit/coarse/cell_coarse.py`）要的是粗层块（`fr/coarse_transfer.py` 的投影 `Pi` 与延拓 `P`）

    A_1[c, y] = Pi_c J_cy P_y        （面邻居单元对）
    A_1[c, c] = Pi_c J_cc P_c

完整耦合块（块 ILU 档，`coupling.py`）在 P2 大网格上几十 GB，这里不存它：界面核每算出一个耦合槽位就当场约化并累加到
所属单元对（`transform.py::coarse_reduce_slot`；同色面不共享单元，行单元在一个颜色内唯一，累加无写冲突），对角
粗块由收尾后的 `J_cc` 约化（`coarse_diag_kernel`），人工粘性的标量耦合块（规模是平均流耦合块的 1/25）按单元对约化
后并入。结果与块 ILU 档的耦合块同一种布局（`CouplingBlocks`，棱柱 / 四面体四组），下游直接复用。

槽位与单元对：`coupling.py::cross_slots` 给出全部槽位，同一单元对（四边形面的两条来源记录、两侧都是同一列单元的
来源）共用一个粗块。
"""

from dataclasses import dataclass
from typing import List

import numpy as np

from .coupling import CouplingBlocks, CouplingGroup, cross_slots
from .faces import N_CROSS_SOURCES

#: 人工粘性耦合块约化的分块大小（单元对数）：逐对的临时量是粗块本身的大小。
_SCALAR_CHUNK_PAIRS = 16384


@dataclass
class CoarsePairGroup:
    """一组 (行类型, 列类型) 的单元对（可含对角，收尾时并入对角块）：块在扁平数组 `start` 起连续存放，
    每块 `(k_row * 5, k_col * 5)`。"""
    row_is_prism: bool
    col_is_prism: bool
    rows: np.ndarray
    cols: np.ndarray
    start: int
    k_row: int
    k_col: int

    def view(self, data) -> np.ndarray:
        """该组的块 `(n_pairs, k_row * 5, k_col * 5)`（`data` 的视图）。"""
        n = self.rows.size
        k5r, k5c = self.k_row * 5, self.k_col * 5
        return data[self.start:self.start + n * k5r * k5c].reshape(n, k5r, k5c)


@dataclass
class CoarsePairLayout:
    """界面核的粗块去向：`offset[f, side, src]` 为该槽位所属单元对的块在扁平数组里的起点（-1 为槽位不存在），
    `expected_col` 为该槽位的列单元（界面核写回的必须与它一致）。"""
    offset: np.ndarray
    expected_col: np.ndarray
    size: int
    groups: List[CoarsePairGroup]


def coarse_pair_layout(flat, n_cells: int, n_prism: int, k_prism: int, k_tet: int) -> CoarsePairLayout:
    rows, cols, keys = cross_slots(flat, include_partner=True)
    uniq, inv = np.unique(rows * int(n_cells) + cols, return_inverse=True)
    pair_rows = (uniq // n_cells).astype(np.int64)
    pair_cols = (uniq % n_cells).astype(np.int64)
    group = 2 * (pair_rows >= n_prism) + (pair_cols >= n_prism)     # 0: P-P, 1: P-T, 2: T-P, 3: T-T
    order = np.argsort(group, kind="stable")
    k_row = np.where(pair_rows < n_prism, k_prism, k_tet)
    k_col = np.where(pair_cols < n_prism, k_prism, k_tet)
    sizes = 25 * (k_row * k_col)[order]
    pair_offset = np.empty(uniq.size, dtype=np.int64)
    pair_offset[order] = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    offset = -np.ones((flat.n_faces, 2, N_CROSS_SOURCES), dtype=np.int64)
    offset[keys[:, 0], keys[:, 1], keys[:, 2]] = pair_offset[inv]
    expected = -np.ones_like(offset)
    expected[keys[:, 0], keys[:, 1], keys[:, 2]] = cols
    groups = []
    for g in range(4):
        sel = order[group[order] == g]
        if sel.size:
            row_p, col_p = g < 2, g % 2 == 0
            groups.append(CoarsePairGroup(row_p, col_p, pair_rows[sel], pair_cols[sel], int(pair_offset[sel[0]]),
                                          k_prism if row_p else k_tet, k_prism if col_p else k_tet))
    return CoarsePairLayout(offset, expected, int(sizes.sum()), groups)


def add_scalar_coupling_coarse(data, layout: CoarsePairLayout, scalar, transfer, gamma, use_gamma: bool,
                               n_cells: int) -> None:
    """标量耦合块（`-L_nu`，Newton 空间、作用到每个守恒变量：`B[s,a,t,d] += G_s[a,d] scalar[s,t]`）约化并累加到
    粗块：`A_1[k,a,l,d] += sum_s Pi[k,s] G_s[a,d] (scalar P)[s,l]`。单元对必须在 `layout` 里。"""
    by_type = {(g.row_is_prism, g.col_is_prism): g for g in layout.groups}
    for s in scalar.groups:
        if not s.rows.size:
            continue
        g = by_type.get((s.row_is_prism, s.col_is_prism))
        if g is None:
            raise RuntimeError("标量耦合块的单元对类型不在平均流粗块布局里")
        key_all = g.rows * int(n_cells) + g.cols
        key = s.rows * int(n_cells) + s.cols
        pos = np.searchsorted(key_all, key)
        if np.any(pos >= key_all.size) or np.any(key_all[np.minimum(pos, key_all.size - 1)] != key):
            raise RuntimeError("标量耦合块的单元对不在平均流粗块布局里")
        project, prolong = transfer.project(s.row_is_prism), transfer.prolong(s.col_is_prism)
        n_real = project.shape[1]
        target = g.view(data).reshape(g.rows.size, g.k_row, 5, g.k_col, 5)
        for lo in range(0, s.rows.size, _SCALAR_CHUNK_PAIRS):
            hi = min(lo + _SCALAR_CHUNK_PAIRS, s.rows.size)
            sp = np.asarray(s.blocks[lo:hi], dtype=np.float64) @ prolong
            if use_gamma:
                contrib = np.einsum("ks,gsl,gsad->gkald", project, sp,
                                    np.asarray(gamma[s.rows[lo:hi], :n_real], dtype=np.float64), optimize=True)
            else:
                reduced = project @ sp
                contrib = np.zeros((hi - lo, g.k_row, 5, g.k_col, 5))
                for a in range(5):
                    contrib[:, :, a, :, a] = reduced
            target[pos[lo:hi]] += contrib.astype(target.dtype)


def finish_coarse_blocks(data, layout: CoarsePairLayout, diag_prism, diag_tet, n_prism: int) -> CouplingBlocks:
    """单元对里行列相同的（来源单元就是行单元本身）并入对角块（`(n, k*5, k*5)`，原地），其余作为耦合块。"""
    groups = []
    for g in layout.groups:
        blocks = g.view(data)
        on = g.rows == g.cols
        if np.any(on):
            if g.row_is_prism:
                diag_prism[g.rows[on]] += blocks[on]
            else:
                diag_tet[g.rows[on] - n_prism] += blocks[on]
            off = ~on
            groups.append(CouplingGroup(g.row_is_prism, g.col_is_prism, g.rows[off], g.cols[off], blocks[off]))
        else:
            groups.append(CouplingGroup(g.row_is_prism, g.col_is_prism, g.rows, g.cols, blocks))
    return CouplingBlocks(groups=groups)
