"""AutoFlowCFD V2.0 - 平均流粗校正的阶间转移算子：P_q 解点值 <-> P_p 解点值（`q = min(p - 1, 1)`）。

    延拓   P = _native_*_interp(q, p)：P_q 多项式在 P_p 解点上求值（`order_interp.py`）
    投影   Pi = (P^T M P)^{-1} P^T M，M = V^{-T} V^{-1}：参考单元上的精确 L2 投影（`Pi P = I`）

`V` 是模态基（参考单元上正交归一）在解点上的 Vandermonde，`M` 就是节点基的参考质量矩阵。DG 算子是在 L2 内积下
定义的，粗层算子 `Pi J P` 只有用这个投影才是 `J` 在 P_q 子空间上的 Galerkin 近似。其他投影都试过（2026-10-30，
方柱 SA P2，同一 Newton 线性系统），粗层块 ILU 全部失效：

    投影                         |D~^-1| 最大      P1 层块 ILU 作用
    精确 L2                      32（P2 细层 29）  正常
    (P^T W P)^{-1} P^T W，W 求积权重  约 5e7        发散（1e51 量级）
    P_p 多项式在 P_q 解点上求值       约 5e7        发散

投影只依赖阶数（参考单元量），不随单元几何变化，全程缓存。
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Tuple

import numpy as np

from .native_padding import real_sps_per_cell


def coarse_order(order: int) -> int:
    """`order` 阶细层对应的粗层阶数（P>=1）：P1 层（`q = 1`），P1 细层退到 P0 层（每单元一个节点）。"""
    if order < 1:
        raise ValueError(f"粗校正只用于 P>=1，收到 order={order}")
    return min(int(order) - 1, 1)


def coarse_real_sps(order: int) -> Tuple[int, int]:
    """粗层 `(棱柱, 四面体)` 每单元真实解点数。"""
    return real_sps_per_cell(coarse_order(order))


@dataclass(frozen=True)
class OrderTransfer:
    """两类单元的延拓 `(m, k)` 与投影 `(k, m)`（真实解点上，只读 float64）。"""
    prolong_prism: np.ndarray
    prolong_tet: np.ndarray
    project_prism: np.ndarray
    project_tet: np.ndarray

    def prolong(self, is_prism: bool) -> np.ndarray:
        return self.prolong_prism if is_prism else self.prolong_tet

    def project(self, is_prism: bool) -> np.ndarray:
        return self.project_prism if is_prism else self.project_tet


def _reference_mass_prism(order: int) -> np.ndarray:
    from .native_prism.basis import build_native_prism_nodes, build_native_prism_vandermonde

    v_inv = np.linalg.inv(build_native_prism_vandermonde(order, build_native_prism_nodes(order))[0])
    return v_inv.T @ v_inv


def _reference_mass_tet(order: int) -> np.ndarray:
    from .native_tet.basis import build_native_tet_operators, restricted_tet_modes
    from .native_tet.overintegration import _native_modal_vandermonde

    v_inv = np.linalg.inv(_native_modal_vandermonde(build_native_tet_operators(order)[0],
                                                    restricted_tet_modes(order)))
    return v_inv.T @ v_inv


@lru_cache(maxsize=None)
def coarse_order_transfer(order: int) -> OrderTransfer:
    """`order` 阶细层到粗层的转移算子（模块文档）。"""
    from .order_interp import _native_prism_interp, _native_tet_interp

    q = coarse_order(order)
    m_prism, m_tet = real_sps_per_cell(order)
    k_prism, k_tet = real_sps_per_cell(q)
    pp = _native_prism_interp(q, order)[:m_prism, :k_prism]
    pt = _native_tet_interp(q, order)[:m_tet, :k_tet]
    out = []
    for prolong, mass in ((pp, _reference_mass_prism(order)), (pt, _reference_mass_tet(order))):
        project = np.linalg.solve(prolong.T @ mass @ prolong, prolong.T @ mass)
        out += [prolong, project]
    for a in out:
        a.setflags(write=False)
    return OrderTransfer(prolong_prism=out[0], project_prism=out[1], prolong_tet=out[2], project_tet=out[3])
