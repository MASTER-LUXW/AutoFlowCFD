"""物理坐标 -> 参考坐标的 Newton 反解在离原点远的小单元上（舍入下限 `eps |x|` 远大于 `1e-13 h`）：壁面模型匹配点
（`core/turbulence/wall_model/matching.py::_locate`）与探针定位（`core/probes/locate.py::_prism_rst`）都在单元局部坐标里解，
收敛并且参考坐标精确到坐标本身的表示误差。2026-11 以前 cube_demo 79 万单元 P2 升阶时匹配点反解报"未收敛"，同样的
探针会被判在计算域外。"""

import numpy as np
import pytest

from autoflowcfd.core.probes.locate import _prism_contains, _prism_map, _prism_rst
from autoflowcfd.core.turbulence.wall_model import matching as wm
from autoflowcfd.fr.native_prism.basis import build_native_prism_nodes
from autoflowcfd.fr.native_tet.basis import build_native_tet_operators

EPS = np.finfo(np.float64).eps


def _affine(rng, h):
    return h * (np.eye(3) + 0.3 * rng.standard_normal((3, 3)))


@pytest.mark.parametrize("prism", [False, True])
@pytest.mark.parametrize("order", [1, 2, 3])
@pytest.mark.parametrize("h,d", [(1e-2, 0.0), (2e-4, 6.0), (2e-4, 60.0)])
def test_matching_point_inversion_converges_far_from_the_origin(prism, order, h, d):
    rng = np.random.default_rng(order + 10 * prism)
    ref = build_native_prism_nodes(order) if prism else build_native_tet_operators(order)[0]
    n = 100
    offsets = rng.uniform(-d, d, (n, 3))
    X = np.stack([ref @ _affine(rng, h).T + offsets[k] for k in range(n)])
    target = np.tile(np.array([-0.4, -0.4, 0.1]) if prism else np.array([-0.6, -0.5, -0.5]), (n, 1))
    phi, _ = wm._nodal_basis(order, prism, target)
    x = np.einsum('ns,nsd->nd', phi, X)
    xi = wm._locate(order, prism, X, x)
    # 参考坐标的误差下限：目标点与解点坐标各自的表示误差 eps |x|，经映射放大 1/h（映射常数 O(1)）
    bound = 64 * EPS * (1.0 + d) / h
    assert np.abs(xi - target).max() <= bound, (np.abs(xi - target).max(), bound)


def test_probe_prism_location_far_from_the_origin():
    rng = np.random.default_rng(1)
    base = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    unit = np.vstack([base, base + [0.0, 0.0, 1.0]])
    for _ in range(200):
        V = unit @ _affine(rng, 2e-4).T + rng.uniform(-6.0, 6.0, 3)
        rst_true = np.array([-0.4, -0.4, 0.1])
        x, _ = _prism_map(V, rst_true)
        rst = _prism_rst(V, x)
        assert _prism_contains(rst)
        # 映射回物理空间与目标点只差坐标的表示误差（参考坐标误差还要乘上随机映射的条件数，不直接比）
        x_back, _ = _prism_map(V, rst)
        assert np.linalg.norm(x_back - x) <= 64 * EPS * np.abs(x).max()
