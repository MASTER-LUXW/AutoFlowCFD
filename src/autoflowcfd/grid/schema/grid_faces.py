"""有限体积法通量计算的网格面数据结构。

提供 FaceData 类，存储面连接关系和几何属性，
用于有限体积法计算。
"""

import numpy as np
from typing import Optional
from dataclasses import dataclass


@dataclass
class FaceData:
    """面数据结构（用于 FVM 通量计算）

    存储面的连接关系和几何属性，用于有限体积法计算。

    属性:
        connectivity: 面连接关系, int32, shape=(N_faces, 2)
                     每行包含构成边/面的 2 个节点索引
        area: 面面积数组, float64, shape=(N_faces,)
             每个面的面积（m^2）
        normal: 面法向量数组, float64, shape=(N_faces, 3)
                每个面的单位法向量
        center: 面中心坐标, float64, shape=(N_faces, 3)
                每个面的中心坐标

    示例:
        >>> faces = FaceData(
        ...     connectivity=np.array([[0, 1], [1, 2], [2, 0]], dtype=np.int32),
        ...     area=np.array([1.0, 1.0, 1.0]),
        ...     normal=np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]]),
        ...     center=np.array([[0.5, 0, 0], [1, 0.5, 0], [0.5, 0.5, 0]])
        ... )
        >>> print(f"Number of faces: {faces.count}")
        >>> print(f"Total area: {faces.area.sum():.6f} m^2")
    """
    connectivity: np.ndarray  # int32, shape=(N_faces, 2) - 内部面的左右单元, 边界面右=-1
    area: np.ndarray  # float64, shape=(N_faces,) - 标量面面积 (m^2)
    normal: np.ndarray  # float64, shape=(N_faces, 3) - 单位法向量
    center: np.ndarray  # float64, shape=(N_faces, 3) - 面中心坐标
    # int32, shape=(N_faces, 3) - 三角面角点节点索引（见 FaceExtractor.extract_faces）；未设置时为 None
    node_connectivity: Optional[np.ndarray] = None
    _area_vectors: Optional[np.ndarray] = None  # float64, shape=(N_faces, 3) - 面积向量 (normal * area)，内部使用

    def __post_init__(self):
        """验证面数据一致性

        抛出异常:
            ValueError: 如果数组形状或数据类型无效
        """
        n_faces = self.connectivity.shape[0]

        # 检查连接关系形状
        if len(self.connectivity.shape) != 2:
            raise ValueError(
                f"connectivity 必须是二维数组，实际形状 {self.connectivity.shape}"
            )
        if self.connectivity.shape[1] != 2:
            raise ValueError(
                f"面 connectivity 必须有 2 列，"
                f"实际 {self.connectivity.shape[1]} 列"
            )

        # 检查其他数组的形状
        if self.area.shape != (n_faces,):
            raise ValueError(
                f"area 形状 {self.area.shape} 与 "
                f"connectivity 数量 {n_faces} 不一致"
            )
        if self.normal.shape != (n_faces, 3):
            raise ValueError(
                f"normal 形状 {self.normal.shape} 与 "
                f"connectivity 数量 {n_faces} 不一致"
            )
        if self.center.shape != (n_faces, 3):
            raise ValueError(
                f"center 形状 {self.center.shape} 与 "
                f"connectivity 数量 {n_faces} 不一致"
            )
        if self._area_vectors is not None and self._area_vectors.shape != (n_faces, 3):
            raise ValueError(
                f"内部 area_vectors 形状 {self._area_vectors.shape} 与 "
                f"connectivity 数量 {n_faces} 不一致"
            )
        if self.node_connectivity is not None and self.node_connectivity.shape != (n_faces, 3):
            raise ValueError(
                f"node_connectivity 形状 {self.node_connectivity.shape} 与 "
                f"connectivity 数量 {n_faces} 不一致"
            )

        # 检查数据类型
        if self.connectivity.dtype != np.int32:
            raise ValueError(f"connectivity 必须是 int32，实际 {self.connectivity.dtype}")
        if self.area.dtype != np.float64:
            raise ValueError(f"area 必须是 float64，实际 {self.area.dtype}")
        if self.normal.dtype != np.float64:
            raise ValueError(f"normal 必须是 float64，实际 {self.normal.dtype}")
        if self.center.dtype != np.float64:
            raise ValueError(f"center 必须是 float64，实际 {self.center.dtype}")

        # 面积必须为正：退化 / 零面积面说明网格有缺陷。2026-10-19（I-129）以前这里静默删除这些面（只打 warning），
        # 单元因此缺面、拓扑不封闭，下游面连接与边界识别在错误拓扑上继续
        bad = np.flatnonzero(~(self.area > 0))
        if bad.size:
            examples = "; ".join(f"面 {int(f)} 面积 {self.area[f]:.3e} 单元 {self.connectivity[f].tolist()}"
                                 for f in bad[:5])
            raise ValueError(f"{bad.size} 个面的面积不为正（退化面，网格有缺陷）：{examples}")

        # 确保连续内存布局
        if not self.connectivity.flags['C_CONTIGUOUS']:
            self.connectivity = np.ascontiguousarray(self.connectivity)
        if not self.area.flags['C_CONTIGUOUS']:
            self.area = np.ascontiguousarray(self.area)
        if not self.normal.flags['C_CONTIGUOUS']:
            self.normal = np.ascontiguousarray(self.normal)
        if not self.center.flags['C_CONTIGUOUS']:
            self.center = np.ascontiguousarray(self.center)
        if self.node_connectivity is not None and not self.node_connectivity.flags['C_CONTIGUOUS']:
            self.node_connectivity = np.ascontiguousarray(self.node_connectivity)

    @property
    def count(self) -> int:
        """获取面数量"""
        return self.connectivity.shape[0]

    @property
    def n_interior_faces(self) -> int:
        """获取内部面数量（连接两个单元的面）"""
        return int(np.sum(self.connectivity[:, 1] >= 0))

    @property
    def n_boundary_faces(self) -> int:
        """获取边界面上数量（只属于一个单元的面）"""
        return int(np.sum(self.connectivity[:, 1] < 0))

    @property
    def area_vectors(self) -> np.ndarray:
        """获取面积向量数组（法向量×面积），用于通量计算

        Returns:
            np.ndarray: 面积向量, shape=(N_faces, 3)
        """
        if self._area_vectors is None:
            # 计算面积向量（缓存）
            self._area_vectors = self.normal * self.area.reshape(-1, 1)
        return self._area_vectors

    def get_boundary_face_indices(self) -> np.ndarray:
        """获取边界面的索引数组

        Returns:
            np.ndarray: 边界面索引, dtype=int32
        """
        return np.where(self.connectivity[:, 1] < 0)[0].astype(np.int32)

    def get_interior_face_indices(self) -> np.ndarray:
        """获取内部面的索引数组

        Returns:
            np.ndarray: 内部面索引, dtype=int32
        """
        return np.where(self.connectivity[:, 1] >= 0)[0].astype(np.int32)
