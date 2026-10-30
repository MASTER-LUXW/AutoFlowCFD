"""
AutoFlowCFD - 周期边界面配对 (从 face_connectivity.py 拆出，控制单文件行数)

把两组周期边界面按几何位置一一配对，合并成周期内部面，供
HighOrderMesh.load_from_volume_mesh 在构建 face_flux_points 之前调用。
"""

from typing import Dict

import numpy as np
from loguru import logger

from .face_connectivity import FaceTopologyError, FRFaceConnectivity


def pair_periodic_boundary_faces(
    face_conn: FRFaceConnectivity,
    boundary_faces: Dict[str, np.ndarray],
    group_a: str,
    group_b: str,
    translation: np.ndarray,
    tol_scale: float = 1e-6,
) -> FRFaceConnectivity:
    """把 `group_a`/`group_b` 两组边界面按几何位置一一配对，合并成周期
    内部面（`is_boundary=False`），必须在 `build_face_flux_points` 之前
    调用（配对结果要参与它的 owner/邻居 分组，见模块文档
    face_translation 字段说明）。

    周期面物理上不重合（相差一个平移向量 translation：group_a 上一点
    + translation = group_b 上对应点），FaceExtractor 按共享节点号去重
    时天然找不到这种配对关系（节点号完全不同），只能在这里作为拓扑
    构建的下一步、按几何位置显式配对。

    每一对匹配的 (face_a, face_b) 合并成*一条*内部面记录（复用 face_a
    的记录位置：neighbor_cell/neighbor_cube_face 借用 face_b 的
    owner_cell/owner_cube_face，因为 face_b 在它自己的 owner 单元里
    已经独立解出了正确的局部立方体面），face_b 的记录被丢弃——这与
    普通内部面"一条记录同时描述 owner 和 邻居"的约定完全一致，不
    是"一个物理面两条记录"。

    Args:
        face_conn: build_face_connectivity 的输出（尚未做任何周期配对）
        boundary_faces: 逐面边界组 `BoundaryMap.faces`（体网格节点编号的三角形），两组的面按节点三元组精确取出
            （2026-10-22 I-130 以前按 owner 单元筛选，角点单元的其它边界面（如壁面）会混进候选，要靠法向二次筛选）。
        group_a, group_b: 待配对的两个边界组名
        translation: (3,) 从 group_a 到 group_b 的平移向量。约定：
            group_a/group_b 所在的边界面必须是与 translation 垂直的平面
            （这是"平移周期性"本身的数学定义——只有法向量与平移方向平行
            的两组平直边界面，才可能通过纯平移一一重合），本函数据此用
            面法向量与 translation 方向的对齐程度识别真正落在该周期面上
            的候选面。
        tol_scale: 匹配容差相对于平移向量模长的比例

    Returns:
        新的 FRFaceConnectivity，group_a/group_b 的边界面已合并为内部面，
        其余面不变；总面数减少（配对成功的每一对减少 1 条记录）

    抛出异常:
        FaceTopologyError: 两组面数量不一致、存在无法在容差内匹配到对应
            点的面、或存在法向量与 translation 方向既不明显平行也不明显
            正交的"暧昧"候选面——都不做静默丢弃/兜底，意味着网格在周期
            方向上不是真正平直共形周期的，必须先修好网格。
    """
    from scipy.spatial import cKDTree

    translation = np.asarray(translation, dtype=np.float64)
    translation_norm = float(np.linalg.norm(translation))
    if translation_norm < 1e-300:
        raise ValueError(f"周期平移向量不能为零，实际 {translation.tolist()}")
    translation_dir = translation / translation_norm

    from .face_connectivity_boundary_tags import face_group_codes

    boundary_idx = face_conn.get_boundary_face_indices()
    codes, _ = face_group_codes(face_conn.face_node_ids[boundary_idx],
                                {group_a: boundary_faces[group_a], group_b: boundary_faces[group_b]})

    # 平移周期性的定义：周期面是与平移向量垂直的平面，两组的每个面法向都必须与平移方向平行
    normal_align_parallel = 1.0 - 1e-6

    def _on_periodic_plane(idx: np.ndarray, group_name: str) -> np.ndarray:
        align = np.abs(face_conn.normal[idx] @ translation_dir)
        off = np.flatnonzero(align < normal_align_parallel)
        if off.size:
            raise FaceTopologyError(
                f"周期组 '{group_name}'：{off.size} 个面的法向与平移方向 "
                f"{translation_dir.tolist()} 不平行（|cos θ|："
                f"{sorted(np.round(align[off], 4).tolist())[:10]}）：周期边界面"
                f"不是平面或不垂直于平移向量。")
        return idx

    idx_a = _on_periodic_plane(boundary_idx[codes == 0], group_a)
    idx_b = _on_periodic_plane(boundary_idx[codes == 1], group_b)

    if len(idx_a) != len(idx_b):
        raise FaceTopologyError(
            f"周期配对 '{group_a}'<->'{group_b}' 面数不一致："
            f"{len(idx_a)} 对 {len(idx_b)}：网格在两个周期面之间"
            f"不协调（两侧的面划分必须一一对应）。"
        )

    tol = tol_scale * max(float(np.linalg.norm(translation)), 1.0)
    centers_a_shifted = face_conn.center[idx_a] + translation[np.newaxis, :]
    tree_b = cKDTree(face_conn.center[idx_b])
    dist, match_in_b = tree_b.query(centers_a_shifted, k=1)

    if len(set(match_in_b.tolist())) != len(idx_b) or np.any(dist > tol):
        bad = np.flatnonzero(dist > tol)
        raise FaceTopologyError(
            f"周期配对 '{group_a}'<->'{group_b}' 几何匹配失败："
            f"容差 {tol:.3e}（平移 {translation.tolist()}）内，"
            f"{len(bad)}/{len(idx_a)} 个面未匹配或重复。两个周期面上的"
            f"网格划分必须相同（平移后节点逐一重合）。"
        )

    faces_b_matched = idx_b[match_in_b]

    owner_cell = face_conn.owner_cell.copy()
    neighbor_cell = face_conn.neighbor_cell.copy()
    owner_cube_face = face_conn.owner_cube_face.copy()
    neighbor_cube_face = face_conn.neighbor_cube_face.copy()
    is_boundary = face_conn.is_boundary.copy()
    face_translation = face_conn.face_translation.copy()

    neighbor_cell[idx_a] = face_conn.owner_cell[faces_b_matched]
    neighbor_cube_face[idx_a] = face_conn.owner_cube_face[faces_b_matched]
    is_boundary[idx_a] = False
    face_translation[idx_a] = translation

    keep_mask = np.ones(face_conn.n_faces, dtype=bool)
    keep_mask[faces_b_matched] = False

    logger.info(
        f"已把 {len(idx_a)} 个周期边界面（'{group_a}' <-> '{group_b}'，"
        f"平移 {translation.tolist()}）配对为内部面。"
    )

    return FRFaceConnectivity(
        owner_cell=owner_cell[keep_mask],
        neighbor_cell=neighbor_cell[keep_mask],
        owner_cube_face=owner_cube_face[keep_mask],
        neighbor_cube_face=neighbor_cube_face[keep_mask],
        normal=face_conn.normal[keep_mask],
        area=face_conn.area[keep_mask],
        center=face_conn.center[keep_mask],
        face_node_ids=face_conn.face_node_ids[keep_mask],
        is_boundary=is_boundary[keep_mask],
        face_translation=face_translation[keep_mask],
    )


def apply_periodic_pairing_from_boundary_map(face_conn: FRFaceConnectivity, boundary_map) -> FRFaceConnectivity:
    """扫描 `boundary_map`（grid/schema/grid_boundaries.py::BoundaryMap）里
    所有 `bc_type=='PERIODIC'` 的边界组，按 `parameters[name]` 里的
    `paired_with`/`translation` 逐对调用 `pair_periodic_boundary_faces`。

    `parameters[name]` 约定（由直接构造 BoundaryMap 的调用方填入，例如 `tests/validation/_periodic_mesh.py`；
    CLI 不提供周期边界配置）：
        {"paired_with": "<另一侧边界组名>", "translation": [tx,ty,tz]}
    只需在配对两侧之一填写（另一侧若也标了 PERIODIC 但没填 参数，
    仍会被从已处理一侧正确配对、跳过重复处理；若两侧都填了，要求
    互相指向对方且平移向量互为相反数，否则报错——避免配置自相矛盾时
    静默按其中一侧为准）。

    Args:
        face_conn: build_face_connectivity 的输出
        boundary_map: 提供 .bc_types / .faces / .get_parameters() 的对象
            （BoundaryMap 实例，或具备同名接口的对象）

    Returns:
        完成全部周期配对后的 FRFaceConnectivity；若没有任何 PERIODIC 组，
        原样返回 face_conn（不做拷贝）
    """
    periodic_names = [name for name, t in boundary_map.bc_types.items() if t == "PERIODIC"]
    if not periodic_names:
        return face_conn

    processed = set()
    for name in periodic_names:
        if name in processed:
            continue
        params = boundary_map.get_parameters(name)
        paired_with = params.get("paired_with")
        translation = params.get("translation")
        if paired_with is None or translation is None:
            raise ValueError(
                f"边界组 '{name}' 的 bc_type=PERIODIC，但参数里缺少 "
                f"'paired_with' / 'translation'：周期组"
                f"必须同时给出（见 apply_periodic_pairing_from_boundary_map 文档）。"
            )
        if paired_with not in boundary_map.bc_types or boundary_map.bc_types[paired_with] != "PERIODIC":
            raise ValueError(
                f"边界组 '{name}' 配对到 '{paired_with}'，但该组"
                f"不存在或自身不是 bc_type=PERIODIC。"
            )
        other_params = boundary_map.get_parameters(paired_with)
        if other_params.get("paired_with") not in (None, name):
            raise ValueError(
                f"周期配对不一致：'{name}' 指向 '{paired_with}'，但 "
                f"'{paired_with}' 指向 '{other_params.get('paired_with')}' 而不是回到 '{name}'。"
            )
        other_translation = other_params.get("translation")
        if other_translation is not None and not np.allclose(
            np.asarray(other_translation, dtype=np.float64), -np.asarray(translation, dtype=np.float64)
        ):
            raise ValueError(
                f"周期配对的平移量不一致：'{name}'（{translation}）与 "
                f"'{paired_with}'（{other_translation}）必须严格相反。"
            )

        face_conn = pair_periodic_boundary_faces(
            face_conn, boundary_map.faces, name, paired_with, np.asarray(translation, dtype=np.float64)
        )
        processed.add(name)
        processed.add(paired_with)

    return face_conn
