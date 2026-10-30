"""质量报告的通过 / 不通过判定与改进建议文本生成。

从 quality_validator.py 拆分出来：evaluate_quality 只依据阈值字典判定
MeshQualityReport 是否通过、写警告文本；generate_recommendations 只根据
报告 里已有的问题字段生成人类可读的改进建议。两者都只需要
报告 + thresholds，不依赖 MeshQualityValidator 实例的其它状态，所以
拆成自由函数而不是留在类里。
"""

from .quality_report import MeshQualityReport


def evaluate_quality(report: MeshQualityReport, thresholds: dict) -> None:
    """基于 thresholds 评估整体质量。

    Args:
        report: Quality report to evaluate
        thresholds: MeshQualityValidator.thresholds
    """
    # 检查关键失败项
    if report.negative_volumes > thresholds['max_negative_volumes']:
        report.passed = False
        report.warnings.append(
            f"严重：{report.negative_volumes} 个单元体积为负"
        )

    # 全局体积比现在仅供参考——见
    # MeshQualityReport 文档字符串了解为何不作为关卡。
    if report.volume_ratio > thresholds['max_volume_ratio']:
        report.warnings.append(
            f"提示：全局体积比 {report.volume_ratio:.2e} 超过 "
            f"{thresholds['max_volume_ratio']:.2e}：边界层渐变网格"
            f"本来如此，本身不是缺陷。真正要看的是下面的"
            f"相邻单元体积比。"
        )

    if report.adjacent_volume_ratio_max > thresholds['max_adjacent_volume_ratio']:
        report.passed = False
        report.warnings.append(
            f"高：最大相邻单元体积比 {report.adjacent_volume_ratio_max:.2f} "
            f"超过阈值 {thresholds['max_adjacent_volume_ratio']:.2f}："
            f"这些单元上 Green-Gauss 梯度重构（grad ~ 1/V）会严重"
            f"病态，并污染相邻单元的通量"
        )

    if report.orthogonality_max > thresholds['max_orthogonality_angle']:
        report.passed = False
        report.warnings.append(
            f"高：最大非正交角 {report.orthogonality_max:.1f} 度超过"
            f"阈值 {thresholds['max_orthogonality_angle']:.1f} 度"
        )

    if report.bl_max_aspect_ratio is not None and report.bl_max_aspect_ratio > thresholds['bl_max_aspect_ratio']:
        report.warnings.append(
            f"中：边界层区最大长宽比 {report.bl_max_aspect_ratio:.2f} 超过"
            f"阈值 {thresholds['bl_max_aspect_ratio']:.2f}"
        )
    if report.core_max_aspect_ratio is not None and report.core_max_aspect_ratio > thresholds['core_max_aspect_ratio']:
        report.warnings.append(
            f"中：核心区最大长宽比 {report.core_max_aspect_ratio:.2f} 超过"
            f"阈值 {thresholds['core_max_aspect_ratio']:.2f}"
        )
    if report.bl_max_aspect_ratio is None and report.max_aspect_ratio > thresholds['max_aspect_ratio']:
        report.warnings.append(
            f"中：最大长宽比 {report.max_aspect_ratio:.2f} 超过"
            f"阈值 {thresholds['max_aspect_ratio']:.2f}"
        )

    if report.max_skewness > thresholds['max_skewness']:
        report.passed = False
        report.warnings.append(
            f"高：最大偏斜度 {report.max_skewness:.4f} 超过阈值 "
            f"{thresholds['max_skewness']:.4f}"
        )

    if report.n_overlapping_cells > thresholds['max_overlapping_cells']:
        report.passed = False
        report.warnings.append(
            f"严重：{report.n_overlapping_cells} 个单元与不相邻"
            f"单元的面发生物理重叠"
        )
    if report.n_close_cell_pairs > 0:
        report.warnings.append(
            f"提示：{report.n_close_cell_pairs} 对单元已足够贴近，"
            f"参数再稍变就可能重叠"
            + (f"（最小间隙 {report.overlap_min_gap:.3e} m）" if report.overlap_min_gap is not None else "")
            + "，本身不是缺陷，详情见摘要"
        )


def generate_recommendations(report: MeshQualityReport, thresholds: dict) -> None:
    """基于质量问题生成改进建议。

    Args:
        report: Quality report with identified issues
        thresholds: MeshQualityValidator.thresholds
    """
    if report.negative_volumes > 0:
        report.recommendations.append(
            "修复负体积：检查面网格朝向并修复"
            "自相交单元"
        )

    if report.n_overlapping_cells > 0:
        report.recommendations.append(
            "修复重叠单元：通常是边界层挤出阵面穿过"
            "对面（如车底与地面的窄缝），或窄接缝处"
            "核心区填充的瑕疵；自动局部空腔重划分见网格修复流程"
            "（grid/mesh_gen/repair/mesh_repair.py）"
        )

    if report.adjacent_volume_ratio_max > thresholds['max_adjacent_volume_ratio']:
        report.recommendations.append(
            "降低相邻单元体积比：通常由物体尖锐凸边 / 角上的"
            "退化（薄片）四面体，或核心区填充里"
            " tetgen 尺寸突变造成；自动修复见"
            "网格修复流程（grid/mesh_gen/repair/mesh_repair.py）"
        )

    if report.orthogonality_max > thresholds['max_orthogonality_angle']:
        report.recommendations.append(
            "降低非正交角：对相关单元做光顺或局部重划分"
            "；超过这个角度 Green-Gauss 梯度精度急剧下降"
        )

    if (report.bl_max_aspect_ratio or 0) > thresholds['bl_max_aspect_ratio']:
        report.recommendations.append(
            "改善边界层区长宽比：减小 growth_rate 或首层"
            " min_cell_size"
        )
    if (report.core_max_aspect_ratio or report.max_aspect_ratio) > thresholds.get('core_max_aspect_ratio',
                                                                                  thresholds['max_aspect_ratio']):
        report.recommendations.append(
            "改善核心区长宽比：收紧 max_cell_size 渐变"
        )

    if report.max_skewness > 0.9:
        report.recommendations.append(
            "降低偏斜度：改善网格生成参数，考虑"
            "换算法或做光顺"
        )

    if not report.recommendations and report.passed:
        report.recommendations.append("网格质量良好，无需处理")
