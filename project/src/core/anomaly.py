"""功能：计算单列离群和关系偏差。实现：IQR 围栏与残差修正 Z 分数，使用数值下限。
用法：分别调用 iqr_records 和 residual_records。输出：带原始行号的依据及尺度说明。
依赖：NumPy、schemas。调用方决定是否存在可信候选。
"""

import numpy as np

from .schemas import AnomalyRecord


def iqr_records(bundle, columns, mask, config):
    # 两列均按当前有效行估计四分位数，恒定列或样本过少时跳过该列。
    rows = []
    if mask.sum() < 4:
        return rows
    for col in columns:
        values = bundle.numeric_data[col].to_numpy()[mask]
        with np.errstate(over="ignore", invalid="ignore"):
            q1, q3 = np.percentile(values, [25, 75])
            width = q3 - q1
            low, high = q1 - config.iqr * width, q3 + config.iqr * width
        if not np.isfinite([low, high]).all() or width <= 0:
            continue
        for i in np.flatnonzero((values < low) | (values > high)):
            rows.append(
                AnomalyRecord(
                    int(bundle.row_ids[mask][i]),
                    col,
                    "iqr",
                    str(values[i]),
                    f"超出 {config.iqr:g} IQR 围栏 [{low:.5g}, {high:.5g}]",
                    threshold=float(low if values[i] < low else high),
                )
            )
    return rows


def residual_records(fit, threshold, config, column):
    # MAD 为零时保留量纲一致的尺度下限，避免精确曲线上的浮点舍入被误报。
    if fit.n < config.min_n:
        return [], "样本不足"
    r = fit.residuals
    y = fit.predicted + r
    median = np.median(r)
    mad = np.median(np.abs(r - median))
    floor = max(np.max(np.abs(y)) * config.epsilon, np.finfo(float).tiny)
    z = 0.6745 * (r - median) / max(mad, floor)
    note = f"MAD={mad:.4g}" if mad >= floor else f"MAD 采用下限 {floor:.4g}"

    # 记录残差符号和模型来源，大量命中可能源于异方差或候选族失配。
    rows = [
        AnomalyRecord(
            int(fit.row_ids[i]),
            column,
            "residual",
            str(y[i]),
            f"{fit.method} 残差 |Z| > {threshold:g}",
            float(fit.predicted[i]),
            float(r[i]),
            float(z[i]),
            threshold,
            fit.model_id,
        )
        for i in np.flatnonzero(np.abs(z) > threshold)
    ]
    if len(rows) > 0.15 * fit.n:
        note += "，命中较多，请检查异方差或模型失配"
    return rows, note
