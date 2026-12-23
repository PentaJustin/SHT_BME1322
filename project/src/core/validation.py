"""功能：检查一个输入输出对的质量。实现：逐列分类无效值，按原表查重，独立计算掩码。
用法：validate_pair(bundle, x, y)。输出：ValidationResult。依赖：NumPy、pandas、schemas。
"""

import numpy as np
import pandas as pd

from .schemas import DEFAULT_CONFIG, AnomalyRecord, ValidationResult


def sample_warning(x, y, config):
    # 人工排除后也要重新检查，常量或几乎不变的输出无法支持归一化误差比较。
    if len(x) < config.min_n:
        return f"有效样本不足，至少需要 {config.min_n} 行。"
    if len(np.unique(x)) < 2:
        return "输入恒定，无法辨识函数。"
    if np.max(np.abs(y)) == 0 or np.ptp(y / np.max(np.abs(y))) <= config.epsilon:
        return "输出近似恒定，R² 和归一化误差不可靠。"
    return ""


def validate_pair(bundle, x, y, config=DEFAULT_CONFIG):
    # 对每个变量独立记录问题，在两列均为有限值时才允许参与此输出的拟合。
    raw, numeric = bundle.raw_data, bundle.numeric_data
    if x == y or x not in raw or y not in raw:
        raise ValueError("请指定两个不同且存在的变量。")
    issues = []
    valid = np.ones(len(raw), dtype=bool)
    for col in (x, y):
        finite = np.isfinite(numeric[col].to_numpy())
        valid &= finite
        for i in np.flatnonzero(~finite):
            value = raw[col].iat[i]
            token = str(value).strip()
            if pd.isna(value) or not token:
                kind, reason = "missing", "单元格为空"
            elif token.lower().lstrip("+-") in {"nan", "inf", "infinity"}:
                kind, reason = "nonfinite", "不是有限数值"
            else:
                kind, reason = "text", "无法解析为数值"
            issues.append(AnomalyRecord(int(bundle.row_ids[i]), col, kind, str(value), reason))

    # 只提示后出现的整行副本，重复测量仍参与拟合。相同输入但不同输出不算重复。
    for i in np.flatnonzero(raw.duplicated().to_numpy()):
        issues.append(
            AnomalyRecord(
                int(bundle.row_ids[i]),
                y,
                "duplicate",
                str(raw[y].iat[i]),
                "整行与前文重复，请核对是否为重复测量",
            )
        )
    warning = sample_warning(numeric[x].to_numpy()[valid], numeric[y].to_numpy()[valid], config)
    return ValidationResult(valid, issues, warning)
