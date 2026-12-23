"""功能：对普通拟合执行 BIC 排序和绝对质量判断。实现：同样本比较、对数下限及稳定归一化。
用法：rank_candidates(fits)。输出：SelectionResult，保留被拒绝的相对排名。
依赖：NumPy、schemas。稳健损失不能作为普通高斯似然。
"""

import numpy as np

from .schemas import DEFAULT_CONFIG, Ranked, SelectionResult


def reliable(fit, config):
    # 同时约束解释方差与相对量程误差，避免高权重掩盖整体欠拟合。
    return fit is not None and fit.r2 >= config.min_r2 and fit.nrmse <= config.max_nrmse


def rank_candidates(fits, config=DEFAULT_CONFIG, warning=""):
    # 校验样本身份与拟合目标，不允许拿少拟合几行的结果与全量拟合比较。
    valid = [f for f in fits if f.status == "ok"]
    if not valid:
        return SelectionResult([], "NO_RELIABLE_MODEL", [warning or "没有可比较的候选。"])
    first = valid[0]
    if any(f.method != "ols" or not np.array_equal(f.row_ids, first.row_ids) for f in valid):
        raise ValueError("BIC 仅比较同一组观测上的普通拟合。")

    # 使用同一个响应尺度下限，多个精确解在数值误差内按参数个数区分。
    scale = np.max(np.abs(first.predicted + first.residuals))
    floor = max(config.epsilon * scale, np.finfo(float).tiny)
    ranked = []
    for fit in valid:
        bic = 2 * fit.n * np.log(max(fit.rmse, floor)) + fit.k * np.log(fit.n)
        ranked.append(Ranked(fit, float(bic), 0.0, bool(fit.rmse < floor)))
    ranked.sort(key=lambda r: r.bic)
    delta = np.array([r.bic - ranked[0].bic for r in ranked])
    weights = np.exp(-delta / 2)
    for item, weight in zip(ranked, weights / weights.sum()):
        item.weight = float(weight)

    # 相对排序与拒绝分别报告。近似等价时保留候选，不将权重解释为因果概率。
    notes = []
    if any(r.floored for r in ranked):
        notes.append("误差接近零，BIC 使用统一数值下限。")
    if len(delta) > 1 and delta[1] < 2:
        notes.append("前两名 ΔBIC 小于 2，当前样本难以区分。")
    if ranked[0].fit.model_id in {"proportional", "inverse"}:
        notes.append("幂指数取 1 或 −1 时可与正比或反比重合，请结合实验条件判断。")
    if warning or not reliable(ranked[0].fit, config):
        notes.append(warning or "首选模型未通过质量门限，暂停关系异常判断。")
        return SelectionResult(ranked, "NO_RELIABLE_MODEL", notes)
    return SelectionResult(ranked, "OK", notes)
