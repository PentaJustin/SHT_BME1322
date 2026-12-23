"""功能：运行一对变量的可追溯分析。实现：校验、普通排名、分层检测和有界稳健复查。
用法：analyze_pair(bundle, x, y, excluded=行号集合)。输出：AnalysisResult，不更改源表。
依赖：NumPy、schemas、validation、fitting、function_registry、model_selection、anomaly。
"""

import numpy as np

from .anomaly import iqr_records, residual_records
from .fitting import fit_candidates, fit_model
from .function_registry import REGISTRY
from .model_selection import rank_candidates, reliable
from .schemas import DEFAULT_CONFIG, AnalysisResult, Review, Stage
from .validation import sample_warning, validate_pair


def analyze_pair(
    bundle, x, y, config=DEFAULT_CONFIG, excluded=(), requested=False, advance=lambda stage: None
):
    # 有效性由原始数据决定，排除仅影响本次计算。回调让控制器跟踪真实工具执行顺序。
    validation = validate_pair(bundle, x, y, config)
    mask = validation.valid_mask & ~np.isin(bundle.row_ids, list(excluded))
    xx, yy = (bundle.numeric_data[c].to_numpy()[mask] for c in (x, y))
    warning = sample_warning(xx, yy, config)
    advance(Stage.DATA_VALIDATED)
    fits = [] if warning else fit_candidates(xx, yy, bundle.row_ids[mask], config)
    advance(Stage.MODEL_FITTED)
    selection = rank_candidates(fits, config, warning)
    advance(Stage.MODEL_EVALUATED)

    # 规则检查保留原始问题。IQR 和关系检查仅针对参与本次计算的行。
    base = validation.issues + iqr_records(bundle, (x, y), mask, config)
    diagnostic = selection.best if selection.status == "OK" else None
    reviews, flags = [], []

    def check(fit, threshold):
        found, note = residual_records(fit, threshold, config, y)
        ids = tuple(r.row_id for r in found)
        reviews.append(Review(fit.method, fit.model_id, threshold, ids, fit.rmse, note))
        return found

    if diagnostic is not None:
        flags = check(diagnostic, config.mad_z)

    # BIC 始终保留普通拟合排名。稳健拟合仅检查首选模型对污染的敏感性，不重排。
    # 质量不足也可尝试稳健求解，但不把被拒绝的关系当作可信异常依据。
    if selection.best and config.max_reviews > 0:
        spec = REGISTRY[selection.best.model_id]
        robust = fit_model(spec, xx, yy, bundle.row_ids[mask], "robust", config)
        if diagnostic and reliable(robust, config):
            diagnostic = robust
            flags = check(robust, config.mad_z)
            if reviews[0].rows != reviews[-1].rows:
                selection.notes.append("普通与稳健残差命中不同，详见复查记录。")
            # 用户质疑时第二轮降低阈值，若没有新增点，至此停止，不继续降低。
            if requested and config.max_reviews >= 2:
                flags = check(robust, config.mad_z * 0.9)
                if reviews[-2].rows == reviews[-1].rows:
                    reviews[-1].note += "，未新增可疑点，停止复查"
        else:
            reason = robust.warning or "质量门限未通过，未采用稳健残差"
            reviews.append(Review("robust", spec.model_id, config.mad_z, (), robust.rmse, reason))
    advance(Stage.ANOMALY_DETECTED)
    return AnalysisResult(validation, mask, fits, selection, diagnostic, base + flags, reviews)
