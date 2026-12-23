"""功能：估计候选参数并计算原尺度误差。实现：线性最小二乘或有界非线性优化，支持软 L1。
用法：fit_candidates(x, y, 行号) 或 fit_model(模型, x, y, 行号, method='robust')。
输出：带状态的 FitResult 列表或单个结果。依赖：NumPy、SciPy、function_registry、schemas。
"""

import numpy as np
from scipy.optimize import least_squares

from .function_registry import REGISTRY
from .schemas import DEFAULT_CONFIG, FitResult


def _solve(spec, x, y, config, robust):
    # 将响应统一缩放，最小二乘的最优值不受单位换算影响，稳健尺度也在相同单位估算。
    amplitude = max(float(np.max(np.abs(y))), np.finfo(float).tiny)
    target = y / amplitude
    guess = spec.initial_guess(x, target)
    if spec.basis is not None:
        if not robust:
            return guess * amplitude
        design = spec.basis(x)
        scale = np.max(np.abs(design), axis=0)
        matrix = design / scale
        starts = [guess * scale]
        bounds = (-np.inf, np.inf)

        def predict(p):
            return matrix @ p

        def decode(p):
            return p / scale * amplitude
    else:
        # 把非线性坐标中心化到约 [-0.5,0.5]，将指数跨度限制为 80。
        # 起点振幅在各斜率下解析求出。解码时消去坐标平移，不改变模型定义。
        t = spec.coordinate(x)
        width = np.ptp(t)
        if width <= 0:
            raise ValueError("非线性坐标无法区分")
        center = t.min() + width / 2
        u = (t - center) / width
        bounds = ([-np.inf, -80.0], [np.inf, 80.0])
        starts = []
        for slope in (np.clip(guess[1] * width, -79.0, 79.0), 0.0, -2.0, 2.0):
            v = np.exp(slope * u)
            starts.append(np.array([v @ target / (v @ v), slope]))

        def predict(p):
            return p[0] * np.exp(p[1] * u)

        def decode(p):
            b = p[1] / width
            return np.array([amplitude * p[0] * np.exp(-b * center), b])

    # 稳健尺度取普通拟合残差的 MAD，精确曲线也保留与数据尺度相称的正下限。
    if robust:
        ordinary = _solve(spec, x, y, config, False)
        residual = target - spec.predict(x, ordinary) / amplitude
        mad = np.median(np.abs(residual - np.median(residual)))
        f_scale = max(config.epsilon, 1.4826 * mad * config.robust_scale)
        if spec.basis is None:
            starts.insert(
                0, [ordinary[0] / amplitude * np.exp(ordinary[1] * center), ordinary[1] * width]
            )
    else:
        f_scale = 1.0

    # 回退初值仅在求解器未收敛时尝试，避免在每一次批量实验中无界重试。
    for start in starts:
        result = least_squares(
            lambda p: predict(p) - target,
            start,
            bounds=bounds,
            loss="soft_l1" if robust else "linear",
            f_scale=f_scale,
            max_nfev=config.max_nfev,
        )
        if result.success and np.isfinite(result.x).all():
            return decode(result.x)
    raise ValueError("多次尝试后优化仍未收敛")


def fit_model(spec, x, y, row_ids, method="ols", config=DEFAULT_CONFIG):
    # 所有候选共享同一行集。定义域不满足时整个模型退出，不丢掉对它不利的观测。
    x, y, ids = np.asarray(x, float), np.asarray(y, float), np.asarray(row_ids)

    def fail(reason, status="failed"):
        return FitResult(spec.model_id, method, ids, status, reason)

    if method not in {"ols", "robust"} or x.ndim != 1 or x.shape != y.shape or x.shape != ids.shape:
        raise ValueError("拟合方法无效或输入、输出与行号未对齐。")
    if len(x) < max(config.min_n, len(spec.names) + 2) or len(np.unique(x)) < max(
        2, len(spec.names)
    ):
        return fail("样本或独立输入值不足")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        return fail("存在非有限数据")
    if not spec.domain_check(x):
        return fail("输入不满足定义域", "not_applicable")

    # 只隔离数学失败。参数、预测、残差和误差平方和均须有限，常量输出不定义 R²。
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            params = _solve(spec, x, y, config, method == "robust")
            prediction = spec.predict(x, params)
            residual = y - prediction
            rss = float(residual @ residual)
            total = float(np.sum((y - y.mean()) ** 2))
            if not (np.isfinite(params).all() and np.isfinite([rss, total]).all()):
                return fail("参数或误差非有限")
            rmse = np.sqrt(rss / len(y))
            return FitResult(
                spec.model_id,
                method,
                ids,
                "ok",
                params=tuple(map(float, params)),
                predicted=prediction,
                residuals=residual,
                rss=rss,
                rmse=rmse,
                r2=1 - rss / total if total else np.nan,
                nrmse=rmse / np.ptp(y) if np.ptp(y) else np.inf,
            )
    except (FloatingPointError, OverflowError, ValueError, np.linalg.LinAlgError) as exc:
        return fail(f"数值求解失败或超出范围（{exc}）")


def fit_candidates(x, y, row_ids, config=DEFAULT_CONFIG, method="ols"):
    # 保留失败对象供界面解释，排序模块只使用成功项。
    return [fit_model(spec, x, y, row_ids, method, config) for spec in REGISTRY.values()]
