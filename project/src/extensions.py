"""功能：独立尝试定指数物理关系和双输入标定，默认分析界面不导入本模块。
实现：扩充两种基函数，双输入用主效应与交互项做嵌套回归，以 BIC 比较。
用法：python -m src.extensions，或增加文件名、--x 输入列和 --y 输出列。
输出：默认写入 results/extensions 的对照表和诊断图，传入文件时仅在终端报告。
依赖：标准库、NumPy、pandas、Matplotlib、core 的读取、拟合、排序及结果类型。
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .core.data_loader import load_data
from .core.fitting import fit_candidates, fit_model
from .core.function_registry import Model, positive
from .core.model_selection import rank_candidates
from .core.schemas import DEFAULT_CONFIG, FitResult

# 两个定指数模型都是幂函数的特例，减少一个可调参数，需有相应的实验背景。
EXTRA = (
    Model("pendulum", "小角度单摆", "a√x", "a", lambda x: np.sqrt(x)[:, None], positive),
    Model("light", "平方反比", "a/x²", "a", lambda x: (1 / x**2)[:, None], positive),
)


def expanded(x, y, ids):
    # 不改写全局注册表，对同一份普通拟合分别计算七类与九类排名。
    basic = fit_candidates(x, y, ids)
    additional = [fit_model(m, x, y, ids) for m in EXTRA]
    return rank_candidates(basic), rank_candidates(basic + additional)


def joint(x1, x2, y, ids):
    # 输入必须来自同一有效行集，两个自变量若线性相关就无法分别辨识其系数。
    u, v, y, ids = map(np.asarray, (x1, x2, y, ids))
    if not (u.shape == v.shape == y.shape == ids.shape and y.ndim == 1):
        raise ValueError("两个输入、响应和行号必须为等长向量。")
    if len(y) < DEFAULT_CONFIG.min_n or not np.isfinite([u, v, y]).all() or not np.ptp(y):
        raise ValueError("联合拟合需要至少六条有效记录，且响应不能恒定。")
    fits = []
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for name, features in [("additive", [u, v]), ("interaction", [u, v, u * v])]:
            # 列缩放只用于改善条件数，系数在返回前换回原单位。拒绝对病态矩阵求逆。
            matrix = np.column_stack([np.ones(len(y)), *features])
            scale = np.max(np.abs(matrix), axis=0)
            if (scale == 0).any() or np.linalg.cond(matrix / scale) > 1e8:
                if name == "additive":
                    raise ValueError("两个输入恒定或近共线，请独立改变输入后重新采样。")
                fits.append(FitResult(name, "ols", ids, "failed", "交互项不可辨识"))
                continue
            beta = np.linalg.lstsq(matrix / scale, y, rcond=None)[0] / scale
            prediction = matrix @ beta
            residual = y - prediction
            rss = float(residual @ residual)
            rmse = np.sqrt(rss / len(y))
            fits.append(
                FitResult(
                    name,
                    "ols",
                    ids,
                    "ok",
                    params=tuple(map(float, beta)),
                    predicted=prediction,
                    residuals=residual,
                    rss=rss,
                    rmse=rmse,
                    r2=1 - rss / np.sum((y - y.mean()) ** 2),
                    nrmse=rmse / np.ptp(y),
                )
            )
    return rank_candidates(fits)


def benchmark():
    # 新实验独立于 Basic。对新物理关系与常规直线各重复十次，检查扩充对原排名的影响。
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(__file__).resolve().parents[1] / "results" / "extensions"
    out.mkdir(exist_ok=True, parents=True)
    x = np.linspace(0.5, 4.0, 72)
    ids = np.arange(2, len(x) + 2)
    rows = []
    for seed in range(86001, 86011):
        rng = np.random.default_rng(seed)
        for truth, curve in [
            ("pendulum", 2 * np.pi * np.sqrt(x / 9.81)),
            ("light", 2 / x**2),
            ("linear", 3 * x + 2),
        ]:
            y = curve + rng.normal(0, 0.005 * np.ptp(curve), len(x))
            old, new = expanded(x, y, ids)
            rows.append(
                {
                    "seed": seed,
                    "truth": truth,
                    "seven": old.best.model_id,
                    "nine": new.best.model_id,
                    "status": new.status,
                    "rmse": new.best.rmse,
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(out / "physics.csv", index=False)
    print(table.groupby(["truth", "seven", "nine"]).size())

    # 两个独立旋钮模拟传感器交叉灵敏度。首列是截距，末列为交互系数。
    rng = np.random.default_rng(87001)
    u, v = rng.uniform(-2, 2, (2, len(x)))
    y = 1 + 2 * u - 3 * v + 0.7 * u * v + rng.normal(0, 0.04, len(x))
    result = joint(u, v, y, ids)
    stats = [
        {
            "model": r.fit.model_id,
            "params": r.fit.params,
            "rmse": r.fit.rmse,
            "r2": r.fit.r2,
            "bic": r.bic,
            "status": result.status,
        }
        for r in result.ranking
    ]
    pd.DataFrame(stats).to_csv(out / "joint.csv", index=False)
    print(stats)

    # 用真实响应与预测的对照图检查拟合，在第二幅图检查残差是否仍随交互项变化。
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    axes[0].plot([y.min(), y.max()], [y.min(), y.max()], "--", color="#869399")
    axes[0].scatter(y, result.best.predicted, color="#08786f", s=18)
    axes[0].set(xlabel="Observed", ylabel="Fitted", title="Two-input calibration")
    for r in result.ranking:
        axes[1].scatter(u * v, r.fit.residuals, label=r.fit.model_id, s=14)
    axes[1].set(xlabel="Input product", ylabel="Residual", title="Interaction diagnostic")
    axes[1].legend(frameon=False)
    fig.savefig(out / "joint.png", dpi=150)
    plt.close(fig)


def main():
    # 可显式指定本地 CSV 或 XLSX 和工作表，统一剔除所选三列中的非有限值。
    parser = argparse.ArgumentParser()
    parser.add_argument("file", nargs="?")
    parser.add_argument("--sheet")
    parser.add_argument("--x", nargs="+")
    parser.add_argument("--y")
    args = parser.parse_args()
    if not args.file:
        benchmark()
        return
    if not args.x or len(args.x) not in (1, 2) or not args.y:
        parser.error("请给出一个或两个输入列 --x 和单个输出列 --y。")
    try:
        b = load_data(args.file, args.sheet)
        columns = [*args.x, args.y]
        if len(columns) != len(set(columns)) or not set(columns).issubset(b.numeric_data):
            raise ValueError("所选列不得重复且必须存在。")
        values = b.numeric_data[columns].to_numpy()
        mask = np.isfinite(values).all(axis=1)
        inputs = values[mask].T
        print(f"共同有效行 {mask.sum()}/{len(mask)}")
        result = (
            expanded(*inputs, b.row_ids[mask])[1]
            if len(args.x) == 1
            else joint(*inputs, b.row_ids[mask])
        )
        print(result.status, *result.notes)
        for r in result.ranking:
            print(r.fit.model_id, r.fit.params, f"BIC={r.bic:.5g} RMSE={r.fit.rmse:.5g}")
    except (ValueError, OSError, FloatingPointError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
