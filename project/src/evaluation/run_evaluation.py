"""功能：批次评测、验证比较和冻结参数复现。实现：按清单生成数据，聚合指标并保存图表。
用法：python -m src.evaluation.run_evaluation dev 或 validation 或 test。
输出：results 下逐例预测、清单、汇总、混淆矩阵、失败和图。依赖：pandas、Matplotlib、评测模块、schemas。
"""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ..core.analysis import analyze_pair
from ..core.schemas import AnalysisConfig
from .baselines import evaluate_case
from .metrics import group_metrics
from .synthetic import generate, manifest

ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "src" / "frozen.json"


def run_batch(split, config):
    # 所有标签仅在评测模块中出现，分析器只接收普通的两列表格。
    rows, trace = [], []
    for case in manifest(split):
        records, labels = evaluate_case(case, config)
        rows.extend(records)
        trace.append({**asdict(case), "labels": labels})
    return pd.DataFrame(rows), trace


def plots(summary, sensitivity, target):
    # 左图只对比具有同一候选库的识别方案，右图对比逐层增加检测器的效果。
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    indexed = summary.set_index("method")
    colors = ["#146a73", "#dc8548"]
    for ax, methods, fields, title in [
        (axes[0], ["RSS", "M1"], ["top1", "top3"], "Function recognition"),
        (
            axes[1],
            ["Baseline", "M1", "M2", "M3", "Recheck"],
            ["macro_f1", "error_f1"],
            "Row detection",
        ),
    ]:
        indexed.loc[methods, fields].plot.bar(ax=ax, color=colors, rot=0, width=0.74)
        ax.set(xlabel="", title=title, ylim=(0, 1.18))
        ax.legend(
            ["Top-1", "Top-3"] if ax is axes[0] else ["Macro-F1", "Error F1"],
            loc="upper center",
            ncol=2,
            frameon=False,
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(target / "comparison.png", dpi=165)
    plt.close(fig)

    # 使用实际污染比例分组，噪声按无噪声量程归一化。无正例组只画误报率。
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for fraction, part in sensitivity.groupby("fraction"):
        label = f"{fraction:.0%} injected"
        if fraction:
            axes[0].plot(part.noise * 100, part.error_recall, "o-", label=label)
        axes[1].plot(part.noise * 100, part.fp / (part.fp + part.tn), "o-", label=label)
    for ax, title in zip(axes, ["Error recall", "False positive rate"]):
        ax.set(title=title, xlabel="Noise SD / signal range (%)", ylabel="Fraction")
        ax.set_xticks([0.5, 2.0, 6.0])
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(target / "sensitivity.png", dpi=165)
    plt.close(fig)


def failure_plot(config, target):
    # 复现报告中的两个已评测案例。真值仅用于标注图，绝不传入拟合或检测工具。
    cases = {c.seed: c for c in manifest("test")}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    for ax, seed in zip(axes, [73404, 73109]):
        bundle, truth = generate(cases[seed])
        result = analyze_pair(bundle, "x", "y", config)
        fit = result.diagnostic
        x = bundle.numeric_data.x.to_numpy()[result.mask]
        y = bundle.numeric_data.y.to_numpy()[result.mask]
        hits = {a.row_id for a in result.anomalies}
        wrong = sorted(hits - set(truth)) if not truth else sorted(set(truth) - hits)
        mask = [row in wrong for row in fit.row_ids]
        label = "False alarm" if not truth else "Missed error"
        ax.scatter(x, y, s=14, color="#537288", alpha=0.75, label="Observation")
        ax.scatter(
            x[mask], y[mask], s=70, edgecolors="#ce502a", facecolors="none", lw=1.8, label=label
        )
        curve = sorted(zip(x, fit.predicted))
        ax.plot(*zip(*curve), color="#08786f", lw=1.6, label="Robust fit")
        ax.set(
            title=f"{fit.model_id.capitalize()}  /  {seed}", xlabel="Input x", ylabel="Response y"
        )
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.18)
    fig.savefig(target / "failures.png", dpi=165)
    plt.close(fig)


def save_batch(frame, trace, config, target):
    # 清单保存参数和每个注入行。识别混淆矩阵保留拒绝列，避免漏计失败。
    (target / "figures").mkdir(parents=True, exist_ok=True)
    (target / "manifest.json").write_text(json.dumps(trace, indent=2), encoding="utf8")
    (target / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf8")
    main = frame[(frame.method == "M3") & (frame.group == "standard")]
    summary = group_metrics(frame, ["method"])
    sensitivity = group_metrics(main.sort_values("noise"), ["fraction", "noise"])
    tables = {
        "results": frame,
        "summary": summary,
        "sensitivity": sensitivity,
        "families": group_metrics(main, ["family"]),
        "failures": main[(main.top1 == 0) | (main.fn > 0) | (main.fp > 0)],
    }
    for name, table in tables.items():
        table.to_csv(target / f"{name}.csv", index=False)
    pd.crosstab(main.family, main.prediction).to_csv(target / "confusion.csv")
    plots(summary, sensitivity, target / "figures")
    # 报告使用课程要求的相对路径，独立测试重跑时同步更新两张正式图。
    if target == ROOT / "results":
        (ROOT / "figures").mkdir(exist_ok=True)
        failure_plot(config, target / "figures")
        for name in ("sensitivity.png", "comparison.png", "failures.png"):
            copyfile(target / "figures" / name, ROOT / "figures" / name)
    print(
        summary[["method", "top1", "top3", "reject", "macro_f1", "error_f1"]].to_string(index=False)
    )


def validation(target):
    # 单因素对照同时检验门限、稳健尺度、复查轮数和 Z 阈值。不得用测试分数选择参数。
    initial = AnalysisConfig()
    options = {
        "initial": initial,
        "strict": replace(initial, min_r2=0.85, max_nrmse=0.12),
        "sensitive": replace(initial, mad_z=3.0),
        "conservative": replace(initial, mad_z=4.0),
        "half_scale": replace(initial, robust_scale=0.5),
        "one_round": replace(initial, max_reviews=1),
    }
    comparisons = []
    for name, config in options.items():
        frame, trace = run_batch("validation", config)
        table = group_metrics(frame, ["method"])
        table["option"] = name
        comparisons.append(table.assign(**asdict(config)))
        print(
            name,
            table.loc[
                table.method.isin(["M3", "Recheck"]),
                ["top1", "top3", "macro_f1", "error_f1", "outside_reject"],
            ],
            flush=True,
        )
        if name == "initial":
            save_batch(frame, trace, config, target)
    pd.concat(comparisons).to_csv(target / "sweep.csv", index=False)


def main():
    # 测试只读取已冻结参数，避免开发参数悄悄覆盖最终评测。各批次的输出目录相互隔离。
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["dev", "validation", "test"])
    split = parser.parse_args().split
    start = perf_counter()
    target = ROOT / "results"
    if split != "test":
        target /= split
    if split == "validation":
        validation(target)
    else:
        config = (
            AnalysisConfig(**json.loads(FROZEN.read_text(encoding="utf8")))
            if split == "test"
            else AnalysisConfig()
        )
        save_batch(*run_batch(split, config), config, target)
    print(f"{split} {perf_counter() - start:.2f} s")


if __name__ == "__main__":
    main()
