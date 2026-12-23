"""功能：统计行级分类与曲线级识别。实现：先按行去重再合并混淆计数，分开计算两类 F1。
用法：score_rows(真值, 预测, 行数)，summarize(逐例表)。输出：指标字典。依赖：pandas、synthetic。
"""

import pandas as pd

from .synthetic import ERRORS


def score_rows(labels, hits, n):
    # 多个检测器可以命中同一行，计分时一行只能贡献一次。未检出的错误仍计入分母。
    truth, hits = set(labels), set(hits)
    counts = {
        "tp": len(truth & hits),
        "fp": len(hits - truth),
        "fn": len(truth - hits),
        "tn": n - len(truth | hits),
    }
    for kind in ERRORS:
        ids = {i for i, label in labels.items() if label == kind}
        counts[kind + "_n"] = len(ids)
        counts[kind + "_hit"] = len(ids & hits)
    return counts


def ratio(a, b):
    return float(a / b) if b else 0.0


def summarize(frame):
    # 识别只考核预先约定的常规曲线。拒绝已记为零分，压力组的拒绝率单列。
    main = frame[frame.group == "standard"]
    out = {
        "cases": len(main),
        "top1": main.top1.mean(),
        "top3": main.top3.mean(),
        "reject": main.rejected.mean(),
        "rmse": main.rmse.mean(),
        "r2": main.r2.mean(),
    }
    for group in ("narrow", "outside"):
        sub = frame[frame.group == group]
        if len(sub):
            out[group + "_reject"] = sub.rejected.mean()
    counts = main[["tp", "fp", "fn", "tn"]].sum().to_dict()
    out.update(counts)

    # 负类也轮流作为目标类。宏平均给两类相同权重，故同时列出故障正类结果。
    for name, good, extra, missed in [("error", "tp", "fp", "fn"), ("normal", "tn", "fn", "fp")]:
        a, b, c = counts[good], counts[extra], counts[missed]
        out[name + "_precision"] = ratio(a, a + b)
        out[name + "_recall"] = ratio(a, a + c)
        out[name + "_f1"] = ratio(2 * a, 2 * a + b + c)
    out["macro_f1"] = (out["error_f1"] + out["normal_f1"]) / 2
    for kind in ERRORS:
        out[kind + "_recall"] = ratio(main[kind + "_hit"].sum(), main[kind + "_n"].sum())
    return out


def group_metrics(frame, keys):
    # 每次按所需维度重新汇总计数，禁止把样本量不同的批次 F1 直接平均。
    return pd.DataFrame(
        [
            {**dict(zip(keys, group)), **summarize(part)}
            for group, part in frame.groupby(keys, sort=False)
        ]
    )
