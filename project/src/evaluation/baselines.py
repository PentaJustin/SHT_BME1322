"""功能：在同一批观测上比较五种策略与模拟反馈。实现：共享普通拟合，仅替换排名或检测层。
用法：evaluate_case(case, config)。输出：各方法逐案例记录与注入真值。依赖：core、synthetic、metrics。
"""

from dataclasses import replace

from ..core.analysis import analyze_pair
from ..core.model_selection import reliable
from .metrics import score_rows
from .synthetic import generate


def evaluate_case(case, config):
    # 普通组和稳健组使用相同规则、掩码及候选。模拟复查只依据系统结果，不访问故障标签。
    bundle, labels = generate(case)
    ordinary = analyze_pair(bundle, "x", "y", replace(config, max_reviews=0))
    auto = analyze_pair(bundle, "x", "y", config)
    recheck = analyze_pair(bundle, "x", "y", config, requested=True)
    fits = [r.fit for r in ordinary.selection.ranking]
    linear = [f for f in fits if f.model_id == "linear"]
    base = [r for r in ordinary.anomalies if r.kind != "residual"]
    methods = [
        ("Baseline", linear, base),
        ("RSS", sorted(fits, key=lambda f: f.rss), base),
        ("M1", fits, base),
        ("M2", fits, ordinary.anomalies),
        ("M3", fits, auto.anomalies),
        ("Recheck", fits, recheck.anomalies),
    ]

    # 拒绝仍记录诊断排名，但命中分数固定为零。识别和误差均指普通拟合首选模型。
    records = []
    for method, ranked, anomalies in methods:
        best = ranked[0] if ranked else None
        accepted = reliable(best, config)
        top = [f.model_id for f in ranked[: config.top_k]]
        hits = sorted({r.row_id for r in anomalies})
        records.append(
            dict(
                seed=case.seed,
                family=case.family,
                group=case.group,
                n=case.n,
                noise=case.noise,
                fraction=case.fraction,
                method=method,
                prediction=top[0] if accepted else "reject",
                ranking=" ".join(top),
                top1=int(accepted and case.family == top[0]),
                top3=int(accepted and case.family in top),
                rejected=int(not accepted),
                rmse=best.rmse if best else None,
                r2=best.r2 if best else None,
                flagged=" ".join(map(str, hits)),
                excluded=0,
                **score_rows(labels, hits, case.n),
            )
        )
    return records, labels
