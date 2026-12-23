"""功能：联动展示测量、候选曲线与残差。实现：共享横轴，按原始行号关联悬停信息。
用法：measurement_plot(session)。输出：Plotly Figure。依赖：NumPy、Plotly、core 的会话及注册表。
"""

from collections import defaultdict
from html import escape

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..core.function_registry import REGISTRY


def measurement_plot(session):
    # 上图显示原始有效值，下图只画实际用于关系诊断的残差。拒绝时不给出可信残差图。
    v, col, b = session.current, session.active, session.bundle
    a = v.result
    x, y = (b.numeric_data[c].to_numpy() for c in (session.x, col))
    diag = a.diagnostic
    fig = make_subplots(
        rows=2 if diag else 1,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.72, 0.28] if diag else [1],
        vertical_spacing=0.09,
    )
    reasons = defaultdict(list)
    for item in a.anomalies:
        reasons[item.row_id].append(item.reason)

    # 在观测区间内加密采样。反比的两支独立绘制，不让直线跨过零点。
    for j, rank in enumerate(a.selection.ranking[: session.config.top_k]):
        spec = REGISTRY[rank.fit.model_id]
        obs = x[a.mask]
        parts = [obs[obs < 0], obs[obs > 0]] if spec.model_id == "inverse" else [obs]
        shown = False
        for part in parts:
            if not len(part):
                continue
            grid = np.linspace(part.min(), part.max(), 280)
            with np.errstate(all="ignore"):
                curve = spec.predict(grid, rank.fit.params)
            fig.add_trace(
                go.Scatter(
                    x=grid,
                    y=curve,
                    mode="lines",
                    name=spec.name,
                    legendgroup=spec.model_id,
                    showlegend=not shown,
                    hoverinfo="skip",
                    line={
                        "color": ["#08786f", "#6375ad", "#b87c43"][j],
                        "width": 2.8 if j == 0 else 1.7,
                        "dash": ["solid", "dash", "dot"][j],
                    },
                ),
                1,
                1,
            )
            shown = True

    # 行状态有明确优先级。保留用户排除点用于对照，但不为它计算新的残差。
    predictions = dict(zip(diag.row_ids, diag.predicted)) if diag else {}
    styles = [
        ("观测", "#354c60", "circle"),
        ("需复核", "#cb512e", "diamond"),
        ("已标记", "#924aa5", "star"),
        ("已排除", "#8e9da8", "x"),
    ]
    groups = defaultdict(list)
    for i in np.flatnonzero(a.validation.valid_mask):
        r = b.row_ids[i]
        group = 3 if r in v.excluded else 2 if r in v.flags else int(r in reasons)
        groups[group].append(i)
    for group, indices in groups.items():
        label, color, symbol = styles[group]
        texts = []
        for i in indices:
            r = b.row_ids[i]
            pred = f"{predictions[r]:.6g}" if r in predictions else "—"
            texts.append(
                f"原始行 {r} · {label}<br>实测 {y[i]:.6g} · 诊断预测 {pred}<br>"
                + "<br>".join(reasons[r])
            )
        options = {
            "mode": "markers",
            "marker": {
                "size": 7 if not group else 10,
                "color": color,
                "symbol": symbol,
                "line": {"color": "white", "width": 0.7},
            },
            "name": label,
            "legendgroup": label,
            "text": texts,
            "hovertemplate": "x = %{x:.5g}<br>%{text}<extra></extra>",
        }
        fig.add_trace(go.Scatter(x=x[indices], y=y[indices], **options), 1, 1)
        if diag and group != 3:
            residuals = [y[i] - predictions[b.row_ids[i]] for i in indices]
            fig.add_trace(go.Scatter(x=x[indices], y=residuals, showlegend=False, **options), 2, 1)

    # 显式标明响应单位和诊断方法，避免将稳健残差误读为首条普通曲线的误差。
    if diag:
        fig.add_hline(y=0, line_color="#879aa2", line_dash="dot", row=2, col=1)
        fig.update_yaxes(
            title_text="稳健残差" if diag.method == "robust" else "普通残差", row=2, col=1
        )
    fig.update_yaxes(title_text=escape(col), row=1, col=1)
    fig.update_xaxes(title_text=escape(session.x), row=2 if diag else 1, col=1)
    fig.update_layout(
        height=475 if diag else 355,
        margin={"l": 78, "r": 28, "t": 56, "b": 56},
        legend={"orientation": "h", "y": 1.12, "x": 0},
        plot_bgcolor="#fafcfc",
        paper_bgcolor="white",
        font={"color": "#294056", "size": 13},
    )
    fig.update_xaxes(gridcolor="#e7edf0", zeroline=False)
    fig.update_yaxes(gridcolor="#e7edf0", zeroline=False)
    return fig
