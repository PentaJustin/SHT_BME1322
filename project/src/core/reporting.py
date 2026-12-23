"""功能：生成界面和下载共用的行表。实现：从会话快照提取排名、依据及各版本差异。
用法：build_report(session)。输出：Markdown 文本和带 UTF-8 签名的 CSV 字节。
依赖：标准库、pandas、function_registry、controller 的会话接口。
"""

from dataclasses import asdict
from html import escape

import pandas as pd

from .function_registry import REGISTRY

# 中英文映射只影响展示，评测与核心仍使用稳定的标识符。
KINDS = {
    "missing": "缺失",
    "text": "非数值",
    "nonfinite": "非有限",
    "duplicate": "重复",
    "iqr": "单列离群",
    "residual": "关系偏差",
}
ACTIONS = {
    "change_variables": "初次分析",
    "accept": "接受",
    "recheck": "复查",
    "flag": "标记",
    "unflag": "取消标记",
    "exclude": "排除",
    "restore": "恢复",
}
FIELDS = [
    "输出",
    "原始行",
    "变量",
    "类别",
    "原值",
    "依据",
    "预测",
    "残差",
    "Z",
    "阈值",
    "模型",
    "已标记",
    "已排除",
]


def numbers(ids):
    return "、".join(map(str, sorted(ids))) or "—"


def leaderboard(result, k=3):
    # 在所有合法候选归一化后再截取前三。保留原始单位的科学计数格式以免小系数显示为零。
    table = []
    for r in result.selection.ranking[:k]:
        f = r.fit
        spec = REGISTRY[f.model_id]
        params = "，".join(f"{key}={val:.6g}" for key, val in zip(spec.names, f.params))
        table.append(
            {
                "关系": spec.name,
                "表达式": spec.expression,
                "参数": params,
                "支持度": f"{100 * r.weight:.2f}%",
                "BIC": f"{r.bic:.3f}",
                "RMSE": f"{f.rmse:.5g}",
                "R²": f"{f.r2:.7g}",
                "NRMSE": f"{f.nrmse:.4g}",
            }
        )
    return table


def details(session, col):
    # 从原始单元格取值，防止预测加残差恢复时出现舍入误差或丢失原始精度格式。
    version = session.outputs[col].current
    index = {int(r): i for i, r in enumerate(session.bundle.row_ids)}
    rows = []
    for a in version.result.anomalies:
        raw = session.bundle.raw_data[a.column].iat[index[a.row_id]]
        rows.append(
            [
                col,
                a.row_id,
                a.column,
                KINDS[a.kind],
                str(raw),
                a.reason,
                a.prediction,
                a.residual,
                a.score,
                a.threshold,
                a.model,
                a.row_id in version.flags,
                a.row_id in version.excluded,
            ]
        )
    return pd.DataFrame(rows, columns=FIELDS)


def history(state):
    # 以原始行号差集表示新增与撤销，另列本次操作与全部排除，便于核对不同掩码。
    rows, previous = [], set()
    for i, version in enumerate(state.history, 1):
        result = version.result
        best = result.selection.best
        hits = {a.row_id for a in result.anomalies}
        rows.append(
            {
                "版本": i,
                "操作": ACTIONS[version.trigger.event.value],
                "操作行": numbers(version.trigger.rows),
                "样本": int(result.mask.sum()),
                "首选候选": REGISTRY[best.model_id].name if best else "—",
                "判断": result.selection.status,
                "RMSE": f"{best.rmse:.6g}" if best else "—",
                "标记": numbers(version.flags),
                "排除": numbers(version.excluded),
                "新增提示": numbers(hits - previous),
                "不再提示": numbers(previous - hits),
            }
        )
        previous = hits
    return rows


def review_table(result):
    # 即使稳健拟合失败，也保留失败原因及实际使用的阈值。
    return [
        {
            "方法": r.method,
            "模型": REGISTRY[r.model].name,
            "阈值": f"{r.threshold:g}",
            "残差提示行": numbers(r.rows),
            "RMSE": f"{r.rmse:.6g}",
            "说明": r.note,
        }
        for r in result.reviews
    ]


def safe(value):
    # 将外部表格中的 HTML 和 Markdown 控制字符转义，保持导出表格结构。
    if pd.isna(value):
        return "—"
    if isinstance(value, float):
        return f"{value:.7g}"
    if isinstance(value, bool):
        return "是" if value else "否"
    text = escape(str(value)).replace("\n", " ").replace("\r", " ")
    for ch in ("\\", "|", "[", "]", "*", "_", "`"):
        text = text.replace(ch, "\\" + ch)
    return text


def markdown(rows):
    if not rows:
        return "无记录"

    def line(items):
        return "| " + " | ".join(map(safe, items)) + " |"

    return "\n".join(
        [line(rows[0]), line(["---"] * len(rows[0])), *[line(r.values()) for r in rows]]
    )


def csv_cell(value):
    # 不让电子表格执行上传文本中的公式。负数等合法数值保留原样。
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        try:
            float(value)
        except ValueError:
            return "'" + value
    return value


def build_report(session):
    # 汇总所有输出，而非仅导出界面当前选中的一列。空结果仍输出带表头的 CSV。
    b = session.bundle
    sections = [
        "# 实验关系复查报告",
        (
            f"来源 {safe(b.source)} · 工作表 {safe(b.sheet or '—')} · "
            f"输入 {safe(session.x)} · 原始记录 {len(b.row_ids)} 行"
        ),
        "## 分析设置",
        markdown([asdict(session.config)]),
    ]
    tables = []
    for col, state in session.outputs.items():
        v = state.current
        a = v.result
        table = details(session, col)
        tables.append(table)
        sections.extend(
            [
                f"## 输出 {safe(col)}",
                (
                    f"参与拟合 {a.mask.sum()} 行 · {a.selection.status} · "
                    f"{'已接受' if v.accepted else '待确认'}"
                ),
                " ".join(map(safe, a.selection.notes)),
                "### 普通最小二乘候选",
                markdown(leaderboard(a, session.config.top_k)),
                "### 拟合限制",
                "、".join(safe(f"{f.model_id}（{f.warning}）") for f in a.fits if f.status != "ok")
                or ("所有候选均可拟合" if a.fits else "未进行候选拟合"),
                "### 残差检查",
                markdown(review_table(a)),
                "### 当前复核依据",
                markdown(table.to_dict("records")),
                "### 操作历史",
                markdown(history(state)),
            ]
        )
    sections.append(
        "支持度在全部可用候选上归一化，不能解释为物理规律的概率。不同掩码的误差不能直接比较。"
        "稳健复查不改变 BIC 排名。异常提示需核对原始实验，拒绝时仅供诊断。"
    )
    combined = pd.concat(tables, ignore_index=True)
    return "\n\n".join(sections), combined.map(csv_cell).to_csv(index=False).encode("utf-8-sig")
