"""功能：提供本地交互式实验复查工作台。实现：Streamlit 管理文件与控件，核心会话处理事件。
用法：在项目目录执行 python -m streamlit run src/app.py。输出：浏览器页面、Markdown 和 CSV 下载。
依赖：Streamlit、core 各工具、ui.plots、examples 中的演示文件。无需外部服务。
"""

from hashlib import sha256
from pathlib import Path

import streamlit as st

from src.core.controller import Session
from src.core.data_loader import default_outputs, load_data, sheet_names
from src.core.reporting import build_report, details, history, leaderboard, review_table
from src.core.schemas import Event, Feedback
from src.evaluation.examples import main as generate_examples
from src.ui.plots import measurement_plot

ROOT = Path(__file__).resolve().parents[1]
st.set_page_config(page_title="实验关系复查", page_icon="📈", layout="wide")


def inputs():
    # 以文件内容、名称和工作表构建身份。更换文件或工作表后不复用任何反馈状态。
    st.subheader("实验数据")
    mode = st.radio("数据来源", ["示例 CSV", "示例 XLSX", "上传文件"], horizontal=True)
    if mode == "上传文件":
        file = st.file_uploader("选择 CSV 或 XLSX", type=["csv", "xlsx"])
        if file is None:
            st.session_state.pop("analysis", None)
            st.session_state.pop("bundle", None)
            return None
        data = file.getvalue()
    else:
        file = (
            ROOT / "examples" / ("calibration.xlsx" if mode.endswith("XLSX") else "calibration.csv")
        )
        if not file.exists():
            generate_examples()
        data = file.read_bytes()
    identity = sha256(data).hexdigest() + mode + file.name
    sheet = None
    if file.name.lower().endswith(".xlsx"):
        sheet = st.selectbox("工作表", sheet_names(data), key="sheet" + identity)
    identity += str(sheet)
    if st.session_state.get("identity") != identity or "bundle" not in st.session_state:
        st.session_state.pop("analysis", None)
        st.session_state.bundle = load_data(file, sheet)
        st.session_state.identity = identity
    bundle = st.session_state.bundle
    st.caption(f"{len(bundle.row_ids)} 行 · {len(bundle.raw_data.columns)} 列 · 原表只读")

    # 调整列时暂停展示旧结果。点击重新分析才重建版本，避免普通页面刷新清空历史。
    columns = list(bundle.raw_data.columns)
    x = st.selectbox("输入变量 x", columns, key="x" + identity)
    outputs = st.multiselect(
        "输出变量 y",
        [c for c in columns if c != x],
        default_outputs(bundle, x),
        key="y" + identity + x,
    )
    signature = (identity, x, tuple(outputs))
    ready = "analysis" in st.session_state and st.session_state.get("signature") == signature
    if st.button(
        "重新分析" if ready else "开始分析",
        type="primary",
        width="stretch",
        disabled=not outputs,
        help="重新开始会清空当前标记及历史。",
    ):
        st.session_state.analysis = Session().load(bundle).select(x, outputs)
        st.session_state.signature = signature
        st.session_state.generation = st.session_state.get("generation", 0) + 1
        st.rerun()
    if not outputs:
        st.warning("请至少选择一个输出。")
    st.caption("每个输出独立拟合。重新分析将重置当前记录。")
    return st.session_state.analysis if ready else None


def controls(session, key):
    # 使用物理行号做操作主键。所有行均可手动标记，排除不会删除原始观测。
    v = session.current
    table = details(session, session.active)
    st.subheader("逐行复核")
    if table.empty:
        st.caption("当前没有自动提示，仍可按行号手动复核。")
    else:
        st.dataframe(table.drop(columns=["输出"]), hide_index=True, width="stretch")
    ids = list(map(int, session.bundle.row_ids))
    hits = set(table["原始行"])
    options = sorted(ids, key=lambda i: (i not in v.excluded, i not in hits, i))
    chosen = st.multiselect(
        "原始行号 · 表头为第 1 行",
        options,
        key="rows" + key,
        placeholder="先选行号，再标记、排除或恢复",
    )
    actions = [
        ("标记", Event.FLAG),
        ("取消标记", Event.UNFLAG),
        ("排除", Event.EXCLUDE),
        ("恢复", Event.RESTORE),
        ("复查", Event.RECHECK),
        ("接受结果", Event.ACCEPT),
    ]
    for cell, (label, event) in zip(st.columns(len(actions)), actions):
        uses_rows = event not in {Event.ACCEPT, Event.RECHECK}
        disabled = uses_rows and not chosen
        if event == Event.RESTORE:
            disabled = not v.excluded.intersection(chosen)
        if event == Event.UNFLAG:
            disabled = not v.flags.intersection(chosen)
        if cell.button(
            label,
            width="stretch",
            disabled=disabled,
            type="primary" if event == Event.RECHECK else "secondary",
        ):
            session.handle(Feedback(event, tuple(chosen) if uses_rows else ()))
            st.rerun()
    st.caption("标记不会改变拟合。排除和恢复只影响当前输出。复查会尝试更灵敏的残差阈值。")
    with st.expander(
        "复查依据与版本历史", expanded=len(session.outputs[session.active].history) > 1
    ):
        if v.result.reviews:
            st.dataframe(review_table(v.result), hide_index=True)
        st.dataframe(history(session.outputs[session.active]), hide_index=True)
        st.caption("样本集合改变后，误差变化不能直接说明泛化能力变化。")


def display(session):
    # 切换输出只读取对应快照。首选即使被拒绝也保留相对排名，但明确给出诊断限制。
    generation = str(st.session_state.generation)
    output = st.radio("查看输出", list(session.outputs), horizontal=True, key="output" + generation)
    if session.active != output:
        session.handle(Feedback(Event.SELECT_OUTPUT, output=output))
    v, state = session.current, session.outputs[output]
    a = v.result
    ranking = leaderboard(a, session.config.top_k)
    accepted = a.selection.status == "OK"
    stats = st.columns(4)
    stats[0].metric("参与拟合 / 总行数", f"{a.mask.sum()} / {len(a.mask)}")
    stats[1].metric("首选关系", ranking[0]["关系"] if accepted else "未识别")
    stats[2].metric("提示行数", len({r.row_id for r in a.anomalies}))
    stats[3].metric(
        "当前版本", f"V{len(state.history)} · " + ("已确认" if v.accepted else "待复核")
    )
    if not accepted:
        st.warning("未发现可靠关系。下方候选仅供诊断，暂停残差异常判断。")
    for note in a.selection.notes:
        st.caption(note)

    # 曲线与表格取自同一版本，失败候选及原始记录放在可展开区域，便于现场核查。
    if a.validation.valid_mask.any():
        st.plotly_chart(
            measurement_plot(session),
            theme=None,
            width="stretch",
            config={"displaylogo": False, "scrollZoom": False},
        )
    if ranking:
        st.subheader("候选关系")
        st.dataframe(ranking, hide_index=True)
        st.caption(
            "按普通最小二乘 BIC 从小到大排列。支持度在全部可用候选上归一化，不代表物理规律成立的概率。"
        )
    with st.expander("基础质量与拟合限制"):
        st.write(
            f"原始有效 {a.validation.valid_mask.sum()} 行，规则提示 {len(a.validation.issues)} 条，"
            f"人工排除 {len(v.excluded)} 行，标记 {len(v.flags)} 行。"
        )
        st.write(f"质量门限为 R² ≥ {session.config.min_r2} 且 NRMSE ≤ {session.config.max_nrmse}。")
        for f in a.fits:
            if f.status != "ok":
                st.text(f"{f.model_id} · {f.warning}")
    controls(session, generation + output)
    report, csv = build_report(session)
    with st.sidebar:
        st.divider()
        st.markdown("**导出全部输出**")
        st.download_button("下载分析报告", report, "analysis.md", "text/markdown", width="stretch")
        st.download_button("下载复核明细", csv, "review.csv", "text/csv", width="stretch")


def main():
    # 示例初次进入展示原始表及观察目标。上传错误在当前页修复，不暴露内部异常堆栈。
    st.title("实验数据关系识别与复查")
    try:
        with st.sidebar:
            session = inputs()
    except (ValueError, OSError) as exc:
        st.error(str(exc))
        return
    if session:
        display(session)
    elif "bundle" in st.session_state and "上传文件" not in st.session_state.identity:
        st.info(
            "点击左侧「开始分析」，比较七种函数并定位可疑读数。试着切换两路输出，观察各自的有效行。"
        )
    else:
        st.info("上传文件并选择输入和输出，点击「开始分析」。首行应为不重复的变量名。")
    if "bundle" in st.session_state:
        b = st.session_state.bundle
        with st.expander("原始数据预览 · " + b.source, expanded=session is None):
            preview = b.raw_data.astype(str).copy()
            preview.index = b.row_ids
            preview.index.name = "原始行"
            st.dataframe(preview, width="stretch")


if __name__ == "__main__":
    main()
