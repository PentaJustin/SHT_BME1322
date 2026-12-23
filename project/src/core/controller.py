"""功能：调度一对多分析及可撤销反馈。实现：显式状态转换，每列保存独立版本快照。
用法：Session().load(bundle).select(x, outputs)，再调用 handle(Feedback(...))。
输出：带历史、事件轨迹、当前输出及分析结果的会话。依赖：标准库、NumPy、schemas、analysis。
"""

from dataclasses import dataclass, field

import numpy as np

from .analysis import analyze_pair
from .schemas import (
    DEFAULT_CONFIG,
    AnalysisConfig,
    AnalysisResult,
    DataBundle,
    Event,
    Feedback,
    Stage,
)


# 每次人工操作追加版本。标记和接受复用上次计算对象，重新拟合会生成新对象。
@dataclass(frozen=True)
class Version:
    trigger: Feedback
    flags: frozenset[int]
    excluded: frozenset[int]
    result: AnalysisResult
    accepted: bool = False


@dataclass
class AnalysisState:
    history: list[Version] = field(default_factory=list)

    @property
    def current(self):
        return self.history[-1]


# 普通分析和反馈重算使用同一条工具链。已确认的输出仍可主动修订，新版本恢复待确认。
S = Stage
ALLOWED = {
    S.EMPTY: {S.DATA_LOADED},
    S.DATA_LOADED: {S.VARIABLES_SELECTED},
    S.VARIABLES_SELECTED: {S.DATA_VALIDATED},
    S.DATA_VALIDATED: {S.MODEL_FITTED},
    S.MODEL_FITTED: {S.MODEL_EVALUATED},
    S.MODEL_EVALUATED: {S.ANOMALY_DETECTED},
    S.ANOMALY_DETECTED: {S.WAITING_FEEDBACK},
    S.WAITING_FEEDBACK: {S.VARIABLES_SELECTED, S.REANALYZING, S.COMPLETED, S.WAITING_FEEDBACK},
    S.REANALYZING: {S.DATA_VALIDATED},
    S.COMPLETED: {S.REANALYZING, S.WAITING_FEEDBACK, S.COMPLETED, S.VARIABLES_SELECTED},
    S.ERROR: {S.DATA_LOADED, S.VARIABLES_SELECTED, S.WAITING_FEEDBACK, S.COMPLETED},
}


@dataclass
class Session:
    config: AnalysisConfig = DEFAULT_CONFIG
    bundle: DataBundle | None = None
    x: str = ""
    active: str = ""
    outputs: dict[str, AnalysisState] = field(default_factory=dict)
    stage: Stage = S.EMPTY
    trace: list[Stage] = field(default_factory=list)

    def _advance(self, target):
        # 错误发生时由上层回到原稳定状态，半成品不会写入历史。
        if target != S.ERROR and target not in ALLOWED[self.stage]:
            raise ValueError(f"不能从 {self.stage} 转到 {target}。")
        self.stage = target
        self.trace.append(target)

    def load(self, bundle):
        # 新文件从空会话开始，即使文件名相同也不得复用旧掩码。
        self.bundle, self.x, self.active = bundle, "", ""
        self.outputs, self.trace, self.stage = {}, [], S.EMPTY
        self._advance(S.DATA_LOADED)
        return self

    def select(self, x, outputs):
        # 一次提交整个变量集。只有全部输出成功完成工具调用才替换当前任务。
        if self.bundle is None or not outputs or len(set(outputs)) != len(outputs):
            raise ValueError("请先加载表格并选择不重复的输出列。")
        original = self.stage
        new = {}
        try:
            for col in outputs:
                self._advance(S.VARIABLES_SELECTED)
                result = analyze_pair(self.bundle, x, col, self.config, advance=self._advance)
                trigger = Feedback(Event.CHANGE_VARIABLES, output=col)
                new[col] = AnalysisState([Version(trigger, frozenset(), frozenset(), result)])
                self._advance(S.WAITING_FEEDBACK)
        except Exception:
            self._advance(S.ERROR)
            self._advance(original)
            raise
        self.x, self.active, self.outputs = x, outputs[0], new
        return self

    @property
    def current(self):
        return self.outputs[self.active].current

    @property
    def user_excluded_mask(self):
        return np.isin(self.bundle.row_ids, list(self.current.excluded))

    def handle(self, feedback):
        # 切换只读已有版本。更改输入与输出集合由 select 统一完成，防止旧版本错配。
        event = feedback.event
        if not self.outputs:
            raise ValueError("请先选择变量并运行分析。")
        if event == Event.SELECT_OUTPUT:
            if feedback.output not in self.outputs:
                raise ValueError("请切换到已分析的输出。")
            self.active = feedback.output
            self._advance(S.COMPLETED if self.current.accepted else S.WAITING_FEEDBACK)
            return self

        old = self.current
        flags, excluded, result = old.flags, old.excluded, old.result
        rows = frozenset(feedback.rows)
        if event in {Event.FLAG, Event.UNFLAG, Event.EXCLUDE, Event.RESTORE}:
            if not rows or not rows.issubset(self.bundle.row_ids):
                raise ValueError("请选择存在的原始行号。")
        elif event not in {Event.RECHECK, Event.ACCEPT} or rows:
            raise ValueError("请通过 select 更改变量，或检查事件和行号。")

        # 标记不改变样本。排除和恢复用集合运算，重复操作不会反转用户意图。
        if event == Event.FLAG:
            flags |= rows
        elif event == Event.UNFLAG:
            flags -= rows
        elif event == Event.EXCLUDE:
            excluded |= rows
        elif event == Event.RESTORE:
            excluded -= rows

        # 重算只接触当前输出，若计算失败则保留原版本及接受状态供用户修正。
        if event in {Event.EXCLUDE, Event.RESTORE, Event.RECHECK}:
            original = self.stage
            self._advance(S.REANALYZING)
            try:
                result = analyze_pair(
                    self.bundle,
                    self.x,
                    self.active,
                    self.config,
                    excluded,
                    event == Event.RECHECK,
                    self._advance,
                )
            except Exception:
                self._advance(S.ERROR)
                self._advance(original)
                raise
        accepted = event == Event.ACCEPT
        self._advance(S.COMPLETED if accepted else S.WAITING_FEEDBACK)
        self.outputs[self.active].history.append(
            Version(feedback, flags, excluded, result, accepted)
        )
        return self
