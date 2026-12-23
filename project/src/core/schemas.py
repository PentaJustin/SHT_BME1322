"""功能：约定数据、模型、反馈的公共接口。实现：数据类分开保存只读参数和每次计算结果。
用法：从 src.core.schemas 导入类型。输出：内存对象，不读写文件。依赖：Python、NumPy、pandas。
"""

from dataclasses import dataclass, field
from enum import StrEnum, auto

import numpy as np
import pandas as pd


# 参数均在此定义。评测通过替换不可变实例比较方案，防止一次实验改变其他会话。
@dataclass(frozen=True)
class AnalysisConfig:
    min_n: int = 6
    max_nfev: int = 250
    min_r2: float = 0.65
    max_nrmse: float = 0.18
    iqr: float = 1.5
    mad_z: float = 3.5
    robust_scale: float = 1.0
    max_reviews: int = 2
    top_k: int = 3
    epsilon: float = 1e-10


# 不可变默认对象可在多个接口间共享，测试和调参通过 replace 创建新配置。
DEFAULT_CONFIG = AnalysisConfig()


# 表格的物理行号单独保存。所有布尔掩码按原表顺序排列，不随 pandas 索引变化。
@dataclass(frozen=True)
class DataBundle:
    raw_data: pd.DataFrame
    numeric_data: pd.DataFrame
    row_ids: np.ndarray
    source: str
    sheet: str | None = None


# 每条记录仅对应一条依据，同一行可同时命中规则、单列检查和残差检查。
@dataclass(frozen=True)
class AnomalyRecord:
    row_id: int
    column: str
    kind: str
    actual: str
    reason: str
    prediction: float | None = None
    residual: float | None = None
    score: float | None = None
    threshold: float | None = None
    model: str = ""


@dataclass
class ValidationResult:
    valid_mask: np.ndarray
    issues: list[AnomalyRecord]
    warning: str = ""


# 失败候选保留原因和行号，空参数与空预测表示不可用，禁止将失败当成零误差。
@dataclass
class FitResult:
    model_id: str
    method: str
    row_ids: np.ndarray
    status: str
    warning: str = ""
    params: tuple[float, ...] = ()
    predicted: np.ndarray | None = None
    residuals: np.ndarray | None = None
    rss: float = np.inf
    rmse: float = np.inf
    r2: float = np.nan
    nrmse: float = np.inf

    @property
    def n(self):
        return len(self.row_ids)

    @property
    def k(self):
        return len(self.params)


# 将排名和拟合分开，以便在同一次评测中复用候选并比较 RSS 与 BIC。
@dataclass
class Ranked:
    fit: FitResult
    bic: float
    weight: float
    floored: bool


@dataclass
class SelectionResult:
    ranking: list[Ranked]
    status: str
    notes: list[str]

    @property
    def best(self):
        return self.ranking[0].fit if self.ranking else None


# 每轮记录针对哪个模型检查了哪些行。分析快照保留完整拟合，绘图无需再次求解。
@dataclass
class Review:
    method: str
    model: str
    threshold: float
    rows: tuple[int, ...]
    rmse: float
    note: str


@dataclass
class AnalysisResult:
    validation: ValidationResult
    mask: np.ndarray
    fits: list[FitResult]
    selection: SelectionResult
    diagnostic: FitResult | None
    anomalies: list[AnomalyRecord]
    reviews: list[Review] = field(default_factory=list)


# 状态描述工具调用顺序。事件来自用户，和内部自动复查分开记录。
class Stage(StrEnum):
    EMPTY = auto()
    DATA_LOADED = auto()
    VARIABLES_SELECTED = auto()
    DATA_VALIDATED = auto()
    MODEL_FITTED = auto()
    MODEL_EVALUATED = auto()
    ANOMALY_DETECTED = auto()
    WAITING_FEEDBACK = auto()
    REANALYZING = auto()
    COMPLETED = auto()
    ERROR = auto()


class Event(StrEnum):
    ACCEPT = auto()
    RECHECK = auto()
    FLAG = auto()
    UNFLAG = auto()
    EXCLUDE = auto()
    RESTORE = auto()
    SELECT_OUTPUT = auto()
    CHANGE_VARIABLES = auto()


@dataclass(frozen=True)
class Feedback:
    event: Event
    rows: tuple[int, ...] = ()
    output: str = ""
