"""功能：集中定义七个候选函数。实现：用基函数矩阵或指数坐标描述预测及初值。
用法：REGISTRY[模型名].predict(x, 参数)。输出：原单位预测数组。依赖：NumPy 和标准库。
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Model:
    model_id: str
    name: str
    expression: str
    names: str
    basis: Callable | None
    domain_check: Callable = lambda x: True
    coordinate: Callable | None = None

    def predict(self, x, params):
        # 幂函数写成 exp(b ln x)，和指数函数共用数值保护及求解代码。
        if self.basis is not None:
            return self.basis(x) @ params
        a, b = params
        return a * np.exp(b * self.coordinate(x))

    def initial_guess(self, x, y):
        # 对每一列做长度缩放，避免大单位下 x² 列淹没常数项。还原后参数仍在原单位。
        if self.basis is not None:
            design = self.basis(x)
            scale = np.max(np.abs(design), axis=0)
            if np.any(scale == 0):
                raise ValueError("设计矩阵存在零列")
            coef, _, rank, _ = np.linalg.lstsq(design / scale, y, rcond=None)
            if rank < len(self.names):
                raise ValueError("设计矩阵秩不足")
            return coef / scale

        # 对数斜率只是起点。对带负号的响应保留振幅符号，在原响应空间优化最终误差。
        t = self.coordinate(x)
        keep = np.abs(y) > 0
        if keep.sum() < 2 or np.ptp(t[keep]) == 0:
            return np.array([np.mean(y), 0.0])
        b, log_a = np.polyfit(t[keep], np.log(np.abs(y[keep])), 1)
        return np.array([np.sign(np.mean(y)) * np.exp(np.clip(log_a, -300, 300)), b])


# 正比与反比禁止平移输入。对数、幂和反比必须对整批输入满足定义域。
def positive(x):
    return bool(np.all(x > 0))


REGISTRY = {
    m.model_id: m
    for m in [
        Model("proportional", "正比", "y = ax", "a", lambda x: x[:, None]),
        Model(
            "linear", "线性", "y = ax + b", "ab", lambda x: np.column_stack((x, np.ones_like(x)))
        ),
        Model("quadratic", "二次", "y = ax² + bx + c", "abc", lambda x: np.vander(x, 3)),
        Model(
            "inverse",
            "反比",
            "y = a/x",
            "a",
            lambda x: (1 / x)[:, None],
            lambda x: bool(np.all(x != 0)),
        ),
        Model("power", "幂", "y = ax^b", "ab", None, positive, np.log),
        Model("exponential", "指数", "y = a exp(bx)", "ab", None, coordinate=lambda x: x),
        Model(
            "logarithmic",
            "对数",
            "y = a ln(x) + b",
            "ab",
            lambda x: np.column_stack((np.log(x), np.ones_like(x))),
            positive,
        ),
    ]
}
