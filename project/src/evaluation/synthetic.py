"""功能：生成分批实验及可追溯真值。实现：按独立种子采样曲线，再向互斥行注入故障。
用法：遍历 manifest('dev')，用 generate(case) 取数据和标签。输出：DataBundle 与行号标签字典。
依赖：NumPy、pandas、core.data_loader。真值公式独立于拟合器，避免两端共用公式错误。
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..core.data_loader import bundle_from_frame

# 预设有明显曲率的典型实验，连续扰动参数和量程。窄范围及库外关系另作压力测试。
TRUTH = {
    "proportional": ((2.0,), lambda x, a: a * x),
    "linear": ((1.2, 3.0), lambda x, a, b: a * x + b),
    "quadratic": ((0.8, -6.0, 10.0), lambda x, a, b, c: a * x * x + b * x + c),
    "inverse": ((8.0,), lambda x, a: a / x),
    "power": ((1.4, 1.55), lambda x, a, b: a * x**b),
    "exponential": ((1.5, 0.48), lambda x, a, b: a * np.exp(b * x)),
    "logarithmic": ((3.0, 2.0), lambda x, a, b: a * np.log(x) + b),
    "outside": ((2.0,), lambda x, a: np.sin(a * x)),
}
SEEDS = {"dev": 13101, "validation": 43101, "test": 73101}
ERRORS = ("offset", "relation", "missing", "text", "duplicate")


@dataclass(frozen=True)
class Case:
    seed: int
    family: str
    params: tuple
    low: float
    high: float
    n: int
    noise: float
    fraction: float
    group: str = "standard"


def manifest(split):
    # 每个批次的基础曲线都单独抽取。每个函数覆盖同一组噪声和污染比例，开发集缩小规模。
    base = SEEDS[split]
    grid = [(s, p) for s in (0.005, 0.02, 0.06) for p in (0.0, 0.05, 0.10)]
    for j, (family, (params, _)) in enumerate(TRUTH.items()):
        cases = grid if split != "dev" else [grid[0], grid[5]]
        for i, (noise, fraction) in enumerate(cases + [(0.02, 0.0)]):
            seed = base + 100 * j + i
            rng = np.random.default_rng(seed)
            group = "narrow" if i == len(cases) else "standard"
            if family == "outside":
                if group == "narrow":
                    continue
                group = "outside"
            lo, hi = (rng.uniform(0.75, 1.1), rng.uniform(7.0, 9.0))
            if group == "narrow":
                hi = lo * 1.015
            yield Case(
                seed,
                family,
                tuple(rng.uniform(0.88, 1.12, len(params)) * params),
                lo,
                hi,
                int(rng.choice([60, 80, 100])),
                noise,
                fraction,
                group,
            )


def generate(case):
    # 先计算无噪声量程，再以量程为单位叠加高斯噪声，避免用注入后的极值定义噪声。
    rng = np.random.default_rng(case.seed)
    x = np.linspace(case.low, case.high, case.n)
    exact = TRUTH[case.family][1](x, *case.params)
    span = np.ptp(exact)
    clean = exact + rng.normal(0, case.noise * span, len(x))
    y = clean.astype(object)
    labels = {}
    count = round(case.n * case.fraction)
    if not 0 <= count < case.n:
        raise ValueError("注入数量应小于样本数。")

    # 首行留作重复来源。局部异常在原量程内向另一侧移动，不能仅依赖单列极值检出。
    indices = rng.choice(np.arange(1, case.n), count, replace=False)
    for j, i in enumerate(indices):
        kind = ERRORS[(j + case.seed) % len(ERRORS)]
        labels[int(i + 2)] = kind
        if kind == "offset":
            y[i] += rng.choice([-1, 1]) * rng.uniform(0.18, 0.45) * span
        elif kind == "relation":
            direction = 1 if exact[i] < (exact.max() + exact.min()) / 2 else -1
            y[i] = exact[i] + direction * rng.uniform(0.12, 0.28) * span
        elif kind == "missing":
            y[i] = ""
        elif kind == "text":
            y[i] = "ERR"
        else:
            x[i], y[i] = x[0], y[0]
    return bundle_from_frame(pd.DataFrame({"x": x, "y": y}), f"{case.seed}.csv"), labels
