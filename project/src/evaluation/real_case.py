"""功能：用 NIST Pontius 称重传感器实验核对回归系数。实现：在内存解析官方文件并对照认证值。
用法：python -m src.evaluation.real_case，可加本地 Pontius.dat 路径。
输出：results/pontius.json，仅保存摘要和源文件摘要值。依赖：标准库、NumPy、pandas、核心分析模块。
"""

import argparse
import json
from hashlib import sha256
from io import StringIO
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from ..core.analysis import analyze_pair
from ..core.data_loader import bundle_from_frame

URL = "https://www.itl.nist.gov/div898/strd/lls/data/LINKS/DATA/Pontius.dat"
CERTIFIED = [-0.316081871345029e-14, 0.732059160401003e-6, 0.673565789473684e-3]


def download():
    # 传输错误与输入内容错误分开处理，保留底层异常供排查。
    request = Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urlopen(request, timeout=25) as response:
            return response.read()
    except OSError as exc:
        raise ConnectionError("NIST 下载失败，可使用本地文件。") from exc


def parse_pontius(data):
    # 官方文件的说明部分也出现 Data 标记，最后一个标记才引出观测表。
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError as exc:
        raise ValueError("Pontius 文件必须为 ASCII 文本。") from exc
    if "Pontius" not in text:
        raise ValueError("请检查文件是否为 NIST Pontius 数据。")
    _, marker, block = text.rpartition("Data:")
    if not marker or not block.strip():
        raise ValueError("缺少 Pontius 数据区。")
    lines = block.strip().splitlines()
    if lines[0].split() != ["y", "x"]:
        raise ValueError("数据列顺序应为 y x。")
    if len(lines) != 41:
        raise ValueError("预期 40 行观测。")

    # 读取响应、载荷两列，遇到坏值时避免分析器静默屏蔽观测。
    try:
        points = np.loadtxt(StringIO(block.strip()), skiprows=1, ndmin=2, comments=None)
    except ValueError as exc:
        raise ValueError("观测格式错误，每行需要两列数值。") from exc
    if points.shape != (40, 2) or not np.isfinite(points).all():
        raise ValueError("需要 40 行、两列有限数值。")
    return pd.DataFrame(points, columns=["deflection", "load"])


def verify_pontius(data):
    # 离线入口只返回内存摘要，不访问网络或写入评测目录。
    frame = parse_pontius(data)
    # 注册表按二次项、一次项、截距排序，与 NIST 的参数列举顺序相反。
    result = analyze_pair(bundle_from_frame(frame, "Pontius"), "load", "deflection")
    quad = next(f for f in result.fits if f.model_id == "quadratic")
    np.testing.assert_allclose(quad.params, CERTIFIED, rtol=1e-8, atol=0)
    np.testing.assert_allclose(quad.r2, 0.999999900178537, rtol=1e-12)
    summary = {
        "source": URL,
        "sha256": sha256(data).hexdigest(),
        "n": quad.n,
        "ranking": [r.fit.model_id for r in result.selection.ranking[:3]],
        "parameters": quad.params,
        "certified": CERTIFIED,
        "r2": quad.r2,
        "rmse": quad.rmse,
        "max_relative_error": float(np.max(np.abs(np.array(quad.params) / CERTIFIED - 1))),
    }
    return summary


def main():
    # 仅命令行入口负责选择来源、写出原格式 JSON 并打印摘要。
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path, nargs="?")
    path = parser.parse_args().file
    summary = verify_pontius(path.read_bytes() if path else download())
    output = json.dumps(summary, indent=2)
    (Path(__file__).resolve().parents[2] / "results" / "pontius.json").write_text(
        output, encoding="utf8"
    )
    print(output)


if __name__ == "__main__":
    main()
