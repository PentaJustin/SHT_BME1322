"""功能：生成可直接演示的校准表。实现：固定种子合成两路电压并设置独立录入问题。
用法：python -m src.evaluation.examples。输出：examples 中的 CSV 及双工作表 XLSX。
依赖：NumPy、pandas、openpyxl。演示数据独立于评测批次。
"""

from pathlib import Path

import numpy as np
import pandas as pd


def main():
    # 两个输出分别模拟带截距的标定和二次响应。行号从 2 起算，便于与软件界面对照。
    rng = np.random.default_rng(217)
    x = np.linspace(0.5, 8, 40)
    a = (1.6 * x + 1.2 + rng.normal(0, 0.065, len(x))).round(3).astype(object)
    b = (0.42 * x**2 - 3.4 * x + 9 + rng.normal(0, 0.06, len(x))).round(3).astype(object)
    a[14] += 2.6
    a[29] = ""
    b[10] = "ERR"
    frame = pd.DataFrame({"电流 (mA)": x.round(3), "通道 A (V)": a, "通道 B (V)": b})

    # 两种文件共用首张表，第二张表用于演示候选库无法解释的振荡响应。
    folder = Path(__file__).resolve().parents[2] / "examples"
    folder.mkdir(exist_ok=True)
    frame.to_csv(folder / "calibration.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(folder / "calibration.xlsx") as book:
        frame.to_excel(book, sheet_name="双通道标定", index=False)
        pd.DataFrame({"时间 (s)": x, "电压 (V)": np.sin(5 * x)}).to_excel(
            book, sheet_name="振荡信号", index=False
        )


if __name__ == "__main__":
    main()
