"""功能：载入实验文件并保存原始行号。实现：先检查表头和记录宽度，再构建独立数值视图。
用法：load_data(路径或有 name 的上传对象, sheet=工作表名)。输出：DataBundle 或中文 ValueError。
依赖：标准库 csv、pandas、NumPy、openpyxl 及 schemas。
"""

import csv
from io import BytesIO, StringIO
from pathlib import Path

import numpy as np
import pandas as pd

from .schemas import DataBundle


def bundle_from_frame(frame, source="内存表格", sheet=None, row_ids=None):
    # 先在独立副本检查列名，避免自动重命名使用户把重复列当成不同的实验量。
    raw = frame.copy(deep=True).reset_index(drop=True)
    names = [str(c).strip() if not pd.isna(c) else "" for c in raw.columns]
    if raw.empty or raw.shape[1] < 2:
        raise ValueError("至少需要两列表头和一行数据，请检查分隔符或工作表。")
    if "" in names or len(set(names)) != len(names):
        raise ValueError("列名为空或重复，请为每个变量指定唯一名称。")
    raw.columns = raw.columns.map(str)

    # 数值转换失败只写入数值视图，保留原始空白和文本用于定位错误。
    numeric = raw.apply(pd.to_numeric, errors="coerce").astype(float)
    ids = np.arange(2, len(raw) + 2) if row_ids is None else np.asarray(row_ids, dtype=int)
    if len(ids) != len(raw) or len(set(ids)) != len(ids):
        raise ValueError("行号与原始数据不匹配。")
    return DataBundle(raw, numeric, ids, source, sheet)


def _csv(data):
    # 用表头判断常见分隔符。逐条解析并跟踪物理起始行，兼容带引号的多行记录。
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("请将 CSV 另存为 UTF-8 或 GB18030。")
    if not text.strip() or "\0" in text:
        raise ValueError("CSV 为空或包含二进制内容。")
    try:
        dialect = csv.Sniffer().sniff(text.splitlines()[0], delimiters=",;\t|")
        reader = csv.reader(StringIO(text, newline=""), dialect, strict=True)
        header = next(reader)
        rows, ids = [], []
        start = reader.line_num + 1
        for row in reader:
            if row and len(row) != len(header):
                raise ValueError(f"第 {start} 行字段数与表头不符。")
            rows.append(row or [""] * len(header))
            ids.append(start)
            start = reader.line_num + 1
        return pd.DataFrame(rows, columns=header, dtype=object), ids
    except (csv.Error, StopIteration) as exc:
        raise ValueError("无法解析 CSV，请检查表头、分隔符及引号。") from exc


def sheet_names(data):
    # 工作表选择发生在数据加载前，失败时不让底层压缩包异常进入界面。
    try:
        with pd.ExcelFile(BytesIO(data), engine="openpyxl") as book:
            return book.sheet_names
    except Exception as exc:
        raise ValueError("无法打开 XLSX，请检查文件格式或加密状态。") from exc


def load_data(file, sheet=None):
    # 路径和上传对象使用同一字节入口，重复读取不依赖文件指针位置。
    if isinstance(file, (str, Path)):
        name, data = Path(file).name, Path(file).read_bytes()
    else:
        name, data = file.name, file.getvalue()
    suffix = Path(name).suffix.lower()
    if suffix == ".csv":
        frame, ids = _csv(data)
        return bundle_from_frame(frame, name, row_ids=ids)
    if suffix != ".xlsx":
        raise ValueError("仅支持 CSV 和 XLSX 文件。")

    # 将第一行当普通单元格读取，阻止 pandas 对空表头或重名列自动补名。
    names = sheet_names(data)
    sheet = names[0] if sheet is None else sheet
    if sheet not in names:
        raise ValueError("所选工作表不存在。")
    try:
        frame = pd.read_excel(
            BytesIO(data),
            engine="openpyxl",
            sheet_name=sheet,
            header=None,
            dtype=object,
            keep_default_na=False,
        )
    except Exception as exc:
        raise ValueError("工作表解析失败，请检查单元格格式。") from exc
    if frame.empty:
        raise ValueError("工作表为空。")
    return bundle_from_frame(frame.iloc[1:].set_axis(frame.iloc[0], axis=1), name, sheet)


def default_outputs(bundle, x):
    # 允许少量录入错误，低于一半有效数值的列仍可手动勾选。
    return [
        c
        for c in bundle.numeric_data
        if c != x and np.isfinite(bundle.numeric_data[c]).mean() >= 0.5
    ]
