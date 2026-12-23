# 实验数据关系识别与质量复查助手

在本地读取 CSV 或 XLSX，逐个输出比较七类函数，并标出可疑读数的原始行号和依据。系统支持标记、排除、恢复和再次复查。所有操作只改变分析会话，原表保持不变。

## 环境与启动

在本目录打开 PowerShell。实测环境为 Windows、CPython 3.13.7、普通 CPU。直接依赖见 [src/requirements.txt](src/requirements.txt)。安装依赖需要联网，示例和合成评测可离线运行。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r src/requirements.txt
.\.venv\Scripts\python.exe -m streamlit run src/app.py --server.address=127.0.0.1 --browser.gatherUsageStats=false
```

打开终端显示的本地地址。选择「示例 CSV」，保留电流输入和两个输出，点击「开始分析」。示例由程序在本地生成。通道 A 应有 39/40 行参与拟合，首选线性。将鼠标悬停在上图橙色菱形上，可见原始行 16、实测 8.888 V、诊断预测 6.304 V。排除第 16 行后拟合行数降至 38，恢复后回到 39。通道 B 的首选为二次函数，第 12 行为 ERR。侧栏可导出 `analysis.md` 与 `review.csv`。

按 Ctrl+C 停止服务。界面和报告中的操作示例见[书面报告](report.md)。

## 评测与复现

在同一目录执行下列命令。评测会覆盖对应的派生文件，比较原始结果时请在副本中运行。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m src.evaluation.examples
& $py -m src.evaluation.run_evaluation dev
& $py -m src.evaluation.run_evaluation validation
& $py -m src.evaluation.run_evaluation test
& $py -m src.evaluation.real_case
& $py -m pytest -q
```

| 命令 | 随机种子 | 预期输出 | 实测耗时 |
|---|---|---|---|
| examples | 217 | 在 `examples/` 生成标定 CSV 与双工作表 XLSX | 约 1 秒 |
| dev | 13101 起 | 23 条曲线，输出到 `results/dev/` | 0.73 秒 |
| validation | 43101 起 | 79 条曲线，六组设置对比见 `results/validation/sweep.csv` | 8.33 秒 |
| test | 73101 起 | 读取[冻结配置](src/frozen.json)，生成 474 条[逐例结果](results/results.csv)、汇总和[三张图](results/figures/) | 1.66 秒 |
| real_case | 固定实测数据 | 从 NIST 读取 40 条观测，首选二次，生成 `results/pontius.json` | 取决于网络 |
| pytest | 同上 | 完整环境 70 项通过，缺少本地 Pontius 文件时跳过其中 1 项 | 6.86 秒 |

批次耗时采用程序内部计时，不含解释器启动。测试常规组 M3 的 Top-1 和 Top-3 均为 63/63，Macro-F1 约 0.90483。不同平台的浮点结果末位可能不同。逐例文件的 `ranking` 和 `flagged` 分别记录候选顺序与提示行号，用空格分隔。

`real_case` 联网读取数据且不保存原始文件。完整离线回归需从[数据说明](data.md)中的 NIST 链接另存原件，再执行下列命令，将路径替换为实际位置。

```powershell
$env:PONTIUS_DAT = "D:\data\Pontius.dat"
& $py -m src.evaluation.real_case $env:PONTIUS_DAT
& $py -m pytest -q
```

项目的目标与分工见[计划书](proposal.md)，AI 辅助与核查过程见[使用声明](ai-usage.md)。
