# SPY 一步 VaR 模型比较 · 核校第五版

[论文 PDF](results/report/Manuscript_v5_checked.pdf) · [可编辑 Word](results/report/Manuscript_v5_checked.docx) · [文献核查](results/report/Manuscript_v5_citation_audit.md) · [完整回测表](results/evaluation/dq_results_v5.csv)

基于 submission/academic-v1.2（1fbc462）及第五版新增分析。研究在 2008-02-05 至 2018-06-27 的 2,618 个共同目标日比较十种规格，预测 1%、5%、10% 的下一交易日收益分位数。损失比较采用平均 pinball loss。突破率、UC、CC 和两阶滞后 DQ 用于校准诊断。五个主要规格的 15 项 DQ 检验进行 Holm 校正。

## 从报告找到代码和数据

| 报告内容 | 代码 | 对应输入或结果 |
|---|---|---|
| SPY 收益、RV5、BV 与探索性统计 | [exploration](code/exploration/) | [原始输入](results/data/spy_data.csv)、[探索结果](results/exploration/) |
| HS、GARCH-t、HAR-D/DW/DWM，四种滚动窗口 | [classical](code/classical/) | [按窗口归档的预测、GARCH 参数、HAR 系数及交叉记录](results/classical/) |
| MLP 与 LSTM-L5/L10/L22，历史验证、调参与五种子训练 | [neural](code/neural/) | [验证、选参与正式训练结果](results/neural/) |
| 匹配频率的 HAR、共同日期、逐日分位数及 UC/CC | [backtesting](code/backtesting/) | [正式预测与模型比较表](results/backtesting/formal/) |
| 平均损失、命中、危机分段、DQ、滚动敏感性 | [evaluation](code/evaluation/) | [主结果及绘图数据](results/evaluation/) |
| GARCH 跨实现校验、HAR 刷新间隔、危机输入范围 | [diagnostics](code/diagnostics/) | [逐日诊断与汇总](results/diagnostics/) |
| 定稿、表格、流程图、神经网络结构图 | [report](code/report/) | [论文及报告图件](results/report/) |

GARCH、HS 和 HAR 沿用同一个滚动估计程序。MLP 和 LSTM 共用训练、早停、种子与输出层代码。两组程序都保留原来的模型比较口径。训练区块保存在模型结果下，用于复核种子集成和跨环境核验。原始数据有 4,640 条记录。

## 使用已有预测复算第五版

以下命令从仓库根目录执行。数值再评估可使用 Python 3.12。报告制图和校核所用的较轻环境见 [评估依赖](code/requirements-evaluation.txt)。正式神经网络重估环境见 [训练依赖](code/requirements.txt)。建议两套依赖分别安装在独立虚拟环境中。

1. 核验原有逐日预测与覆盖回测（输出到一个新目录）：

       python code/backtesting/backtest_saved.py --out runs/coverage --verify
       python code/evaluation/dq_v5.py --verify

2. 从冻结的预测、实际收益、种子及分期数据重建损失与 DQ 结果：

       python code/evaluation/performance.py
       python code/evaluation/performance_checks.py
       python code/evaluation/dq_v5.py

   这些脚本写入 results/evaluation。DQ 的完整评估日期为 2,618 个，使用两个滞后后有效响应数为 2,616。CSV 包含三十个模型与尾部组合；补充规格只列原始 DQ 概率。

3. 再生成评估图与诊断：

       python code/evaluation/figures.py
       python code/diagnostics/diagnostics.py
       python code/diagnostics/garch_formula_check.py
       python code/diagnostics/build_figures.py

   附录中的独立 GARCH 重估另用 python code/diagnostics/garch_implementation_check.py；其实现版本为 arch 7.2.0。

4. 使用仓库中的结果与图件生成报告（需 Pandoc；导出 PDF 还需 Windows、Word 及 pywin32）：

       python code/report/build_report.py --out runs/report --pdf

## 从原始数据重新估计

    python code/run_experiment.py eda --out runs/eda
    python code/run_experiment.py classical --out runs/classical --workers 4
    python code/run_experiment.py validation --out runs/validation --workers 4
    python code/run_experiment.py tuning --validation runs/validation --out runs/tuning --workers 4
    python code/run_experiment.py design-check
    python code/run_experiment.py formal --out runs/formal --workers 4
    python code/run_experiment.py audit-blocks --out runs/block_audit

训练入口将共同定义和冻结的模型脚本放进临时运行目录，保留训练时使用的代码指纹和导入方式。design-check 和 formal 默认读取随库选参文件与主窗口经典预测；使用 --selection 和 --classical 可以指向新一轮的输出。不同依赖版本、字体与 Word 版本可能影响重估的数值尾数或 PDF 分页。