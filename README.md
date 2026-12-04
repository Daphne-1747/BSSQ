# SPY 次日 VaR 预测

[英文报告（PDF）](05_report/SPY_VaR_report.pdf) · [英文源稿](05_report/Manuscript.md) · [14 项研究目标核对](docs/PROJECT_STATUS.md) · [版本记录](docs/VERSIONS.md) · [验收记录](docs/ACCEPTANCE.md)

预测目标是下一个有观测的交易日的 SPY 对数收益率。每个目标日均以此前可得信息预测 1%、5%、10% 左尾分位数。固定正式期为 2008-02-05 至 2018-06-27，共 2,618 个日期。历史验证集只用于选模。

## 用已保存的逐日预测回测

在项目根目录执行。建议使用 Python 3.12。回测程序要求一个尚未存在的输出目录。输出含四个传统窗口与正式比较各自的明细表和主表。`--verify` 对齐索引、指标、例外数及数值，与随附冻结表比较，绝对容差为 1e-12。

```sh
python -m pip install -r requirements-backtest.txt
python -B 04_overall_evaluation/code/backtest_saved.py --out rerun_backtests --verify
```

## 项目目录

| 目录 | 内容 |
|---|---|
| data | 原始输入 spy_data.csv。首列为观测日期，log_ret 为小数单位日对数收益，rv5 和 bv 为给定实现测度。文件有 4,640 行，始于 2000-01-04。原供应商、隔夜处理及节假日缺口未获独立确认。 |
| 01_data_exploration | 探索脚本、原始特征与日志、重新生成的表图 |
| 02_classical_models | HS、GARCH-t 和三种 HAR 模型，分四个滚动窗口保存每日预测和结果 |
| 03_neural_network | 历史验证、架构与学习率选择、冻结配置、正式 MLP/LSTM 的逐种子预测及区块 |
| 04_overall_evaluation | 共用检验定义、快速回测、区块审计、比较表和按日期合并的正式预测 |
| 05_report | 论文、制图与排版程序、正文图和图 1–4 的历史原图 |
| docs | 版本、历史清单、审计、运行证据及环境记录 |

完整仓库包含中间训练结果和溯源材料。课程精简包保留 PDF、源稿、程序、输入、逐日预测、核对表和制图依赖。历史日志、训练区块、旧图和项目内部文档可在完整仓库查阅。

## 从原始输入按阶段运行

安装完整环境后执行所需阶段。冻结的历史代码校验输入和部分代码的字节指纹。入口会临时把原脚本按它们预期的相邻位置放置，并将输出写到指定的新目录。正式训练较耗时。

```sh
python -m pip install -r requirements.txt
python run_experiment.py eda --out runs/eda
python run_experiment.py classical --out runs/classical --workers 4
python run_experiment.py validation --out runs/validation --workers 4
python run_experiment.py tuning --validation runs/validation --out runs/tuning --workers 4
python run_experiment.py design-check
python run_experiment.py formal --out runs/formal --workers 4
```

最后两条默认读取随包冻结的选模文件和传统 W1000 日预测。若要测试从头运行得到的上游文件，给两条命令显式传入 `--selection runs/tuning/frozen_selection.json --classical runs/classical/forecasts_W1000.csv`。设计检查会验证哈希和 2,618 个日期。完整仓库可用 `python run_experiment.py audit-blocks --out runs/block_audit` 核对 2,500 份训练记录、五种子均值及 60 份跨机参考。新一轮训练和图像输出可能因数值库版本发生微小差异。

```sh
python 05_report/code/make_report_figures.py --out runs/figures
python 05_report/code/build_report.py --output runs/report.pdf
```

第一条从数据和预测重绘五幅图。第二条读取 05_report 内的源稿和正式图排版。独立回测环境为 Windows Python 3.12.5、NumPy 2.3.5、pandas 2.2.3、SciPy 1.17.0。既有本机神经训练使用 PyTorch 2.10.0+cpu。正式 PDF 的逐字节复现使用 Python 3.12.4、Matplotlib 3.8.4、ReportLab 4.2.5。requirements.txt 汇集了各阶段依赖；各阶段原实测环境见 docs/environment。
