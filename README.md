# SPY 次日 VaR 预测

[项目盘点](PROJECT_STATUS.md) · [版本索引与回测命令](VERSIONS.md) · [研究报告](05-report/SPY_VaR_report.pdf) · [正式结果表](04-oos/main_table_W1000.csv)

用 4,640 个 SPY 日度观测比较历史模拟、GARCH-t、线性 HAR 分位数回归、MLP 与 LSTM。正式样本外区间为 2008-02-05 至 2018-06-27，共 2,618 日。收益分位数采用小数单位，例外定义为当日实现报酬严格低于预测分位数。

## 版本与项目状态

版本号是此次整理时建立的归档里程碑。各阶段以 Git 提交固定，代码与输出保留原来的文件名。可通过仓库提交历史查看各版本；最终版本索引见 VERSIONS.md。

| 归档版本 | 已有证据 | 文件入口 |
|---|---|---|
| v0.1.0 | 清理后日数据、原始探索日志与特征、复算值及图表。两份特征表均为 4,619 × 16，索引与缺失位置相同，最大数值差 1.78 × 10⁻¹⁵ | 01-eda/ |
| v0.2.0 | HS、GARCH-t、HAR-D、HAR-DW、HAR-DWM。W=500、1000、1500、2000，四个窗口共 180 行回测；含逐日原始/排序后预测、估计诊断及图 | 02-classical/ |
| v0.3.0 | 2007-01-03 至 2008-02-04 的 274 日历史验证、有限搜索、13 组配置，共 910 份不同的区块–种子拟合（含首轮 280 份）。冻结主 LSTM 回看 5 日，五种子集成 | 03-selection/ |
| v1.0.0 | MLP 与 LSTM L5/L10/L22，W=1000，每 21 个交易日重估。125 段 × 4 规格 × 5 种子，2,500 份区块与 52,360 个逐种子日预测。72 行正式回测含 8 个模型、3 个尾端和 3 个时期 | 04-oos/ |
| v1.1.0 | 沿用原英文初稿章节，将冻结选模、神经网络、匹配频率的基准、危机期及全期比较写入报告 | 05-report/ |

## 复现

下载或克隆需要的版本，在仓库根目录运行以下命令。第一步逐件核对压缩包内的路径、字节数和 SHA-256，并恢复脚本需要的目录结构。已存在且内容不同的文件会触发报错。

```sh
python restore.py experiment
cd experiment
python -m pip install -r requirements_all.txt
python audit_formal.py --reference formal_final --candidate local_full
```

以上复核使用已保存的逐日预测，无需重新训练。训练环境见 environment_local.txt；如需从头独立训练，请指定新输出目录。

```sh
python 04b_neural_forecasting.py --workers 4 --out independent_run
python audit_formal.py --reference formal_final --candidate independent_run
```

可在同一实验目录分别重算早期阶段：

```sh
python 01_data_exploration.py --data spy_data.csv --out exploration_new
python classical/02_classical_models.py --data spy_data.csv --output classical_new --workers 4
python 03_neural_validation.py --out validation_new --workers 4
python 03b_hyperparameter_selection.py --original validation_new --out tuning_new --workers 4
```

历史验证信号用于选模。正式复跑读取原 tuning/frozen_selection.json。探索程序的早期 HS 示范有不同的起止日期，正式结论均取自冻结 OOS。每阶段 manifest.csv 同时列出包内文件名和检验和。各文件的模型命名与相对损失基准可能不同：经典阶段相对 HS，最终神经网络表相对每 21 日重估的 HAR-DWM-21d。

## 已知边界与待办

- 实验文件支持日期、窗口、标准化和结果的核对。全历史样本的探索曾用于研究设计；正式模型的历史选模在 OOS 开始前结束。
- 当前独立跨机对照仅覆盖 60/2,500 份区块。3,360 个分位数的例外判定一致，预测值最大差 14.16 个基点。完整第二机器复训仍待完成。
- 数据提供方对 rv5 原始单位、隔夜／调整处理及少数早期交易日缺口的说明尚缺。现有模型使用 sqrt(rv5)；数据仅覆盖 SPY，止于 2018-06-27。
- GARCH 已有数值核对，尚缺独立软件包复算。损失差异按实际幅度报告，正式设计没有模型间损失显著性检验。
- BV／跳跃项、非对称波动、ES、多资产和更晚时期属于可选扩展。正式结果已完成，最终定稿、提交以及作者确认仍待办理。
