# 版本与回测入口

版本是在本次归档时建立的。提交 SHA 固定内容，archive/ 下的版本分支便于检出。

| 版本 | 提交或快照 | 可复核的内容 |
|---|---|---|
| v0.1.0 | [8e387128](https://github.com/Daphne-1747/BSSQ/commit/8e3871285eec2aaa0f2476ef88f177125605ba45) | 原始输入与数据探索，20 张复算表、9 张图，以及原始特征与日志 |
| v0.2.0 | [c475ce25](https://github.com/Daphne-1747/BSSQ/commit/c475ce2548c28be6e9d8937868a5531e8c64fa8e) | 传统基准的四个窗口，157,080 个逐日分位数和 180 行回测 |
| v0.3.0 | [6f31bfc9](https://github.com/Daphne-1747/BSSQ/commit/6f31bfc9a49a16fc0ce4957839df2418be4334c6) | 274 日历史验证与调参，13 种配置、910 份不同的区块–种子拟合 |
| v1.0.0 | [2d6e9987](https://github.com/Daphne-1747/BSSQ/commit/2d6e9987c671b2753ebba963a8a6a18507edd1ed) | 所有正式实验结果，2,500 份区块、52,360 个逐种子日预测 |
| v1.1.0 | [报告版本](https://github.com/Daphne-1747/BSSQ/tree/archive/v1.1.0) | 沿用 v1.0.0 数据，增加报告、图和项目盘点 |

要复核论文用的正式预测，在命令行运行：

```sh
git clone --branch archive/v1.0.0 https://github.com/Daphne-1747/BSSQ.git SPY-v1
cd SPY-v1
python restore.py experiment
cd experiment
python -m pip install -r requirements_all.txt
python audit_formal.py --reference formal_final --candidate local_full
```

正式核对看第二段 candidate 输出，预期为 2,500/2,500 个区块、2,618 个日期、52,360 个三分位数向量，full_OOS_complete 为 true。第一段 reference 的 60/2,500 是独立参考机的试跑范围。核对程序会更新本地恢复目录中的审计表。从头独立训练时，请按 README 指定新的输出目录。各阶段 manifest.csv 保留压缩包名、原始文件路径、字节数和 SHA-256。
