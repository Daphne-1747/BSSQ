# 版本与回测入口

版本是在本次归档时建立的。提交 SHA 固定内容，archive/ 下的版本分支便于检出。

| 版本 | 提交或快照 | 可复核的内容 |
|---|---|---|
| v0.1.0 | [8e387128](https://github.com/Daphne-1747/BSSQ/commit/8e3871285eec2aaa0f2476ef88f177125605ba45) | 原始输入与数据探索，20 张复算表、9 张图，以及原始特征与日志 |
| v0.2.0 | [c475ce25](https://github.com/Daphne-1747/BSSQ/commit/c475ce2548c28be6e9d8937868a5531e8c64fa8e) | 传统基准的四个窗口，157,080 个逐日分位数和 180 行回测 |
| v0.3.0 | [6f31bfc9](https://github.com/Daphne-1747/BSSQ/commit/6f31bfc9a49a16fc0ce4957839df2418be4334c6) | 274 日历史验证与调参，13 种配置、910 份不同的区块–种子拟合 |
| v1.0.0 | [2d6e9987](https://github.com/Daphne-1747/BSSQ/commit/2d6e9987c671b2753ebba963a8a6a18507edd1ed) | 所有正式实验结果，2,500 份区块、52,360 个逐种子日预测 |
| v1.1.0 | [报告版本](https://github.com/Daphne-1747/BSSQ/tree/archive/v1.1.0) | 沿用 v1.0.0 数据，增加报告、图和项目盘点 |
| v1.2 | [学术提交分支](https://github.com/Daphne-1747/BSSQ/tree/submission/academic-v1.2) | 直接可读的完整源码和按功能分组的结果、13 页论文与覆盖附录、原图、精简包回测入口。冻结基线 19dcb1a6。 |

本版运行请见 [README](../README.md)，复核范围和提交包指纹见 [ACCEPTANCE](ACCEPTANCE.md)。docs/manifests 保留旧版归档清单与逐文件迁移对照。旧版的 restore.py 请在相应历史版本根目录使用。
