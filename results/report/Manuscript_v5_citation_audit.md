# 第五版参考文献与文内引述核查
依据原第五版的 30 条书目逐条定位文内引用。两处原文论断需补独立来源，最终共 32 条。以下列示终稿的作者、刊年、题名、出处及 DOI 或稳定链接，并指出与论断直接相关的原文位置。章节号与排版稿一致。

### 1. Andersen, T. G., & Bollerslev, T.

Andersen, T. G., & Bollerslev, T. (1998). Answering the Skeptics: Yes, Standard Volatility Models do Provide Accurate Forecasts. International Economic Review, 39(4), 885–905. <https://doi.org/10.2307/2527343>

§1｜论文开头及实证部分用日内高频收益改善事后波动测量，支持测量动机。SPY 数据供应商及隔夜成分的判断来自本文数据说明。

### 2. Angelidis, T., Benos, A., & Degiannakis, S.

Angelidis, T., Benos, A., & Degiannakis, S. (2004). The use of GARCH models in VaR estimation. Statistical Methodology, 1(1-2), 105–128. <https://doi.org/10.1016/j.stamet.2004.08.004>

§2.2｜原文比较不同 GARCH 规格、创新分布和估计样本长度的一日 VaR，支持正文对模型和窗口选择的讨论。

### 3. Artzner, P., Delbaen, F., Eber, J.-M., & Heath, D.

Artzner, P., Delbaen, F., Eber, J.-M., & Heath, D. (1999). Coherent Measures of Risk. Mathematical Finance, 9(3), 203–228. <https://doi.org/10.1111/1467-9965.00068>

§1｜定义 3.3 及其反例支持 VaR 给出损失阈值，以及 VaR 在一般情形下可能违反次可加性。

### 4. Audrino, F., & Chassot, J.

Audrino, F., & Chassot, J. (2024). HARd to beat: The overlooked impact of rolling windows in the era of machine learning. arXiv:2406.08041. <https://doi.org/10.48550/arXiv.2406.08041>

§2.4｜预印本 §4.3 印刷页 14 确认 630 日窗口、每日重估 HAR/HAR–VIX，以及机器学习的固定时间切分。保留预印本作者顺序、年份和定位，补预印本 DOI。2026 年正式期刊版作者顺序为 Chassot、Audrino，DOI 为 10.1016/j.ijforecast.2025.06.003。

### 5. Barndorff-Nielsen, O. E., & Shephard, N.

Barndorff-Nielsen, O. E., & Shephard, N. (2004). Power and Bipower Variation with Stochastic Volatility and Jumps. Journal of Financial Econometrics, 2(1), 1–37. <https://doi.org/10.1093/jjfinec/nbh001>

§2.1｜原文 §2.4、§3.3 的一致性结果支持在相应假设下用 BV 估计连续变差，用 RV 与 BV 之差刻画跳跃成分。取正部是本文的代理量处理。

### 6. Bollerslev, T.

Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. Journal of Econometrics, 31(3), 307–327. <https://doi.org/10.1016/0304-4076%2886%2990063-1>

§2.2｜原文 §2 式（2）支持条件方差递推；本文采用的标准化 Student 创新为具体建模选择。

### 7. Christoffersen, P. F.

Christoffersen, P. F. (1998). Evaluating Interval Forecasts. International Economic Review, 39(4), 841–862. <https://doi.org/10.2307/2527341>

§1、§2.5.2｜§§3.1–3.3 区分覆盖与命中序列依赖，并推导与一阶马尔可夫备择的联合检验。支持本文危机段和全期的检验解释。

### 8. Chronopoulos, I., Raftapostolos, A., & Kapetanios, G.

Chronopoulos, I., Raftapostolos, A., & Kapetanios, G. (2024). Forecasting Value-at-Risk Using Deep Neural Network Quantile Regression. Journal of Financial Econometrics, 22(3), 636–669. <https://doi.org/10.1093/jjfinec/nbad014>

§2.3｜摘要和实证应用均以深度神经分位数回归预测 VaR。年份以 2024 卷期为准，网络首发为 2023 年。

### 9. Corsi, F.

Corsi, F. (2009). A Simple Approximate Long-Memory Model of Realized Volatility. Journal of Financial Econometrics, 7(2), 174–196. <https://doi.org/10.1093/jjfinec/nbp001>

§2.2｜式（4）、§2 给出多尺度已实现波动结构。原文以波动为预测目标；收益分位数的具体变体由同段其他文献支撑。

### 10. Corsi, F., Audrino, F., & Renò, R.

Corsi, F., Audrino, F., & Renò, R. (2012). HAR modeling for realized volatility forecasting. In L. Bauwens, C. Hafner, & S. Laurent (Eds.), Handbook of Volatility Models and Their Applications (pp. 363–382). Wiley. <https://doi.org/10.1002/9781118272039.ch15>

§1｜手册第 15 章解释日、周、月波动分解及持续性。支持研究动机，各尺度在 SPY 上的损失差为本文结果。

### 11. Engle, R. F.

Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. Econometrica, 50(4), 987–1007. <https://doi.org/10.2307/1912773>

§2.1｜原文第 999–1000 页用平方残差对其滞后项做辅助回归并构造 LM 检验。五阶和 SPY 统计量均为本文设定或结果。

### 12. Engle, R. F., & Manganelli, S.

Engle, R. F., & Manganelli, S. (2004). CAViaR: Conditional Autoregressive Value at Risk by Regression Quantiles. Journal of Business & Economic Statistics, 22(4), 367–381. <https://doi.org/10.1198/073500104000000370>

§2.3、§2.5.3｜§3 式（1）支持 CAViaR 的递推结构；§5 与附录 A 的 DQ8 条件限定样本外定理的适用范围。已明确固定窗口下采用渐近参考分布，避免把定理解释成对本实验显著性水平的保证。

### 13. Gers, F. A., Schmidhuber, J., & Cummins, F.

Gers, F. A., Schmidhuber, J., & Cummins, F. (2000). Learning to forget: Continual prediction with LSTM. Neural Computation, 12(10), 2451–2471. <https://doi.org/10.1162/089976600300015015>

§2.3｜新增。摘要及 §3.1 直接给出自适应遗忘门，用于补全状态更新公式的历史归属。

### 14. Geweke, J., & Porter-Hudak, S.

Geweke, J., & Porter-Hudak, S. (1983). The estimation and application of long memory time series models. Journal of Time Series Analysis, 4(4), 221–238. <https://doi.org/10.1111/j.1467-9892.1983.tb00371.x>

§2.1｜摘要及估计方法支持低频对数周期图回归。SPY 数据上的带宽和估值属于本文。结构突变的解释另引 Granger 与 Hyung。

### 15. Glosten, L. R., Jagannathan, R., & Runkle, D. E.

Glosten, L. R., Jagannathan, R., & Runkle, D. E. (1993). On the relation between the expected value and the volatility of the nominal excess return on stocks. The Journal of Finance, 48(5), 1779–1801. <https://doi.org/10.1111/j.1540-6261.1993.tb05128.x>

§2.1｜第 1779 页摘要支持正负意外收益对应不同的条件波动变化。本文按上一日收益符号分组的均值仅作描述。

### 16. Gneiting, T., Wolffram, D., Resin, J., Kraus, K., Bracher, J., Dimitriadis, T., Hagenmeyer, V., Jordan, A. I., Lerch, S., Phipps, K., & Schienle, M.

Gneiting, T., Wolffram, D., Resin, J., Kraus, K., Bracher, J., Dimitriadis, T., Hagenmeyer, V., Jordan, A. I., Lerch, S., Phipps, K., & Schienle, M. (2023). Model Diagnostics and Forecast Evaluation for Quantiles. Annual Review of Statistics and Its Application, 10, 597–621. <https://doi.org/10.1146/annurev-statistics-032921-020240>

§2.5.1｜§3 的一致评分函数与非对称分段线性评分支持用 pinball loss 评价分位数预测。核对了 11 位作者及顺序。

### 17. Granger, C. W. J., & Hyung, N.

Granger, C. W. J., & Hyung, N. (2004). Occasional structural breaks and long memory with an application to the S&P 500 absolute stock returns. Journal of Empirical Finance, 11(3), 399–421. <https://doi.org/10.1016/j.jempfin.2003.03.001>

§2.1｜新增。第 399 页摘要及实证研究比较偶发结构突变与分数单整对绝对收益持续性的解释。本文只援引可能机制。

### 18. Haugom, E., Ray, R., Ullrich, C. J., Veka, S., & Westgaard, S.

Haugom, E., Ray, R., Ullrich, C. J., Veka, S., & Westgaard, S. (2016). A parsimonious quantile regression model to forecast day-ahead value-at-risk. Finance Research Letters, 16, 196–207. <https://doi.org/10.1016/j.frl.2015.12.006>

§1、§2.2｜期刊摘要及引言支持将多尺度波动纳入下一日 VaR 的直接分位数预测。本文特定的 RV5 变换与嵌套规格另行说明。

### 19. Hendricks, D.

Hendricks, D. (1996). Evaluation of value-at-risk models using historical data. Federal Reserve Bank of New York Economic Policy Review, 2(1), 39–69. <https://www.newyorkfed.org/research/epr/96v02n1/9604hend.html>

§2.2｜原文第 43 页及第 67 页注 19 采用历史损失排序。已区分原文排序取值和本文线性插值。美联储书目给出 39–69 页，原刊使用纽约联储稳定链接。

### 20. Hochreiter, S., & Schmidhuber, J.

Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation, 9(8), 1735–1780. <https://doi.org/10.1162/neco.1997.9.8.1735>

§2.3｜第 1744 页图 1 支持 LSTM 架构来源。原始单元的固定自连接与本文遗忘门有别，已补 Gers 等。

### 21. Holm, S.

Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, 6(2), 65–70. <https://www.jstor.org/stable/4615733>

§2.5.3、§3.5、附录 C｜§2 流程 1 和定理 1 支持顺序拒绝的族错误率控制；15 项构成一个检验族是本研究的选择。JSTOR 4615733 是稳定编号，未将其当成已注册 DOI。

### 22. Jarque, C. M., & Bera, A. K.

Jarque, C. M., & Bera, A. K. (1987). A test for normality of observations and regression residuals. International Statistical Review, 55(2), 163–172. <https://doi.org/10.2307/1403192>

§2.1｜原文基于偏度和峰度构造正态性检验。正文将样本计算所得概率标为名义值。

### 23. Kingma, D. P., & Ba, J.

Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. Third International Conference on Learning Representations. <https://arxiv.org/abs/1412.6980>

§2.3｜算法 1 支持用梯度的一阶矩和二阶原点矩更新参数。2015 为 ICLR 会议年，作者预印本 2014 年首发，预印本 DOI 为 10.48550/arXiv.1412.6980。

### 24. Koenker, R., & Bassett, G., Jr.

Koenker, R., & Bassett, G., Jr. (1978). Regression Quantiles. Econometrica, 46(1), 33–50. <https://doi.org/10.2307/1913643>

§2.2｜第 38 页 §3 给出带分位数权重的残差最小化目标。滚动估计是本文对该目标的应用。

### 25. Kupiec, P. H.

Kupiec, P. H. (1995). Techniques for Verifying the Accuracy of Risk Measurement Models. The Journal of Derivatives, 3(2), 73–84. <https://doi.org/10.3905/jod.1995.407942>

§2.5.2｜同题美联储作者工作论文 §V 式（7）–（8）支持用全期突破数检验名义失败概率。期刊卷页和 DOI 另核对；公式定位来自作者工作论文。

### 26. Kılıç, R.

Kılıç, R. (2026). Linear and nonlinear econometric models versus machine-learning models: Evidence from realized-volatility forecasting. Finance and Economics Discussion Series 2025-061r1. Board of Governors of the Federal Reserve System. <https://doi.org/10.17016/FEDS.2025.061r1>

§2.4｜修订版印刷页 14、15 和 55（表 A1）分别支持标普十年滚动窗口、年度基准重估与季度敏感性。按正文题名页及 DOI 注册记录修订题名并补 DOI，保留修订版 2026 年。

### 27. Ljung, G. M., & Box, G. E. P.

Ljung, G. M., & Box, G. E. P. (1978). On a measure of lack of fit in time series models. Biometrika, 65(2), 297–303. <https://doi.org/10.1093/biomet/65.2.297>

§2.1｜第 297–298 页给出基于前若干阶自相关的统计量。相关概率使用常规渐近近似，已将两处 p 值标为名义值。

### 28. Meng, X., & Taylor, J. W.

Meng, X., & Taylor, J. W. (2018). An approximate long-memory range-based approach for value at risk estimation. International Journal of Forecasting, 34(3), 377–388. <https://doi.org/10.1016/j.ijforecast.2017.11.007>

§2.2｜作者稿 §3.3.2 式（14）–（16）的 RV-QRHAR 是文章比较的基准，文章本身提出区间度量变体。正文已指明所引的是该基准。

### 29. Moon, S. J., Jeon, J.-J., Lee, J. S. H., & Kim, Y.

Moon, S. J., Jeon, J.-J., Lee, J. S. H., & Kim, Y. (2021). Learning Multiple Quantiles With Neural Networks. Journal of Computational and Graphical Statistics, 30(4), 1238–1248. <https://doi.org/10.1080/10618600.2021.1909601>

§2.3｜§2 联合估计有序分位数，使用系数约束。已区分其方法与本文以 softplus 正间距约束输出的实现。

### 30. Taylor, J. W.

Taylor, J. W. (2000). A quantile regression neural network approach to estimating the conditional density of multiperiod returns. Journal of Forecasting, 19(4), 299–311. <https://doi.org/10.1002/1099-131X%28200007%2919%3A4%3C299%3A%3AAID-FOR775%3E3.0.CO%3B2-V>

§2.3｜第 299 页摘要支持用分位数回归神经网络估计不同持有期的收益分位数。DOI 中的特殊字符采用链接所需的百分号编码。

### 31. Vo, M.

Vo, M. (2026). Deep Quantile Forecasting: Evaluating Advanced Neural Networks for Multi-Horizon Value-at-Risk. International Journal of Financial Studies, 14(8), 218. <https://doi.org/10.3390/ijfs14080218>

§2.3｜原文比较四个预测期限，§3.2.3 同时将回看长度纳入调参。正文已按这两个事实说明与本研究固定一步期限的区别。

### 32. Wang, J., Wang, S., Lv, M., & Jiang, H.

Wang, J., Wang, S., Lv, M., & Jiang, H. (2024). Forecasting VaR and ES by using deep quantile regression, GANs-based scenario generation, and heterogeneous market hypothesis. Financial Innovation, 10, 36. <https://doi.org/10.1186/s40854-023-00564-5>

§2.3｜摘要和第 9–11 页支持以 Mogrifier 循环网络估计 VaR，并通过生成场景计算 ES。卷期年为 2024，DOI 含 2023 的编号片段。

## 核查范围
期刊出版、工作论文和预印本按所引版本区分年、作者顺序和 DOI。Haugom 的模型动机按出版社摘要及引言核查。Kupiec 的公式按作者同题工作论文核查。原稿的 SPY 样本数、预测、损失和检验值属于本文实验结果，不归于外部文献。