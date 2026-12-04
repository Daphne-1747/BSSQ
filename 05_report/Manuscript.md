# One-day-ahead Value-at-Risk forecasting for SPY

Heterogeneous realized volatility and nonlinear quantile models

Research report • Out-of-sample results • v1.2.0

## Abstract

We forecast the 1%, 5% and 10% lower quantiles of next-day SPY returns using return-based benchmarks, linear quantile regressions on realized volatility, and two neural architectures. A rolling experiment evaluates 2,618 common target dates from February 2008 to June 2018. Across four classical window lengths, adding weekly volatility to a daily-only regression reduces average quantile loss at every tail probability. Monthly volatility provides mixed gains. In the primary 1,000-day window, an MLP using the same three inputs as a linear HAR benchmark increases loss by 8.9%, 0.9% and 0.3% at the three tails when both are refitted every 21 observations. A five-day LSTM increases loss by 19.8%, 7.1% and 4.4%. The LSTM records 30 exceptions against 26.18 expected at 1% over the full sample, yet 14 against 4.82 expected during the 482-day crisis-related period. Similar full-sample frequencies can conceal materially different performance under stress.

*Keywords:* Value-at-Risk; realized volatility; quantile regression; GARCH; rolling window; neural networks.

# 1. Introduction

The measurement of downside risk is central to portfolio risk management and capital allocation. Value-at-Risk (VaR) characterizes a lower quantile of the conditional return distribution and provides a threshold for adverse returns over a specified horizon. A useful VaR forecast must respond to changing risk conditions without systematically understating or overstating the probability of a loss exceeding the threshold. Financial returns, however, exhibit heavy tails and time-varying volatility, making the estimation of such conditional quantiles challenging. VaR itself does not quantify the magnitude of losses beyond its threshold; expected shortfall offers a complementary perspective, but is outside the present study.

Conventional VaR methods differ in how they represent return dynamics and tail behavior. Historical simulation estimates an empirical quantile from past returns; GARCH-type methods specify a dynamic conditional variance and an innovation distribution. High-frequency price observations provide an additional source of information through realized volatility. The heterogeneous autoregressive framework of Corsi (2009) summarizes volatility at daily, weekly and monthly horizons, while the QRHAR formulation reviewed by Meng and Taylor (2018, equations 14–16) uses such information directly to estimate return quantiles. These approaches motivate a comparison between return-based risk forecasts and forecasts using multiscale realized measures.

The study addresses two main questions. First, does the inclusion of weekly and monthly realized volatility improve one-day-ahead quantile forecasts relative to daily volatility alone and return-based benchmarks? Second, can a nonlinear mapping or a sequential neural architecture improve on the linear HAR quantile specification? We expect recent volatility information to improve responsiveness to changing risk, but the incremental benefit of longer histories or greater model complexity is an empirical question rather than an assumption.

The study separates three comparisons. Nested HAR regressions measure the contribution of the weekly and monthly inputs. A linear HAR and an MLP share volatility features and a refitting schedule, allowing a direct comparison of the fitted mappings. The LSTM comparison additionally changes the representation of volatility history. All models face the same dated forecast targets.

Section 2 presents the data, models, historical selection procedure and evaluation design. Section 3 reports the classical ablations, window sensitivity and neural results. Section 4 discusses model choice and the limits of the evidence.

# 2. Data and methodology

## 2.1. Data and measurement

The supplied SPY dataset contains 4,640 dated observations from 4 January 2000 to 27 June 2018, with daily logarithmic returns (`log_ret`), a realized measure (`rv5`) and bipower variation (`bv`). Dates are unique and increasing; the three columns contain no missing values and both realized measures are positive. A small number of gaps in the observed trading-date sequence require confirmation against the original exchange calendar. No observations are interpolated: the forecasting horizon is the next available recorded trading observation. The original vendor, price-adjustment convention and treatment of non-trading hours have not been documented in the supplied task description.

Let $`r_{t} = \log\left( P_{t}/P_{t - 1} \right)`$ denote the recorded daily return, and let $`r_{t,j}`$ denote an intraday five-minute log return. Under the conventional variance-scale interpretation of the supplied realized measure, the measurement definitions are

``` math
RV5_{t} = \sum_{j = 1}^{M_{t}}r_{t,j}^{2},\quad\quad s_{t} = \sqrt{RV5_{t}},\quad\quad BV_{t} \approx \frac{\pi}{2}\sum_{j = 2}^{M_{t}}\left| r_{t,j} \right|\left| r_{t,j - 1} \right|.\quad\quad(1)
```

The task description calls `rv5` realized volatility without specifying its units. The observed $`\sqrt{\overline{RV5}}`$ is 1.05%, comparable with the daily return standard deviation of 1.20%, supporting (but not proving) the variance-scale interpretation. The exact five-minute construction and any finite-sample adjustment to BV remain to be confirmed. We therefore use $`s_{t}`$ as daily realized volatility throughout the completed models. BV provides descriptive information about continuous variation (Barndorff-Nielsen & Shephard, 2004); the positive part of RV5 minus BV is only a proxy for jump variation. Neither BV nor this proxy enters the main forecasting specifications.

**Table 1. Descriptive statistics of the supplied series.**

| **Series (display unit)** | **N** | **Mean** | **Median** | **SD** | **Min** | **Max** | **Skew** | **Kurt.** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| log_ret (%) | 4640 | 0.013 | 0.053 | 1.201 | -9.688 | 10.642 | -0.208 | 11.209 |
| RV5 (x 10,000) | 4640 | 1.096 | 0.495 | 2.483 | 0.012 | 77.477 | 11.713 | 247.786 |
| BV (x 10,000) | 4640 | 0.882 | 0.393 | 2.067 | 0.011 | 60.181 | 11.453 | 217.599 |

*Returns are in percentage points. Each displayed RV5 and BV value equals its original value multiplied by 10,000, except for the scale-free skewness and kurtosis statistics and the observation counts. Kurtosis is non-excess (normal = 3).*

![Figure 1](figures/figure-1.png)

*Figure 1. Daily SPY returns and realized volatility. The shaded interval denotes the GFC-related evaluation subsample.*

## 2.2. Exploratory evidence and model motivation

The unconditional distribution of SPY returns is negatively skewed (−0.208), with kurtosis of 11.209. The Jarque–Bera statistic is 13,060.9 (p \< 0.001), rejecting normality. At the 1% probability, the empirical return quantile is −3.455%, compared with −2.781% under a fitted normal distribution. The empirical loss magnitude is about 24.2% larger than the Gaussian estimate. The pattern reverses at 5% and 10%, demonstrating that distributional errors need not have the same direction across the lower tail. An unconditional Student-t fit has 2.55 degrees of freedom, motivating consideration of heavy tails; this value is not imposed on the conditional GARCH innovation distribution.

**Table 2. Unconditional lower-tail quantiles (%).**

| **Tail probability** | **Empirical** | **Normal** | **Student-t** |
|:---------------------|:-------------:|:----------:|:-------------:|
| 1%                   |    -3.455     |   -2.781   |    -3.563     |
| 5%                   |    -1.881     |   -1.963   |    -1.689     |
| 10%                  |    -1.289     |   -1.526   |    -1.128     |

*Full-sample fitted distributions, not one-day-ahead forecasts.*

![Figure 2](figures/figure-2.png)

*Figure 2. Return distribution and autocorrelation of returns and volatility measures.*

Returns show relatively weak linear autocorrelation (lag 1: −0.071), although the Ljung–Box test rejects zero autocorrelation. In contrast, log realized variance has autocorrelations of 0.818, 0.714, 0.581 and 0.394 at lags 1, 5, 22 and 100, respectively. The five-lag ARCH-LM statistic is 1,065.5 (p \< 0.001). This persistence motivates a GARCH benchmark and a HAR structure that aggregates information across several horizons. GPH estimates around 0.54–0.58 are consistent with long-memory-like behavior, but do not establish a stationary fractional process, particularly in the presence of regime changes.

An illustrative fixed split before and after 2010 yields out-of-sample R² of 0.705 for a daily log-RV autoregression and 0.741 for the log-RV HAR regression. This exercise forecasts next-day log realized variance, not VaR, and is distinct from the formal rolling experiment. For the final square-root-volatility features, Spearman correlations with next-day absolute returns are 0.416, 0.429 and 0.391 for daily, weekly and monthly volatility, respectively. Their corresponding VIFs are 4.83, 9.49 and 5.25. Overlap across horizons is intrinsic to HAR and may destabilize individual coefficient interpretations; predictive ablations, rather than VIF-based deletion, are used to assess the value of these inputs.

Past negative returns are associated with higher subsequent volatility: average next-day realized volatility is 0.949% following negative returns versus 0.777% otherwise, and the correlation between current returns and next-day log RV5 is −0.166. The 2008–2009 calendar period also has a daily return standard deviation of 2.153%, versus 0.933% in 2010–2018. These patterns motivate the later stress-period comparison and potential asymmetric extensions. We keep such extensions outside the primary design to focus on the role of volatility horizons. As the exploratory analysis uses the full historical sample, including the evaluation period, these results are descriptive design motivation; the experiment should not be characterized as an untouched holdout study.

## 2.3. Forecast target and established methods

For a lower-tail probability $`\alpha \in \{ 0.01,0.05,0.10\}`$, define the one-day-ahead VaR in the signed-return convention as

``` math
q_{\alpha,t + 1} = Q_{\alpha}\left( r_{t + 1} \mid \mathcal{F}_{t} \right),\quad\quad\Pr\left( r_{t + 1} \leq q_{\alpha,t + 1} \mid \mathcal{F}_{t} \right) = \alpha,\quad\quad(2)
```

where $`\mathcal{F}_{t}`$ contains only information available by the close of day $`t`$. Under a continuous conditional distribution, equality holds; in the loss-positive convention the threshold is $`- q_{\alpha,t + 1}`$. The three probabilities correspond to 99%, 95% and 90% confidence levels for a long position. All forecasts are stored against the target date, not the forecast-origin date.

### 2.3.1. Historical simulation (HS)

The nonparametric benchmark is the empirical quantile of the most recent $`W`$ observed returns:

``` math
{\widehat{q}}_{\alpha,t + 1}^{HS} = {\widehat{Q}}_{\alpha}\left( r_{t - W + 1},\ldots,r_{t} \right).\quad\quad(3)
```

This method avoids specifying an innovation distribution and is easy to implement. It weights historical scenarios equally, implicitly relying on sufficient stability of the relevant return distribution within the window. It has no explicit conditional-volatility dynamics, so a long window may adjust slowly to changing risk, while a short window provides relatively few extreme-tail observations. We use the linear-interpolated sample quantile implemented by NumPy.

### 2.3.2. GARCH(1,1) with Student-t innovations

GARCH provides a parametric benchmark that uses only past returns but explicitly models conditional heteroskedasticity (Bollerslev, 1986). We specify a constant conditional mean and a standardized Student-t innovation:

``` math
r_{t} = \mu + \varepsilon_{t},\quad\varepsilon_{t} = \sqrt{h_{t}}z_{t},\quad h_{t} = \omega + a\varepsilon_{t - 1}^{2} + bh_{t - 1},\quad\quad(4)
```

``` math
z_{t} \sim \sqrt{(\nu - 2)/\nu}\, t_{\nu},\quad\omega > 0,\quad a,b \geq 0,\quad a + b < 1,\quad\nu > 2.\quad\quad(5)
```

The scaling ensures that the innovation variance is one. Parameter $`a`$ controls sensitivity to recent squared shocks, whereas $`b`$ propagates past conditional variance. The sum $`a + b`$ reflects the persistence of the conditional variance recursion, which has geometric rather than genuine fractional-memory dynamics. The one-day-ahead quantile is obtained from

``` math
{\widehat{q}}_{\alpha,t + 1}^{GARCH} = \widehat{\mu} + \sqrt{{\widehat{h}}_{t + 1}}\sqrt{\left( \widehat{\nu} - 2 \right)/\widehat{\nu}}\, T_{\widehat{\nu}}^{- 1}(\alpha),\quad\quad(6)
```

where $`T_{\nu}^{- 1}`$ is the ordinary Student-t quantile. This specification addresses volatility clustering and heavy tails without requiring intraday inputs, but its symmetry restricts its ability to represent directional volatility responses and conditional skewness.

### 2.3.3. Heterogeneous autoregressive quantile regression (HAR-QR)

We adopt the realized-volatility QRHAR structure discussed in Meng and Taylor (2018, equations 14–16), using the daily, five-day and 22-day arithmetic means of daily realized volatility:

``` math
s_{t}^{(d)} = s_{t},\quad s_{t}^{(w)} = \frac{1}{5}\sum_{j = 0}^{4}s_{t - j},\quad s_{t}^{(m)} = \frac{1}{22}\sum_{j = 0}^{21}s_{t - j}.\quad\quad(7)
```

Taking the average of daily square roots is distinct from taking the square root of average realized variance. The former is used in every completed HAR model. The full conditional quantile specification is

``` math
{\widehat{q}}_{\alpha,t + 1} = \beta_{0}(\alpha) + \beta_{d}(\alpha)s_{t}^{(d)} + \beta_{w}(\alpha)s_{t}^{(w)} + \beta_{m}(\alpha)s_{t}^{(m)}.\quad\quad(8)
```

For each tail probability, coefficients minimize the check loss (Koenker & Bassett, 1978):

``` math
{\widehat{\beta}}_{\alpha} = \arg\min_{\beta}\sum_{j = t - W}^{t - 1}\rho_{\alpha}\left( r_{j + 1} - X_{j}^{\top}\beta \right),\quad\rho_{\alpha}(u) = u\left( \alpha - \mathbf{1}\{ u < 0\} \right).\quad\quad(9)
```

The model directly estimates return quantiles instead of forecasting volatility and then imposing an innovation distribution. Separate quantile regressions allow different tail probabilities to have different dynamics. HAR-D restricts the inputs to daily volatility; HAR-DW adds weekly volatility; HAR-QR (also denoted HAR-DWM) adds monthly volatility. Each is estimated on identical target dates and window sizes. The nested comparisons assess incremental forecast value rather than coefficient significance or causal effects.

## 2.4. Neural quantile models and historical selection

The MLP maps daily, five-day and 22-day realized volatility to the three quantiles through a 16-unit ReLU hidden layer (115 parameters). The LSTM reads a sequence of daily volatility observations ending on the forecast origin. Its selected architecture has one recurrent layer with eight units and an eight-unit ReLU layer (451 parameters). Hidden states start afresh for each sequence. All three quantiles are trained jointly. Two positive softplus gaps below the 10% output impose the ordering of the 1%, 5% and 10% forecasts. Each model minimizes the sum of the three pinball losses.

Historical selection used 274 forecast targets from 3 January 2007 to 4 February 2008. Five seeds were averaged before scoring. The score was the mean, across the three tails, of the candidate’s loss divided by the corresponding matched-HAR loss. A bounded search evaluated five depth–width combinations at two anchor lookbacks, then two learning rates at the selected anchor and four final lengths (5, 10, 22 and 44). Reusing overlapping configurations yielded 13 distinct settings and 910 block–seed fits. The protocol preferred the smallest eligible architecture and the shortest lookback within 1% of the minimum final score. L10 scored 1.00589 and L5 scored 1.01513, so L5 was frozen before formal testing. L10 and L22 were retained for sensitivity analysis. Reusing the same validation period for these choices limits what its coverage results can establish.

## 2.5. Rolling-window experiment and computational details

The completed experiment follows a fixed-length, one-step-ahead rolling protocol. The primary window contains 1,000 training targets, and sensitivity analysis uses 500, 1,500 and 2,000 targets, following the window sizes investigated by Angelidis et al. (2004). To avoid conflating sample composition and window length, all five classical specifications and all four windows are evaluated on the same 2,618 target dates from 5 February 2008 through 27 June 2018.

For target date $`t + 1`$, HS and GARCH use returns $`r_{t - W + 1},\ldots,r_{t}`$. HAR uses those same $`W`$ returns as labels, paired with feature origins $`t - W,\ldots,t - 1`$; $`X_{t}`$ is the prediction input. After the target return becomes observable, the window advances one trading observation. Data preceding the first target serve as initial estimation history, not a permanently fixed training set. The 21-observation HAR feature warm-up is not counted as a labeled training sample. The earliest full HAR window of 2,000 training pairs uses feature origins from 3 February 2000 through 1 February 2008, labels through 4 February 2008, and predicts 5 February 2008. Each later return enters the training set only after realization.

**Table 3. Forecast targets and estimation schedules.**

| **Item** | **Completed design** |
|:---|:---|
| Raw sample | 4 Jan 2000 – 27 Jun 2018 (4,640 observations) |
| Common target dates | 5 Feb 2008 – 27 Jun 2018 (2,618 forecasts) |
| Estimation windows | Classical: 500, 1,000 (primary), 1,500 and 2,000. Neural and matched HAR: 1,000. |
| Forecast and refit frequency | Daily forecasts. Classical models refit daily; neural models and matched HAR refit every 21 observations. |
| Tail probabilities | 1%, 5%, 10% |
| GFC-related stress | 5 Feb 2008 – 31 Dec 2009 (482 targets) |
| Post-GFC | 4 Jan 2010 – 27 Jun 2018 (2,136 observed targets) |

For numerical conditioning, returns and HAR volatility features are multiplied by 100 during estimation and predictions are returned to decimal units. GARCH parameters are estimated by maximum likelihood using a custom standardized Student-t likelihood and analytic gradients, optimized by L-BFGS-B. The initial variance is a window-local, exponentially weighted backcast of the earliest 75 or fewer demeaned returns, with decay 0.94. The persistence parameter is bounded above by 0.9999; the degrees of freedom lie in \[2.05, 200\]. Warm starts from the previous fit improve efficiency, with periodic alternative starts and explicit retries. There is no forecast imputation for failed fits. The implementation has not yet been compared directly against the `arch` library.

HAR coefficients are estimated by a warm-started vertex algorithm with a linear-programming fallback and periodic objective checks. Because separate regressions may generate unordered quantiles, the three predicted values on each target date are sorted into ascending order. Raw forecasts are retained for diagnosis. All classical predictions are finite and date-aligned. The saved verification log reports 252 independent QR linear-programming spot checks and 28 GARCH likelihood/gradient checks. For this manuscript, all 157,080 saved quantile predictions have been checked for date alignment and ordering, and the 180 model–window–probability–period evaluation rows have been recalculated from the saved forecasts using the integrated evaluation code.

For each neural block, the first 900 of the preceding 1,000 labels were used for fitting and the latest 100 for early stopping. Adam used a learning rate of 0.001 and batches of 32. Training allowed 100 epochs, patience of 10 and a minimum loss improvement of 0.0001 in percentage-return units. Each seed was refitted from initialization for its selected epoch count on all 1,000 labels. Scaling used only the corresponding training inputs. Weights and scalers stayed fixed within each block, while daily inputs advanced to the trading observation immediately preceding the target. The five predictions (seeds 42, 123, 2026, 3407 and 8888) were averaged at each quantile. There were 125 blocks, including a final 14-day block. The matched linear HAR was refitted on the same 1,000 labels every 21 observations.

## 2.6. Forecast evaluation

Three complementary criteria are used: quantile loss, unconditional coverage and conditional coverage. Let $`I_{t} = \mathbf{1}\{ r_{t} < {\widehat{q}}_{\alpha,t}\}`$ be the strict violation indicator, $`N`$ the number of evaluation dates and $`x = \sum I_{t}`$ the observed number of violations. The expected count is $`N\alpha`$, and the failure rate is $`\widehat{p} = x/N`$.

**Quantile loss.** The average pinball loss measures the accuracy of the forecast at each tail probability. Its expected value is minimized by the true conditional quantile:

``` math
{\overline{L}}_{\alpha} = \frac{1}{N}\sum_{t = 1}^{N}\rho_{\alpha}\left( r_{t} - {\widehat{q}}_{\alpha,t} \right).\quad\quad(10)
```

Relative loss reduction against HS is $`1 - {\overline{L}}_{model}/{\overline{L}}_{HS}`$. A positive value means a smaller observed average loss; it is not a significance test.

**Unconditional coverage (UC).** Following Kupiec (1995), the likelihood-ratio test assesses $`H_{0}:p = \alpha`$ versus $`p \neq \alpha`$. With Bernoulli log likelihood $`\ell(p) = (N - x)\log(1 - p) + x\log p`$, the statistic is

``` math
LR_{UC} = 2\left\lbrack \ell\left( \widehat{p} \right) - \ell(\alpha) \right\rbrack\ \overset{a}{\sim}\ \chi_{1}^{2}.\quad\quad(11)
```

**Conditional coverage (CC).** Following Christoffersen (1998), we test the joint null of correct coverage and independence against a first-order Markov alternative. Let $`n_{ij}`$ count transitions from violation state $`i`$ to $`j`$, and $`{\widehat{\pi}}_{i1} = n_{i1}/\left( n_{i0} + n_{i1} \right)`$. The likelihood-ratio statistic compares the unrestricted transition log likelihood $`\ell_{M}`$ with the null log likelihood $`\ell_{0}`$ assigning probability $`\alpha`$ to each next-state violation:

``` math
LR_{CC} = 2\left( \ell_{M} - \ell_{0} \right)\ \overset{a}{\sim}\ \chi_{2}^{2}.\quad\quad(12)
```

Both likelihoods in equation (12) use the same $`N - 1`$ transitions, so the UC component of CC differs slightly from the full-$`N`$ standalone UC statistic. IND is retained internally to help interpret CC rejection. Tests use a 5% significance level; failure to reject is not proof of adequate conditional quantiles, especially at 1%, where only 26.18 violations are expected in the full OOS period. The analysis does not include DM, DQ or model-confidence-set inference. Unlike Meng and Taylor (2018), which use a binomial test and DQ, our coverage measures are the two likelihood-ratio tests above.

# 3. Empirical results and discussion

## 3.1. Classical forecast accuracy and coverage

Table 4 reports the completed classical models for the primary window. Lower loss indicates better observed quantile accuracy. Coverage p-values below 0.05 indicate rejection of the corresponding null; the p-values themselves are not a ranking criterion. At all three probabilities, every conditional model achieves lower loss than HS, which is rejected by CC at each probability.

**Table 4. One-day-ahead VaR forecasting performance, W = 1,000.**

| **α** | **Model** | **Hits / expected** | **Exception rate** | **Loss x 10,000** | **UC p** | **CC p** |
|:---|:---|:--:|:--:|:--:|:--:|:--:|
| 1% | HS | 38 / 26.18 | 1.45% | 5.758 | 0.0296 \* | \<0.0001 \* |
| 1% | GARCH-t | 41 / 26.18 | 1.57% | 3.564 | 0.0072 \* | 0.0103 \* |
| 1% | HAR-D | 30 / 26.18 | 1.15% | 3.682 | 0.4634 | 0.5496 |
| 1% | HAR-DW | 32 / 26.18 | 1.22% | 3.473 | 0.2693 | 0.3852 |
| 1% | HAR-QR | 34 / 26.18 | 1.30% | **3.444** | 0.1420 | 0.0114 \* |
| 5% | HS | 135 / 130.90 | 5.16% | 16.409 | 0.7145 | 0.0023 \* |
| 5% | GARCH-t | 170 / 130.90 | 6.49% | 12.838 | 0.0008 \* | 0.0037 \* |
| 5% | HAR-D | 129 / 130.90 | 4.93% | 12.526 | 0.8644 | 0.9594 |
| 5% | HAR-DW | 130 / 130.90 | 4.97% | **12.264** | 0.9356 | 0.5855 |
| 5% | HAR-QR | 127 / 130.90 | 4.85% | 12.354 | 0.7253 | 0.4673 |
| 10% | HS | 244 / 261.80 | 9.32% | 24.125 | 0.2413 | \<0.0001 \* |
| 10% | GARCH-t | 300 / 261.80 | 11.46% | 20.589 | 0.0148 \* | 0.0108 \* |
| 10% | HAR-D | 265 / 261.80 | 10.12% | 20.408 | 0.8352 | 0.3197 |
| 10% | HAR-DW | 266 / 261.80 | 10.16% | **20.287** | 0.7849 | 0.5542 |
| 10% | HAR-QR | 267 / 261.80 | 10.20% | 20.328 | 0.7355 | 0.6394 |

N = 2,618. Bold marks the smallest mean pinball loss among the five daily models at each tail. An asterisk (\*) marks rejection of the indicated coverage null at 5%. HAR-QR uses daily, weekly and monthly volatility.

Among the daily classical fits, HAR-QR attains the smallest 1% loss (0.0003444 in return units), a 40.19% reduction relative to HS. However, its CC p-value of 0.0114 indicates rejection despite nonrejection of UC. HAR-DW records the next-lowest loss and neither coverage null is rejected. At 5% and 10%, HAR-DW attains the lowest loss (12.264 and 20.287 in the displayed units) and neither UC nor CC is rejected. Across all three probabilities, HAR-D and HAR-DW show satisfactory observed coverage in the limited sense of nonrejection.

GARCH-t reduces HS loss by 38.10%, 21.76% and 14.66% at 1%, 5% and 10%, respectively. Its violation rates (1.57%, 6.49%, 11.46%) nevertheless exceed their nominal levels, and both UC and CC are rejected for all three probabilities. Symmetric conditional variance dynamics and symmetric innovations may contribute to the undercoverage; this explanation is plausible in light of the exploratory asymmetry, but is not separately identified by the present experiment. In particular, HS and GARCH differ in distributional assumptions as well as volatility dynamics.

![Figure 3](figures/figure-3.png)

*Figure 3. One-day-ahead VaR forecasts during the GFC-related stress subsample, W = 1,000. All three panels use the same realized returns. Companion plots show the full 2,618 target dates at [1%](../02_classical_models/results/figures/var_W1000_01.png), [5%](../02_classical_models/results/figures/var_W1000_05.png) and [10%](../02_classical_models/results/figures/var_W1000_10.png).*

## 3.2. Incremental value of heterogeneous volatility

The nested HAR models provide a more targeted comparison of the information structure. Table 5 reports the percentage reduction in mean loss from adding weekly volatility to the daily model, and from subsequently adding monthly volatility to HAR-DW. A positive number indicates improvement. Weekly volatility reduces loss at all twelve window–probability combinations. Its gain is typically larger for the 1% quantile, suggesting that recent multi-day information may be particularly useful for deep-tail forecasts in this sample. The monthly contribution is mixed: at 5%, adding monthly volatility worsens average loss for every window, while at 1% it improves loss for three of four windows. More historical information therefore does not invariably improve forecasting accuracy.

**Table 5. Incremental loss reduction (%) from additional horizons.**

| **W** | **Weekly: 1%** | **Weekly: 5%** | **Weekly: 10%** | **Monthly: 1%** | **Monthly: 5%** | **Monthly: 10%** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| 500 | +4.82 | +2.73 | +0.85 | +0.25 | -0.38 | -0.68 |
| 1000 | +5.66 | +2.09 | +0.59 | +0.84 | -0.74 | -0.20 |
| 1500 | +3.31 | +2.66 | +0.76 | +1.69 | -0.42 | +0.15 |
| 2000 | +4.55 | +2.66 | +0.52 | -1.54 | -0.44 | +0.10 |

*Each percentage is calculated relative to the immediately preceding nested specification. No between-model significance test is applied.*

The results also illustrate why accuracy and calibration should be considered jointly. At W = 1,000, the full HAR model attains a smaller 1% loss than HAR-DW, but CC is rejected. The raw crossing counts for HAR-D, HAR-DW and HAR-QR are 0, 3 and 7 out of 2,618 dates, respectively; sorting removes all crossings. The chosen correction is a discrete rearrangement of three predicted quantiles, rather than a constraint imposed during estimation.

## 3.3. Rolling-window length and market conditions

To examine the adaptability–estimation stability trade-off, we retain the full 2,618-day sample for all window lengths and split it into two fixed calendar periods for descriptive comparisons. The first covers 482 targets in the GFC-related stress period and the second covers 2,136 targets after 2009. The latter includes subsequent stress events and should not be interpreted as uniformly tranquil. Table 6 reports the full-sample quantile losses for the five classical specifications. The ranking of windows is not monotonic.

**Table 6. Mean pinball loss x 10,000 by estimation-window length.**

| **Model** | **Window** | **1%** | **5%** | **10%** |
|:----------|:----------:|:------:|:------:|:-------:|
| HS        |    500     | 5.334  | 15.593 | 23.446  |
| HS        |    1000    | 5.758  | 16.409 | 24.125  |
| HS        |    1500    | 6.204  | 16.823 | 24.305  |
| HS        |    2000    | 6.157  | 16.300 | 23.689  |
| GARCH-t   |    500     | 3.580  | 12.929 | 20.770  |
| GARCH-t   |    1000    | 3.564  | 12.838 | 20.589  |
| GARCH-t   |    1500    | 3.624  | 12.885 | 20.628  |
| GARCH-t   |    2000    | 3.636  | 12.866 | 20.573  |
| HAR-D     |    500     | 3.822  | 12.720 | 20.505  |
| HAR-D     |    1000    | 3.682  | 12.526 | 20.408  |
| HAR-D     |    1500    | 3.665  | 12.566 | 20.368  |
| HAR-D     |    2000    | 3.592  | 12.493 | 20.241  |
| HAR-DW    |    500     | 3.637  | 12.373 | 20.330  |
| HAR-DW    |    1000    | 3.473  | 12.264 | 20.287  |
| HAR-DW    |    1500    | 3.544  | 12.231 | 20.213  |
| HAR-DW    |    2000    | 3.429  | 12.161 | 20.136  |
| HAR-QR    |    500     | 3.628  | 12.421 | 20.469  |
| HAR-QR    |    1000    | 3.444  | 12.354 | 20.328  |
| HAR-QR    |    1500    | 3.484  | 12.283 | 20.183  |
| HAR-QR    |    2000    | 3.481  | 12.214 | 20.115  |

![Figure 4](figures/figure-4.png)

*Figure 4. Sensitivity of 1% quantile loss to window length and evaluation period. Separate y-axis scales are used across models.*

**Table 7. Lowest-loss window for three selected classical models.**

| **Model** | **α** | **GFC stress** | **Post-GFC** | **Full OOS** |
|:----------|:-----:|:--------------:|:------------:|:------------:|
| HS        |  1%   |      500       |     1000     |     500      |
| HS        |  5%   |      500       |     500      |     500      |
| HS        |  10%  |      500       |     1000     |     500      |
| GARCH-t   |  1%   |      500       |     1000     |     1000     |
| GARCH-t   |  5%   |      2000      |     1000     |     1000     |
| GARCH-t   |  10%  |      2000      |     1000     |     2000     |
| HAR-QR    |  1%   |      2000      |     1000     |     1000     |
| HAR-QR    |  5%   |      500       |     2000     |     2000     |
| HAR-QR    |  10%  |      2000      |     1500     |     2000     |

*Descriptive ex-post minima, not a deployable window-selection rule.*

HS favors the 500-observation window during the stress period at all probabilities, while GARCH-t favors 2,000 observations at 5% and 10% in that period. After 2009, GARCH-t favors 1,000 observations at each probability. The full HAR model also shows changes in its preferred window across periods. Shorter windows may provide greater responsiveness; longer windows supply more observations for parameter and tail estimation. The results do not support a universal rule that the optimal window should always be shorter during crises. Market conditions, model specification and the tail probability all appear relevant. These are descriptive contrasts rather than formal evidence of a causal regime effect. In the stress subsample, only 4.82 violations are expected at 1%, so inferential conclusions about extreme-tail coverage are particularly weak.

The GARCH parameter records also indicate high persistence: the median $`a + b`$ for W = 1,000 is 0.9885, with 917 of the 2,618 fits at or numerically very close to the imposed 0.9999 upper bound. The median fitted Student-t degrees of freedom is 5.89, compared with 2.55 for the unconditional return fit. This is consistent with conditioning on time-varying volatility absorbing some tail variation, while leaving heavy-tailed innovations. The frequent boundary estimates warrant caution about model specification and constraints.

## 3.4. Neural-model comparison

Matching refit frequency matters because a daily linear fit can respond more quickly to parameter changes. Table 8 compares the networks with HAR-DWM-21d over the full sample. The MLP has higher observed loss at all three tails despite using the same three features as HAR. Its loss penalty narrows from 8.92% at 1% to 0.34% at 10%. For the main LSTM, the penalties are 19.76%, 7.06% and 4.36%. The ten-day LSTM slightly improves on the five-day LSTM at 5% and 10%, at the cost of a higher 1% loss. These differences are descriptive; the test outcomes were not used to revisit the selected lookback.

**Table 8. Mean pinball loss x 10,000 and exception counts over 2,618 forecast dates.**

| **Model** | **Loss 1%** | **Loss 5%** | **Loss 10%** | **Hits 1%** | **Hits 5%** | **Hits 10%** |
|----|----|----|----|----|----|----|
| Matched HAR | 3.444 | 12.416 | 20.320 | 34 | 127 | 269 |
| MLP | 3.751 | 12.523 | 20.388 | 27 | 126 | 272 |
| LSTM L5 | 4.124 | 13.292 | 21.206 | 30 | 129 | 269 |
| LSTM L10 | 4.203 | 13.232 | 21.093 | 31 | 131 | 273 |
| LSTM L22 | 4.191 | 13.351 | 21.184 | 32 | 132 | 269 |

Nominal counts are 26.18, 130.90 and 261.80. Appendix Table A1 reports the exception rates and both coverage tests for all fifteen comparisons. At all three probabilities the main LSTM’s full-period unconditional and joint conditional coverage p-values exceed 0.05. Its standalone 1% independence test gives p = 0.0445; the corresponding MLP p-value is 0.0307. The tests address different hypotheses and can give different decisions. At 1% the matched HAR records 34 exceptions and rejects conditional coverage (p = 0.0114) despite its low loss.

**Table 9. Main LSTM coverage during crisis-related stress (482 days) and after 2009 (2,136 days).**

| **Period** | **Tail** | **Expected** | **Hits** | **Rate** | **UC p** | **CC p** |
|------------|----------|--------------|----------|----------|----------|----------|
| Crisis     | 1%       | 4.82         | 14       | 2.90%    | 0.0006   | 0.0055   |
| Crisis     | 5%       | 24.10        | 36       | 7.47%    | 0.0201   | 0.0680   |
| Crisis     | 10%      | 48.20        | 67       | 13.90%   | 0.0067   | 0.0250   |
| Post-2009  | 1%       | 21.36        | 16       | 0.75%    | 0.2226   | 0.0089   |
| Post-2009  | 5%       | 106.80       | 93       | 4.35%    | 0.1616   | 0.2406   |
| Post-2009  | 10%      | 213.60       | 202      | 9.46%    | 0.3989   | 0.3443   |

![Figure 5](figures/figure-5.png)

*Figure 5. One-day-ahead 1% return quantiles during the pre-specified crisis period. Dots mark the 14 returns below the LSTM L5 forecast.*

During the crisis-related period, the main LSTM produces 14 deep-tail exceptions against 4.82 expected at 1%, compared with six for matched HAR and eight for the MLP. It also produces 67 against 48.2 expected at 10%. The MLP has 63 exceptions at 10% (CC p = 0.0025). After 2009, the main LSTM has only 16 exceptions at 1%, yet conditional coverage is rejected (p = 0.0089). Pooling these periods brings the aggregate count close to nominal. The small expected crisis count warrants caution with asymptotic p-values.

At 1%, the full HAR with 21-observation refits has the lowest mean loss across Tables 4 and 8. Before the three-decimal table rounding, the losses multiplied by 10,000 are 3.44402382 for the matched HAR and 3.44411662 for the daily full HAR, a difference of 0.00009280. Their 1% conditional coverage p-values both equal 0.0114 to four decimals. Daily HAR-DW has the lowest 1% loss among models for which neither coverage null is rejected at 5%. It also has the lowest 5% and 10% losses overall. These rankings are descriptive. All four neural specifications have higher mean loss than their frequency-matched HAR comparator at each tail.

# 4. Conclusion and potential improvements

The completed classical-model experiment indicates that incorporating dynamic volatility information is useful for one-day-ahead SPY VaR estimation. Under the primary rolling specification, GARCH-t and HAR-based quantile regression improve the observed quantile loss relative to historical simulation. However, GARCH-t underestimates risk at each of the three probabilities, demonstrating that a lower forecast loss does not necessarily imply satisfactory coverage.

The HAR ablations provide a more specific finding: adding weekly realized volatility lowers observed mean loss across all examined probabilities and windows, whereas adding monthly volatility produces mixed effects. At W = 1,000, the daily and 21-observation full HAR fits are almost tied on 1% loss. The 21-observation fit is slightly lower and both reject conditional coverage. Daily HAR-DW has the lowest 5% and 10% losses. Neither coverage test rejects HAR-DW at any of the three tails. The preferred information structure thus varies with the evaluation objective. Likewise, the most successful window varies across models, probabilities and evaluation periods, indicating an adaptability–estimation stability trade-off rather than a single universally optimal estimation horizon.

On the same 21-observation refit schedule as the full HAR, the MLP increases mean loss by 8.92%, 0.87% and 0.34% at the 1%, 5% and 10% tails. For the selected five-observation LSTM the corresponding penalties are 19.76%, 7.06% and 4.36%. Its 30 full-period 1% exceptions include 14 in the 482 crisis-period targets, against 4.82 expected there.

Several limitations guide future work. The sample comprises one asset and ends in June 2018, so the findings cannot be generalized to other markets or later shocks such as the COVID-19 period. The supplied realized measure’s precise units and overnight treatment remain unconfirmed. Full-sample exploration informed the design, and the reported out-of-sample losses are rolling forecast estimates rather than results from an untouched final holdout. The short stress subsample and the scarcity of 1% violations reduce the reliability of asymptotic coverage tests; the comparison of model losses is descriptive, not a demonstration of statistical superiority. The custom GARCH implementation has numerical checks but requires independent package-level cross-validation, particularly in view of frequent near-boundary estimates.

A useful extension would test whether asymmetric volatility dynamics or separate continuous and jump measures address the concentration of extreme exceptions. Other assets and later shocks would test portability. Full independent retraining on a second machine also remains open. Of the 2,500 formal block–seed fits, 938 were supplied in the archive and a documented local continuation produced the remaining 1,562. Independent reference forecasts exist for 60 archived fits: all 3,360 matched quantile decisions agree on exceptions, while the largest forecast difference is 14.16 basis points. On the present SPY sample, the strongest empirical case is for a parsimonious multiscale volatility model. Its tail calibration still requires separate scrutiny.

# References

Angelidis, T., Benos, A., & Degiannakis, S. (2004). The use of GARCH models in VaR estimation. *Statistical Methodology, 1*(1–2), 105–128.

Barndorff-Nielsen, O. E., & Shephard, N. (2004). Power and bipower variation with stochastic volatility and jumps. *Journal of Financial Econometrics, 2*(1), 1–37.

Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics, 31*(3), 307–327.

Christoffersen, P. F. (1998). Evaluating interval forecasts. *International Economic Review, 39*(4), 841–862.

Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics, 7*(2), 174–196. https://doi.org/10.1093/jjfinec/nbp001

Koenker, R., & Bassett, G. (1978). Regression quantiles. *Econometrica, 46*(1), 33–50.

Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives, 3*(2), 73–84.

Meng, X., & Taylor, J. W. (2018). An approximate long-memory range-based approach for value at risk estimation. *International Journal of Forecasting, 34*(3), 377–388. https://doi.org/10.1016/j.ijforecast.2017.11.007

Reproducibility note. The repository archives exploration outputs, all four classical windows, historical validation and tuning, daily forecasts by seed, block training records, and the formal backtests. The five-seed means, exception counts, pinball losses and coverage tests were independently reconstructed from daily forecasts. The formal backtest has 72 rows covering eight models, three tails and three periods. The two additional daily HAR ablations appear in the classical backtests. Tables 4–7 use the daily classical fits. Tables 8–9 and A1 use the frozen 1,000-day neural design and its frequency-matched comparator. Code and data accompany this report in the [project repository](https://github.com/Daphne-1747/BSSQ).

# Appendix A. Full-period coverage for the matched comparison

The matched HAR and the four neural specifications issue daily forecasts using parameters refitted every 21 observations. All rows use the same 2,618 target dates from 5 February 2008 through 27 June 2018 and the same 1,000-observation estimation window. An exception occurs when the realized return falls below the forecast quantile.

**Table A1. Exception counts, rates and coverage tests by model and tail.**

| **Model** | **Tail** | **Expected** | **Exceptions** | **Rate** | **UC p** | **CC p** |
|---|---:|---:|---:|---:|---:|---:|
| Matched HAR | 1% | 26.18 | 34 | 1.30% | 0.1420 | **0.0114** |
| Matched HAR | 5% | 130.90 | 127 | 4.85% | 0.7253 | 0.6765 |
| Matched HAR | 10% | 261.80 | 269 | 10.28% | 0.6404 | 0.5645 |
| MLP | 1% | 26.18 | 27 | 1.03% | 0.8727 | 0.0955 |
| MLP | 5% | 130.90 | 126 | 4.81% | 0.6585 | 0.7993 |
| MLP | 10% | 261.80 | 272 | 10.39% | 0.5088 | 0.4481 |
| LSTM L5 | 1% | 26.18 | 30 | 1.15% | 0.4634 | 0.1144 |
| LSTM L5 | 5% | 130.90 | 129 | 4.93% | 0.8644 | 0.3454 |
| LSTM L5 | 10% | 261.80 | 269 | 10.28% | 0.6404 | 0.7089 |
| LSTM L10 | 1% | 26.18 | 31 | 1.18% | 0.3576 | 0.1032 |
| LSTM L10 | 5% | 130.90 | 131 | 5.00% | 0.9928 | 0.2337 |
| LSTM L10 | 10% | 261.80 | 273 | 10.43% | 0.4684 | 0.6052 |
| LSTM L22 | 1% | 26.18 | 32 | 1.22% | 0.2693 | 0.1089 |
| LSTM L22 | 5% | 130.90 | 132 | 5.04% | 0.9215 | 0.1339 |
| LSTM L22 | 10% | 261.80 | 269 | 10.28% | 0.6404 | 0.7089 |

Bold marks a p-value below 0.05. The Kupiec UC null specifies the nominal exception probability. The Christoffersen CC null additionally requires independence of exceptions against a first-order Markov alternative. The tests use the full sequence of dated indicators for each row, with N observations for UC and N − 1 consecutive transitions for CC.

Only the 1% matched HAR rejects a coverage null in this full-period comparison. Table 9 shows why the full-period result for the LSTM L5 warrants care. In the stress period both its UC and CC tests reject at 1%, and after 2009 its 1% CC test still rejects.
