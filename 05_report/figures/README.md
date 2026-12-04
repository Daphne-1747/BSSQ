# Report figures and their inputs

The manuscript uses `figure-1.png` through `figure-5.png` in this directory. From the project root, generate them directly from the observations and saved daily forecasts:

```console
python 05_report/code/make_report_figures.py
```

For a separate copy, append `--out <directory>`. The script finds its input files relative to its own location. A second run from another working directory reproduced all five distributed files byte for byte on the tested installation (Matplotlib 3.8.4, NumPy 1.26.4, pandas 2.2.3, SciPy 1.13.1). Matplotlib versions, fonts and rendering libraries can change PNG bytes.

| Figure | Inputs and calculation | Check against the observations or archived results |
| --- | --- | --- |
| 1. Returns and daily realized volatility | Use `data/spy_data.csv`. Both panels use the original dates. Plot `100 × log_ret` and `100 × sqrt(rv5)`. Shade the crisis evaluation dates from 2008-02-05 through 2009-12-31. | Both curves contain 4,640 observations spanning 2000-01-04 through 2018-06-27. Returns range from −9.68836% to 10.64203%. Daily realized volatility ranges from 0.11037% to 8.80212%. |
| 2. Distribution and persistence | Use the same source. Compare the sorted percent returns with normal quantiles at probabilities `(i − 0.5)/n` for ranks 1 through n, using the sample mean and sample standard deviation. Compute the autocorrelation of `log_ret`, `log(rv5)` and `abs(log_ret)` at lags 1–100 by dividing the centered lagged cross-product by the full centered sum of squares. | Independently checked all 4,640 Q–Q points and 300 autocorrelations to absolute tolerance 10⁻¹². The redraw fixes the midpoint plotting position explicitly. The historical bitmap does not distinguish nearby Q–Q conventions. |
| 3. Crisis-period classical quantiles | Read `02_classical_models/results/W1000/forecasts_W1000.csv` using both header rows. Plot the HS, GARCH-t and HAR-QR columns at 1%, 5% and 10%. Align `log_ret` by target date and multiply all series by 100. | The same 482 realized returns appear in each panel. In tail order, strict exceptions number 25/68/101 for HS, 9/36/64 for GARCH-t, and 6/27/53 for HAR-QR. |
| 4. Window sensitivity at 1% | Use the same classical forecast filename pattern for W = 500, 1,000, 1,500 and 2,000. With forecast error `u = log_ret − q`, compute `mean(max(0.01u, −0.99u)) × 10,000` for each model, window and period. Each panel has its own vertical scale. | For 2,618 full-period observations, 482 crisis observations and 2,136 post-2009 observations, the 36 plotted values agree with `02_classical_models/results/all_results.csv` to within 9.94 × 10⁻¹⁷ in unscaled loss. |
| 5. Crisis-period neural and matched HAR quantiles | Use `04_overall_evaluation/results/formal/combined_forecasts_W1000.csv` with columns (HAR-DWM-21d, 0.01) and (LSTM-QR, 0.01). Use the same observed returns and crisis dates as Figure 3. Mark a day when the realized return is strictly below the LSTM forecast. | The LSTM has 14 exceptions and matched HAR has six. Reusing the original local manuscript plotting code and the canonical inputs reproduced the archived PNG byte for byte. |

## Original images

Figures 1–4 in the manuscript use newly implemented plotting code. Their archival counterparts in `original/` preserve the four original PNGs from `archive/v1.1.0:05-report/`. They also match the four embedded images in the source Word draft byte for byte. Their SHA-256 hashes are listed below for direct comparison. Figure 5 retains its original appearance and its distributed file already has the archival hash.

| Figure | SHA-256 of archived PNG |
| --- | --- |
| 1 | `b5942494abb9363afc16863364c78035f62c534b3484821f0c44d793fb79118d` |
| 2 | `62dc805f1df5799f399c5681ce4b6bdf2ba698183dd577013971d04962986b88` |
| 3 | `40890caa869799c449d98f067c4f50d6b697335e2c8d654fdf0056a5799dbaef` |
| 4 | `209d2c7f4c92d87551c3b34161649470b44929ca299f327a68f5fd2102a37eb2` |
| 5 | `9976ba2f1dd7da1d365e0af12323c5f0d1662530653638dfd7c581b4ea944eed` |
