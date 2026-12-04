# SPY neural VaR: completed limited hyperparameter selection

This archive preserves the original Lookback validation and adds the limited sequential architecture/LR selection on the identical 274 target dates (2007-01-03–2008-02-04). No formal neural OOS forecasts were fitted or scored. The original `README.md` and `04_neural_forecasting.py` are archived for reproducibility; use `04b_neural_forecasting.py` for the final protocol.

## Reproduce

From the extracted directory with Python and dependencies in `requirements.txt` installed:

```bash
python 03b_hyperparameter_selection.py --stage all --workers 4
python 04b_neural_forecasting.py --dry-run
# Only when ready to begin the formal OOS experiment:
python 04b_neural_forecasting.py --workers 4
```

The tuning script reuses exact archived configurations and verifies data/code hashes and dates. The `run_batch.py` helper can complete bounded batches of architecture jobs (`--limit 12`) or LR jobs (`--lr --limit 12` after the architecture selection file exists). Formal forecasts are resumable by block and seed. Use a new output directory if the manifest changes. The formal dry run validates dates, configurations and the archived classical prediction file but does not estimate or score OOS predictions. The formal worker was also smoke-tested on one historical MLP block, not the formal test period. The full formal integration remains unexecuted.

## Actual selection

- Architecture: five combinations of depth and width, each tested at L=10 and 22, with 14 blocks and five seeds. 700 block-seed tasks (140 reused, 560 new). Minimum ensemble relative pinball score 1.00310129 (L=10, single layer, 16 hidden units); original single-layer eight-unit model 1.00589000 is within the pre-specified 1% tolerance and has fewer parameters (451 vs 1379).
- Learning rate: 0.001 versus 0.0003 at L=10 and selected architecture. Scores 1.00589000 and 1.01290642. Retain 0.001. At 0.0003, five of 70 early-stopping runs reach the 100-epoch cap (none selects epoch 100; max selected epoch 99); comparisons are conditional on the common training budget.
- Final lookback: same architecture and LR as original, so all four existing configurations are reused. L=10 minimum score 1.00589000; L=5 score 1.01512706 is within 1% (0.918%). Select L=5. The formal L=10 and L=22 controls remain fixed. L=44 remains a historical-validation candidate only.
- Total across stages: 13 distinct configurations, 910 block-seed tasks (280 archived and 630 newly trained), 17,810 single-seed daily vectors; each task comprises early stopping and full-window refit. All 910 records checked for correct dates, scaler, finite ordered predictions and training curves. Additional historical MLP smoke test is excluded from these counts.

## Files

- `tuning/architecture.csv`, `learning_rate.csv`, `final_lookback.csv`: full historical validation tables, quantile losses in raw return units.
- `tuning/frozen_selection.json`: final configuration and selection rationale.
- `tuning/audit.json`: verification counts and status.
- `tuning/completed/`: per-configuration predictions, seed scores, training curves and fit records.
- `tuning/blocks/`, `validation/blocks/`: original and newly completed raw fit records.
- `formal_dry_run.json`: formal manifest, 125 blocks, 4 neural specifications, 5 seeds = 2500 block-seed tasks, each including early stopping and full-window refit.
- `classical_forecasts_W1000.csv`: previously saved classical predictions; only dates, columns and finiteness checked in dry run. The matched HAR-DWM-21d is generated in the formal script on the same blocks.

## Manuscript interpretation

Historical rolling validation was used to select model specifications rather than to establish their out-of-sample risk forecasting performance. Candidate architectures were compared at lookbacks of 10 and 22 trading days, followed by a restricted learning-rate comparison and a final confirmation of input length. The selection favored a more parsimonious architecture if its normalized quantile loss was within 1% of the minimum. The resulting single-layer LSTM with eight hidden units and a learning rate of 0.001 retained the original five-day lookback under the same parsimony rule. These results are conditional on the selected search space, historical dates and optimization budget; they do not demonstrate statistical superiority or identify globally optimal hyperparameters. Repeated use of the same 274-day validation period may induce selection noise. The formal rolling OOS period (2008-02-05 to 2018-06-27, 2618 observations) is reserved for final neural-model performance evaluation. In particular, validation results do not establish robustness during the global financial crisis. Coverage tests in the 1% tail and crisis subsample should be interpreted cautiously given limited exceptions. The earlier full-sample EDA and classical forecast analysis mean this is a chronological rolling OOS evaluation rather than a completely untouched holdout.
