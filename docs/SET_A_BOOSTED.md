# Set A Boosted Models

`train-boosted` tunes and fits CatBoost, LightGBM, and XGBoost on the schedule-only Set A for all three tasks, with the same data, eligibility rules, search budget, and seed for every family. It reads only `train` and `validation`. The 2023 holdout is never used and the manifest records `holdout_used: false`.

## Run

Build the [features](SET_A_SCHEDULE.md), the [labels](SET_A_LABELS.md), and the [baselines](SET_A_BASELINES.md) first. Use a new output directory for each run.

```sh
python -m flight_delay_prediction train-boosted \
  --features data/processed/set-a-v1 \
  --labels data/processed/set-a-v2-labels \
  --baselines artifacts/baselines-set-a-v1 \
  --output artifacts/boosted-set-a-v1 \
  --trials 12 --tune-rows 300000 --seed 42
```

The full run takes about 12 minutes on a 10-core laptop.

| Output | Contents |
| --- | --- |
| `metrics.json` | Run manifest: commit, library versions, seed, tuning budget, chosen parameters, every trial score, fit times, and metrics by window for each family and for the baselines on the same flights |
| `validation_predictions_<task>.parquet` | `flight_id`, `service_date`, the observed target, and one prediction column per family for each eligible 2022 flight. Later calibration and threshold selection read these |

## Protocol

- **Fit:** 2019–2021 training rows, natural class prevalence, no class weights.
- **Tuning:** Optuna TPE with 12 trials per family and task. Each trial fits on a seeded random sample of 300,000 training rows and is scored on January–June 2022 by AP (classifiers) or MAE (regression). The best settings are refit on all eligible training rows.
- **Search spaces:** The same five controls for every family: learning rate, number of rounds, L2 penalty, and two tree-size controls (depth and leaf weight for XGBoost, depth for CatBoost, leaves and minimum leaf size for LightGBM).
- **Objectives:** Log loss for classifiers and squared error for regression, with predictions clipped at zero.
- **Inputs:** The six allowlisted Set A columns. Carrier, origin, and destination are categorical with levels fixed on the training rows. Unseen levels are treated as missing, or as a reserved level in CatBoost. HHMM is converted to minutes after midnight.
- **Windows:** January–June 2022 chose the settings. July–December 2022 played no part in the choice and is the fair comparison. July–September and October–December remain reserved for calibration and thresholds.

## Results on July–December 2022

Models fit on 2019–2021. Higher is better for AP and ROC-AUC. Lower is better for Brier and MAE.

| Cancellation (2.16% positive, 349,591 flights) | AP | ROC-AUC | Brier |
| --- | ---: | ---: | ---: |
| Prevalence | 0.0216 | 0.500 | 0.0212 |
| Logistic regression | 0.0327 | 0.628 | 0.0211 |
| CatBoost | 0.0335 | 0.638 | 0.0211 |
| LightGBM | 0.0328 | 0.629 | 0.0211 |
| XGBoost | 0.0327 | 0.630 | 0.0211 |

| Delay ≥ 15 min (20.90% positive, 342,046 flights) | AP | ROC-AUC | Brier |
| --- | ---: | ---: | ---: |
| Prevalence | 0.2090 | 0.500 | 0.1679 |
| Logistic regression | 0.3323 | 0.662 | 0.1591 |
| CatBoost | 0.3528 | 0.673 | 0.1575 |
| LightGBM | 0.3481 | 0.671 | 0.1575 |
| XGBoost | 0.3471 | 0.670 | 0.1576 |

| Delay minutes (342,046 flights) | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Training median (0 min) | 15.05 | 52.73 | -0.089 |
| OLS | 19.20 | 50.34 | 0.008 |
| CatBoost | 19.06 | 50.23 | 0.012 |
| LightGBM | 19.10 | 50.25 | 0.011 |
| XGBoost | 19.10 | 50.26 | 0.011 |

## Reading the results

- **Delay classification:** All three boosted models beat logistic regression by about 0.015–0.020 AP, and CatBoost is best. The gain from schedule features alone is real but modest.
- **Cancellation:** The four models are within about 0.001 AP of each other, which is below what this single split can resolve. Cancellation prevalence also fell from 3.2% in January–June to 2.2% in July–December, so the AP numbers differ by window as well as by model.
- **Delay minutes:** The boosted models have the lowest RMSE and highest R², but every squared-error model has a worse MAE than the constant median. The squared-error objective predicts the conditional mean, which sits above the median for right-skewed delay. The protocol keeps the median as the MAE reference. An absolute-error objective is the natural follow-up if MAE is the target to beat.
- **Gaps are small:** Differences between boosted families are within a few thousandths of AP, so tuning more or adding the weather and holiday features should matter more than the choice of family.
