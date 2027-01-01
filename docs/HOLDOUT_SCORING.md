# Holdout Scoring

**Status: the 2023 holdout was scored once, on frozen and signed models.** Results are in
[`HOLDOUT_RESULTS.md`](HOLDOUT_RESULTS.md). The final models are Set A, B, C v2 and D; the command used
for them is in [`FULL_HISTORY.md`](FULL_HISTORY.md) and the [README](../README.md#5-train-freeze-and-score).

The rest of this page describes the scorer as first written for Set A, B and C. Its checks still apply.

## Rehearsal on 2022

A rehearsal runs the same code on the 2022 validation split. It reads no 2023 row and needs no sign-off. It checks the pipeline only: the frozen models were calibrated and tuned on parts of 2022, so its numbers are not results and must not be quoted as such.

```sh
python -m flight_delay_prediction score-holdout --rehearsal \
  --models artifacts/frozen-v1 artifacts/frozen-v1-set-a artifacts/frozen-v1-set-b \
  --signed frozen/freeze_manifest.json frozen/freeze_manifest_set_a.json frozen/freeze_manifest_set_b.json \
  --features data/processed/set-a-v1 --labels data/processed/set-a-v2-labels \
  --weather-features data/processed/set-b-v1-lag0 --set-c-features data/processed/set-c-v1 \
  --output artifacts/rehearsal-2022
```

Checked on the real data: for all three feature sets and all three tasks, the rehearsal predictions equal the scores saved at the freeze (largest difference 0). It took under two minutes.

## Final scoring

Do this once, after both teammates have signed.

1. **Sign.** In each of the three manifests under `frozen/`, each person fills their `sign_offs` entry (name and date), and `status` becomes `frozen`. Change nothing else. Commit through a pull request.
2. **Build Set C for 2023.** This reads 2023 outcomes for the rolling statistics.

```sh
python -m flight_delay_prediction build-set-c \
  --features data/processed/set-a-v1 --labels data/processed/set-a-v2-labels \
  --include-holdout --output data/processed/set-c-v1-holdout
```

3. **Score.** The same command as the rehearsal, without `--rehearsal`, with `--set-c-features data/processed/set-c-v1-holdout` and `--output artifacts/holdout-2023`.

## What the command checks before reading 2023

- Each reviewed manifest is `frozen`, has both sign-offs, and otherwise equals the manifest next to the saved models.
- Labels, weather, and Set C were built the same way as at the freeze, and Set C includes the holdout.
- The output directory does not exist.

The command cannot stop someone from scoring twice into a new directory. Scoring once is a rule for us.

## Output

| File | Contents |
| --- | --- |
| `results.json` | Metrics for A, B, C and the baselines at the frozen threshold and at 0.5, calibration error, differences with 95% service-day bootstrap intervals, and the claim checks |
| `predictions_<task>.parquet` | Every eligible flight with the outcome and each method's prediction |
| `slices.csv` | Airport, season, month, and missing-weather groups with counts and a low-sample mark |

The logistic, linear, median, and prevalence baselines are fitted again on 2019–2021 inside the run. The classification baselines have no tuned threshold, so their F1 at 0.5 is close to zero for rare events; compare them on AP and Brier, not F1. Calibration error is the expected calibration error over ten equal-count bins.

## Limit on claim 1

For delay minutes the pass condition in the criteria is against the training median. The linear baseline difference is reported too but is not part of the check.
