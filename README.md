# Multi-Source Flight Delay and Cancellation Prediction Using Machine Learning

CENG 480, Fall 2026/2027. Doğukan Ogan and Oğuz Arda Orhan.

For U.S. domestic flights (January 2019 to August 2023) we predict, 60 minutes
before scheduled departure: the probability of cancellation, the probability of
a departure delay of at least 15 minutes, and the delay in minutes. CatBoost,
LightGBM and XGBoost are compared with constant and linear baselines on the
same 2023 flights.

| 2023 test result | Schedule only | Final |
| --- | ---: | ---: |
| Cancellation average precision | 0.021 | 0.302 |
| Delay ≥ 15 min average precision | 0.367 | 0.726 |
| Delay MAE (minutes; training median gives 17.37) | 17.27 | 13.21 |

## Contents

1. [Install](#1-install)
2. [Quick check without any data](#2-quick-check-without-any-data)
3. [Download the data](#3-download-the-data)
4. [Build the datasets](#4-build-the-datasets)
5. [Train, freeze and score](#5-train-freeze-and-score)
6. [Reproduce every table and figure](#6-reproduce-every-table-and-figure)
7. [Demo](#7-historical-replay-demo)
8. [Random seeds](#8-random-seeds)
9. [Repository layout](#9-repository-layout)

Run every command from the repository root.

## 1. Install

Python 3.14, Git and a POSIX shell. On macOS also `brew install libomp`.
Exact library versions are pinned in [requirements.txt](requirements.txt).

```sh
git clone https://github.com/dogukanogan/flight-delay-prediction.git
cd flight-delay-prediction
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -e .
python -m pip check
```

Use a Git clone, not a plain copy of the files: freezing a model records the
commit.

## 2. Quick check without any data

```sh
python -m flight_delay_prediction check-config
python -m unittest discover -s tests -v
```

The tests build small synthetic datasets and run ingestion, feature building,
training, freezing and scoring on them. Expect `OK`; tests that need the
dashboard packages or local model files are skipped.

## 3. Download the data

No raw data is stored in this repository.

| Source | What | Where |
| --- | --- | --- |
| Kaggle (course dataset) | 3 million flights, version 7 | [Flight Delay and Cancellation Dataset (2019–2023)](https://www.kaggle.com/datasets/patrickzel/flight-delay-and-cancellation-dataset-2019-2023) |
| Arimancy, CC BY 4.0, revision `417479c` | Airports and hourly weather | [bts-flights-weather](https://huggingface.co/datasets/Arimancy/bts-flights-weather) |
| U.S. BTS | All flights, for history features | [TranStats](https://transtats.bts.gov/) |

**Kaggle.** Sign in, open the link, download version 7 and take
`flights_sample_3m.csv`. The loader expects a ZIP that holds only this CSV:

```sh
mkdir -p data/raw/kaggle data/raw/arimancy data/raw/bts
zip -j data/raw/kaggle/flights_sample_3m-v7.zip /path/to/flights_sample_3m.csv
```

**Airports and weather.**

```sh
base=https://huggingface.co/datasets/Arimancy/bts-flights-weather/resolve/417479c
curl -fL "$base/airports_reference.parquet" -o data/raw/arimancy/airports_reference.parquet
curl -fL "$base/airport_hourly_weather.parquet" -o data/raw/arimancy/airport_hourly_weather.parquet
```

**BTS monthly files** (56 files, about 1.4 GB; rerun any that fail):

```sh
for y in 2019 2020 2021 2022 2023; do for m in 1 2 3 4 5 6 7 8 9 10 11 12; do
  [ "$y" = 2023 ] && [ "$m" -gt 8 ] && continue
  curl -f "https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_${y}_${m}.zip" \
    -o "data/raw/bts/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_${y}_${m}.zip"
done; done
```

Check the downloads against the audited SHA-256 values in the
[reproduction notes](docs/REPRODUCIBILITY.md#inputs-and-access).

## 4. Build the datasets

Every output directory must be new.

```sh
staged=data/staged/kaggle-v7
airports=data/raw/arimancy/airports_reference.parquet
p=data/processed
features=$p/set-a-v1
labels=$p/set-a-v2-labels
weather=$p/set-b-v1-lag0

python -m flight_delay_prediction ingest-kaggle --archive data/raw/kaggle/flights_sample_3m-v7.zip --output $staged
python -m flight_delay_prediction build-set-a --staged $staged --airports $airports --output $features
python -m flight_delay_prediction build-labels --staged $staged --features $features --output $labels
python -m flight_delay_prediction build-set-b --features $features --airports $airports \
  --weather data/raw/arimancy/airport_hourly_weather.parquet --report-lag-minutes 0 --output $weather
python -m flight_delay_prediction ingest-bts --archives data/raw/bts --airports $airports --output $p/bts-history-v1
python -m flight_delay_prediction build-history-features --features $features --labels $labels \
  --history $p/bts-history-v1 --set-c-output $p/set-c-v2 --set-d-output $p/set-d-v1
```

## 5. Train, freeze and score

Training uses 2019–2021, every choice uses 2022, and January–August 2023 is
the test set. Continue in the same shell. The real-data steps are long.

```sh
a=artifacts
python -m flight_delay_prediction train-baselines --features $features --labels $labels --output $a/baselines-set-a-v1

common="--features $features --labels $labels --trials 12 --tune-rows 300000 --seed 42"
B="--weather-features $weather"
C="$B --set-c-features $p/set-c-v2"
D="$C --set-d-features $p/set-d-v1"

# One run with squared loss and one with absolute loss (delay minutes) per feature set.
eval "python -m flight_delay_prediction train-boosted $common --output $a/boosted-set-a-v1"
eval "python -m flight_delay_prediction train-boosted $common $B --output $a/boosted-set-b-v1-lag0"
eval "python -m flight_delay_prediction train-boosted $common $C --output $a/boosted-set-c-v2"
eval "python -m flight_delay_prediction train-boosted $common $D --output $a/boosted-set-d-v1"
abs="--tasks delay_minutes --regression-objective absolute"
eval "python -m flight_delay_prediction train-boosted $common $abs --output $a/boosted-set-a-v1-abs"
eval "python -m flight_delay_prediction train-boosted $common $B $abs --output $a/boosted-set-b-v1-lag0-abs"
eval "python -m flight_delay_prediction train-boosted $common $C $abs --output $a/boosted-set-c-v2-abs"
eval "python -m flight_delay_prediction train-boosted $common $D $abs --output $a/boosted-set-d-v1-abs"

# Freeze: refit the chosen family, calibrate and set thresholds on 2022.
freeze="python -m flight_delay_prediction freeze-experiment --features $features --labels $labels --seed 42"
eval "$freeze --runs $a/boosted-set-a-v1 $a/boosted-set-a-v1-abs --output $a/frozen-v1-set-a"
eval "$freeze $B --runs $a/boosted-set-b-v1-lag0 $a/boosted-set-b-v1-lag0-abs --output $a/frozen-v1-set-b"
eval "$freeze $C --runs $a/boosted-set-c-v2 $a/boosted-set-c-v2-abs --output $a/frozen-v2-set-c"
eval "$freeze $D --runs $a/boosted-set-d-v1 $a/boosted-set-d-v1-abs --output $a/frozen-v2-set-d"
```

The scorer only accepts manifests that were reviewed and signed. In your own
clone, replace the committed records in `frozen/` with yours and sign them:

```sh
python - <<'EOF'
import json
from pathlib import Path
for source, name in (("frozen-v1-set-a", "freeze_manifest_set_a.json"),
                     ("frozen-v1-set-b", "freeze_manifest_set_b.json"),
                     ("frozen-v2-set-c", "freeze_manifest.json"),
                     ("frozen-v2-set-d", "freeze_manifest_set_d.json")):
    manifest = json.loads(Path("artifacts", source, "freeze_manifest.json").read_text())
    manifest["status"] = "frozen"
    manifest["sign_offs"] = {"author": "your name", "reviewer": "reviewer name"}
    Path("frozen", name).write_text(json.dumps(manifest, indent=2) + "\n")
EOF
```

Then build the 2023 history features and score once:

```sh
python -m flight_delay_prediction build-history-features --features $features --labels $labels \
  --history $p/bts-history-v1 --set-c-output $p/set-c-v2-all --set-d-output $p/set-d-v1-all --include-holdout

python -m flight_delay_prediction score-holdout \
  --models $a/frozen-v1-set-a $a/frozen-v1-set-b $a/frozen-v2-set-c $a/frozen-v2-set-d \
  --signed frozen/freeze_manifest_set_a.json frozen/freeze_manifest_set_b.json \
           frozen/freeze_manifest.json frozen/freeze_manifest_set_d.json \
  --features $features --labels $labels --weather-features $weather \
  --set-c-features $p/set-c-v2-all --set-d-features $p/set-d-v1-all \
  --output $a/holdout-2023

cp $a/holdout-2023/results.json $a/holdout-2023/slices.csv reports/holdout-2023/
```

Our committed `reports/holdout-2023/` and `frozen/` files are the record of the
results in the report. Saved model files can differ between machines, so the
figure scripts accept only a model archive that matches those records. That is
why a full rebuild replaces them with its own, as above.

## 6. Reproduce every table and figure

The main results tables need **no data or models**, because they are generated
from committed files:

```sh
python reports/paper/generate_tables.py
```

The other items need the outputs of sections 4 and 5. Run in this order:

```sh
python reports/paper/score_families.py --artifacts artifacts --processed data/processed
python reports/paper/generate_tables.py
python -m flight_delay_prediction.reporting.final_shap artifacts/shap-2023 --size 128
python -m flight_delay_prediction.reporting.learning --source-root . --output artifacts/development-17/learning-curves
python reports/paper/generate_figures.py --artifacts artifacts --processed data/processed
```

`final_shap` and `learning` need output directories that do not exist yet. The
scripts replace the committed tables and figures. The report builds with
[Tectonic](https://tectonic-typesetting.github.io/): `cd reports/paper && tectonic main.tex`.

| Report item | Produced by | File |
| --- | --- | --- |
| Class balance and cohort counts | `build-labels` | `data/processed/set-a-v2-labels/manifest.json` |
| Missing weather values | `build-set-b` | `data/processed/set-b-v1-lag0/weather_report.json` |
| Family comparison on 2022, hyperparameters | `generate_figures.py` | `tables/family_tables.tex`, `tables/param_tables.tex` |
| Unified comparison of all methods on 2023 | `score_families.py`, `generate_tables.py` | `tables/unified_tables.tex` |
| Feature-set results, differences, frozen choices, confusion matrices, severity, season | `generate_tables.py` | `tables/holdout_tables.tex` |
| Errors by inbound aircraft and by hour | `generate_figures.py` | `tables/error_tables.tex` |
| Ablation, PR and calibration curves, monthly AP | `generate_figures.py` | `figures/holdout_ablation.pdf`, `holdout_curves.pdf`, `holdout_monthly.pdf` |
| Learning curves | `reporting.learning`, `generate_figures.py` | `figures/learning_curves.pdf` |
| SHAP importance | `reporting.final_shap`, `generate_figures.py` | `figures/holdout_shap.pdf` |
| Dashboard timing | `reporting.replay_check` (dashboard environment) | `artifacts/demo-report/` |

Paths under `tables/` and `figures/` are inside `reports/paper/`. The remaining
tables (feature sets, time windows, minimum work, risks) and the system diagram
are written by hand in `reports/paper/sections/`.

## 7. Historical replay demo

Streamlit needs an older PyArrow, so it has its own environment:

```sh
python3.14 -m venv .venv-replay
source .venv-replay/bin/activate
python -m pip install -r app/requirements.txt -e '.[replay]'
python tests/prepare_replay.py --output artifacts/replay-demo
export FLIGHT_REPLAY_CONFIG="$PWD/artifacts/replay-demo/replay.json"
python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

This starts a demo with synthetic flights, which needs no data. To replay real
flights with trained models, see the [replay guide](docs/REPLAY.md). Dashboard
timing is measured with
`python -m flight_delay_prediction.reporting.replay_check artifacts/demo-report --ui`.

## 8. Random seeds

Seed **42** is used for tuning samples, the Optuna sampler, every model, the
freeze, bootstrap intervals and SHAP samples. Splits are fixed dates in
[configs/data/study.toml](configs/data/study.toml), so they need no seed. The
seed Kaggle used to draw its sample is unknown.

## 9. Repository layout

| Path | Contents |
| --- | --- |
| `src/flight_delay_prediction/data/` | Ingestion, schedule, labels, weather, history features |
| `src/flight_delay_prediction/models/`, `evaluation/` | Baselines, boosted models, freezing, inference, scoring |
| `src/flight_delay_prediction/reporting/` | Figures, learning curves, SHAP |
| `app/` | Streamlit replay demo |
| `frozen/` | Signed records of the frozen models |
| `reports/holdout-2023/` | Official 2023 results |
| `reports/paper/`, `reports/presentation/` | Report source and slides |
| `tests/` | Automated tests and synthetic fixtures |
| `docs/` | Design notes, data contracts and guides |

## Data use

The dataset and weather files keep their own licenses and are not
redistributed here. Weather compilation: Arimancy LLC, CC BY 4.0, derived from
NOAA NCEI records.
