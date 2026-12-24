# Frozen technical handoff

Doğukan owns final report and slide integration. The IEEE report must be **8–12
pages excluding references and appendices**. Use the reviewed code that merged
PRs #33 and #34 and the January–August 2023 archive.

## Package and trust

From the checkout root use the already extracted package in Downloads. Pass the
extraction root containing `data/` and `artifacts/`. This preflights all conflicts
and opens each new destination in exclusive mode.

```sh
python3.14 - "$HOME/Downloads/oguz-paketi" <<'COPY_END'
import hashlib
import shutil
import sys
from pathlib import Path

source = Path(sys.argv[1]).resolve(strict=True)
def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

files = {}
for group in ("artifacts", "data/processed"):
    for path in (source / group).rglob("*"):
        if path.is_symlink():
            raise ValueError(path)
        if path.is_file() and path.name != ".DS_Store":
            target = path.relative_to(source)
            if not target.resolve().is_relative_to(Path.cwd()) or target.is_symlink():
                raise ValueError(target)
            files[target] = sha(path)
conflicts = [path for path, expected in files.items() if path.exists() and sha(path) != expected]
if conflicts or not files:
    raise SystemExit(f"Check source and conflicting paths {conflicts}")
for path, expected in files.items():
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as dest, (source / path).open("rb") as original:
            shutil.copyfileobj(original, dest)
    if sha(path) != expected:
        raise ValueError(path)
print(len(files), "verified files")
COPY_END
```

Keep all five archive/bundle directories, seven processed builds, ZIPs,
environments and outputs local. This installation matched 418 source files
by SHA-256. The four producer manifests retain their pre-review status.
The repository copies in `frozen/` are frozen with both sign-offs. The
scorer's approval check permits only differences in status and sign-offs.
The verifier compares manifest digests and source commits with the official
results, checks 11 model digests, 112 feature/label hashes and verifies the
label, weather and history build provenance. Use independently trusted pins
before loading joblib. Independent publisher hashes for the validation scores
and holdout Parquets were unavailable. The local audit records prediction
file hashes for future comparison.

## Environments

Use separate environments from the repository root. For the recorded timings set `OMP_NUM_THREADS=2` and `LOKY_MAX_CPU_COUNT=4`. The existing local
installation already has both. Reproduction on a new machine uses

```sh
python3.14 -m venv .venv-experiment
.venv-experiment/bin/python -m pip install -r requirements.txt -e .
.venv-experiment/bin/python -m pip check
.venv-experiment/bin/python -m flight_delay_prediction check-config

python3.14 -m venv .venv-replay
.venv-replay/bin/python -m pip install -r app/requirements.txt -e '.[replay]'
.venv-replay/bin/python -m pip check
```

Install libomp on macOS if needed. The experiment uses PyArrow 27.0.0.
Streamlit 1.69.0 requires PyArrow below 27. The replay lock uses 26.0.1.
The two dependency checks passed. All applicable pins matched (34 experiment,
58 replay). The local Python was 3.14.0 on macOS arm64. The bundle build used
3.14.5. The loader checks major and minor Python versions and the model
library pins. CatBoost and LightGBM supplied native TreeSHAP for the actual
models. XGBoost imported successfully. The project uses native contributions
and has no standalone shap dependency.

## Reproduce the verification

Supply fresh output names. The full parity option processes the validation
split only. Keep both development feature directories separate from the
holdout-inclusive builds. Example selection uses outcomes before the demo to
identify cases. The service receives only the audited feature rows.

```sh
.venv-experiment/bin/python tests/run_frozen_checks.py
.venv-experiment/bin/python -m flight_delay_prediction.reporting.replay_check artifacts/parity-repeat --full-validation
.venv-replay/bin/python -m flight_delay_prediction.reporting.replay_check artifacts/demo-repeat --ui
export FLIGHT_REPLAY_CONFIG="$PWD/artifacts/demo-repeat/replay.json"
.venv-replay/bin/python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

For the installed demo use `artifacts/frozen-demo/replay.json`. Keep that
configuration local because it contains absolute paths. Its six July 2022
examples cover ordinary linked, severely delayed linked, canceled, unlinked,
missing weather and stale weather in that order. IDs and scores are in
`artifacts/frozen-demo/verification.json`. Select Flight ID and enter
`invalid` to check rejection. See [replay](REPLAY.md) for exact routes
and the aircraft assignment limitation.

The UI evidence covers six flights, 18 displayed predictions and 18 native
explanations, task model versions, weather warnings and a malformed ID.
Streamlit AppTest exercised the controls. Browser paint time and human
usability ratings were outside these measurements.

| Measurement | Result | Scope |
|---|---:|---|
| Initial A/C/D load | 250.5 ms | One uncached construction after imports and package audit |
| First AppTest run | 620.9 ms | One run with empty resource cache, libraries already imported |
| Feature lookup | 29.7 ms | Median of 18 schedule, weather, context and previous-leg reads |
| Warm inference | 56.3 ms | Median of 18 three-task calls |
| Local SHAP | 71.1 ms | Median of 18 single-task calls including preprocessing |

The measurements used two OpenMP threads. The 48 serving comparisons matched
exactly. Full parity evidence is in `artifacts/all-validation/verification.json`.
A, B and C each reproduced 687,860 cancellation rows and 669,412 rows for
each delay task. D reproduced 633,767 linked rows per delay task. All
7,347,586 validation task scores agreed exactly. Saved classifier decisions
also matched. The batch archive retained weather flags. Interactive replay
uses A for missing or expired weather. Compare those cases with the A archive.

The frozen runner selected 67 of 117 discovered tests before fixture setup.
All 67 passed, including the six new guards and real-bundle tests. See
`artifacts/frozen-demo/read-only-tests.txt`. Fifty tests invoke fitting,
tuning, calibration, freeze or scoring through setup or test bodies. Review
the runner's exclusions after changes to the suite. Full-suite acceptance
remains open.

Two earlier test filters allowed synthetic work. One started a CatBoost
trial during artifact setup. A second ran one-trial LightGBM jobs in a
temporary full-history fixture, produced temporary bundles and reached
the D refit before interruption during serialization. Its scoring step
was never reached. All original package files matched Downloads afterward.
The four approved manifests and the official JSON and slices matched Git.

## Archive-only rendering

```sh
.venv-experiment/bin/python -m flight_delay_prediction.reporting.final artifacts/diagnostics-repeat
.venv-experiment/bin/python -m flight_delay_prediction.reporting.final_shap artifacts/explanations-repeat --size 128
```

The audit covers 463,484 cancellation rows and 455,675 eligible operated flights.
It matched method metrics, original decisions, calibration, regression severity,
linked cohorts, difference estimates, claim flags and 374 official slices.
Both archived D columns equal C on every unlinked row. The code reads the
95% intervals from 100 original service-day bootstrap resamples. The numerical
sources are [results.json](../reports/holdout-2023/results.json),
[slices.csv](../reports/holdout-2023/slices.csv) and [the results guide](HOLDOUT_RESULTS.md).

## Figure index for Doğukan

Use the numbered PDF pages and high-resolution PNGs in the following local
directories. The CSVs with individual explanation IDs stay with the experiment.

| Directory under artifacts | Inventory |
|---|---|
| `diagnostics-2023/` | diagnostics.pdf, 30 PNGs, audit.json, local_hours.csv |
| `explanations-2023/` | shap.pdf, 18 PNGs, 18 signed-contribution CSVs, shap_metadata.json |

- The cancellation, delay_15 and delay_minutes panels include comparison,
  interval and slice pages. The comparisons include the archived baselines.
- Each classifier has a thresholds page and method panels with precision–recall,
  ROC, reliability and confusion counts. Start with cancellation_C.png and
  delay_15_D.png. Set D applies only to the delays.
- The two delay tasks have matched pages for C and D on identical linked and
  unlinked cohorts. The D column across the full sample combines D on linked
  flights and C elsewhere. The recorded aircraft may differ from its assignment
  at cutoff. Treat the gain as potentially optimistic.
- Each minutes panel includes observed and predicted minutes, residuals and
  observed severity. Positive residuals are overestimates.
- Official slices cover the frozen top 20 origins plus OTHER, season, month and
  missing weather. The archive spans eight months of one year. Local scheduled
  six-hour bins are descriptive additions. No independent pandemic comparison
  is available. The low-sample rule uses 100 positives or regression flights.
- SHAP pages 1–11 cover 128 rows per task and route. A and B are ablations.
  C delay summaries use unlinked flights. D summaries use linked flights.
  The 155 flights flagged for missing weather are excluded from the 2023
  explanation pool. Pages 12–17 give ordinary, severe, canceled, large-error,
  linked and unlinked examples. Page 18 shows the 2022 interactive A fallback.
  See [interpretation and output scales](EXPLAINABILITY.md) and
  [the archived audit](DIAGNOSTICS.md). Associations carry no causal meaning.

## Proposed review and staging

Run the following commands only when preparing the local commits. Review each
staged diff separately. Keep data, models, the local replay JSON, archives and
rendered outputs out of these commits. The final diagnostics share the trust
checks and model selection used by replay, so one PR keeps both review steps
on a common base.

```sh
git add -- .gitignore app/streamlit_app.py src/flight_delay_prediction/models/inference.py src/flight_delay_prediction/models/previous_leg.py src/flight_delay_prediction/models/explain.py src/flight_delay_prediction/reporting/frozen.py src/flight_delay_prediction/reporting/replay_check.py docs/REPLAY.md
git diff --cached --check
git commit -m "feat: route frozen delay tasks and replay explanations through Set D (#6, #7)"

git add -- src/flight_delay_prediction/reporting/figures.py src/flight_delay_prediction/reporting/final.py src/flight_delay_prediction/reporting/final_shap.py tests/test_frozen_replay.py tests/run_frozen_checks.py docs/DIAGNOSTICS.md docs/EXPLAINABILITY.md docs/REPRODUCIBILITY.md docs/PROPOSAL_TRACEABILITY.md docs/FROZEN_HANDOFF.md
git diff --cached --check
git commit -m "feat: audit archived diagnostics and verify frozen native SHAP (#11, #17)"
git push -u origin feature/7-set-d-streamlit
```

Suggested PR title **Verify frozen inference and integrate Set D replay, diagnostics and SHAP**.
Use issue references while coordinating the remaining learning-curve and
test evidence.

## Remaining coordination

Issue 17 needs a genuine learning curve. The existing development code fits a
fixed model configuration on nested 2019–2021 subsets and uses the same
July–December 2022 evaluation rows. The only learning PNG found is synthetic.
Doğukan should supply real archived points with sample sizes, model, seed and
cohort or coordinate a separately authorized development run. The existing
development comparator excludes D. Keep the scored holdout out of that work.

Issues 6 and 7 have frozen-package and replay evidence. Issue 11 has environment,
parity and setup checks. The unfiltered suite remains outstanding. Doğukan
should review the inventory and select panels within the IEEE body limit.

