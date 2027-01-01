# Frozen technical handoff

> **Historical working note.** Written during the project; it does not describe the final state. See the [README](../README.md).

Doğukan owns final report and slide integration. The IEEE report must be **8–12
pages excluding references and appendices**. Use the January–August 2023 archive and the reviewed code from PRs #33, #34
and #36. PR #36 is on `main` at merge `104aa71`. The Issue #17 follow-up
uses a separate worktree based on that merge.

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
Both environments passed their dependency checks. All applicable pins matched
(34 experiment, 58 replay). The follow-up also installed both lockfiles from
a local wheel cache into fresh temporary Python 3.14 environments and checked
the study configuration in both. The local Python was 3.14.0 on macOS arm64. The bundle build used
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

On the resumed machine, some Desktop files were iCloud placeholders. A current
read-back matched all 418 supplied files in the extracted Downloads package
against the previous SHA-256 inventory. In the serving checkout, 187 of 424
paths were readable and matched, and 237 were marked dataless. The initial
live launch reached Streamlit and exposed an import failure. A second launch
with cached pinned packages reached the app and exposed an unreadable local
weather Parquet. The package-backed launch used the same Python 3.14 replay
interpreter, the restored pinned libraries, and
`artifacts/acceptance-follow-up/replay-local-package.json` pointing directly to
the verified Downloads copy. This leaves the existing checkout files intact.
The follow-up Chrome check displayed the ordinary flight's 0.3%/5.6%/0.0
forecast, C/D/D model versions and the cancellation explanation in log-odds.
It also confirmed the missing-weather Set A fallback and the stale-but-usable
weather warning that kept C/D/D. A fresh AppTest passed the ordinary forecast
plus the well-formed absent ID and malformed ID cases. See `artifacts/acceptance-follow-up/live-apptest.log`.

The recovered Chrome walkthrough and AppTest each cover the six examples.
The walkthrough recorded all 18 displayed predictions and 18 task-specific
native explanations, including the model digests and additive output
scales. It also exercised the Filters search and malformed ID handling.
See `artifacts/acceptance-follow-up/browser-recovered/` in the serving
checkout for the evidence JSON and screenshots. The sample below is
ordered as cancellation, conditional 15-minute risk and conditional minutes.

| Case | Stable flight ID | Forecast | Route |
|---|---|---|---|
| Ordinary, linked | `2022-07-22\|19977\|459\|DEN\|MSP\|0954` | 0.3%, 5.6%, 0.0 min | C / D / D |
| Delayed, linked | `2022-07-15\|19805\|2269\|BOS\|ORD\|1734` | 3.7%, 100.0%, 104.0 min | C / D / D |
| Canceled | `2022-07-03\|20397\|5088\|ORF\|PHL\|0825` | 3.7%, 9.4%, 0.0 min | C / C / C |
| Unlinked | `2022-07-09\|20409\|1447\|HPN\|TPA\|1730` | 0.4%, 29.8%, 0.7 min | C / C / C |
| Missing weather | `2022-07-10\|20304\|5592\|MTJ\|DEN\|0736` | 2.7%, 11.9%, 0.0 min | A / A / A |
| Stale within maximum age | `2022-07-03\|19977\|1162\|BQN\|EWR\|0105` | 1.4%, 10.6%, 0.2 min | C / D / D |

In **Find a flight**, select **Examples** and each listed ID, or use **Flight
ID** and enter an ID directly. **Filters** can find the first flight by date
2022-07-22, DOT carrier 19977 and flight number 459. Check the scheduled
departure, cutoff, weather status, previous-leg flag and three task versions.
Open **Local explanation**, enable **Calculate native TreeSHAP** and select
each task. The expected scales are log-odds and unclipped delay minutes.
**Reveal recorded outcome** displays the observed result separately. In
**Flight ID**, try `invalid` and `2022-07-22|19977|99999|DEN|MSP|0954`; both
should show an error without a forecast. The severe case's 100.0% is a
rounded UI display. Browser paint times and human usability ratings were
outside the measurements.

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

The restricted frozen runner passed 67 of 117 discovered tests. The recovered
full replay-environment run subsequently passed all **117 tests** in
**146.542 seconds**, with **0 failures, 0 errors and 0 skips**. Synthetic
fitting, calibration, freezing and scoring occurred in an isolated test
snapshot with temporary output directories. The suite includes real-artifact
read-only inference checks. The log is
`artifacts/acceptance-follow-up/recovered-suite.log`. The follow-up reran the
complete suite on a fresh isolated snapshot with the pinned replay runtime.
It passed **117 tests in 530.544 seconds**, with **0 failures, 0 errors and
0 skips** while the development diagnostic was running. The log and
before-and-after proof files are in `artifacts/acceptance-follow-up/offline/`.

The log contains pandas `Series.dt.dayofweek` and scikit-learn logistic
regression `C` deprecation warnings. The package integrity proofs matched
before and after the full run. They cover 418 supplied files, four approved
manifests, the official results JSON and slices CSV. The aggregate SHA-256 of
the sorted file-hash mapping is
`4f500acfb840136e154959acb4965ffa56493f6ec7738ef98cf7835cdf48ff5e`.

Two earlier synthetic test attempts were interrupted. One reached a CatBoost
trial. The other entered the D refit and stopped during serialization before
fixture scoring. The partial artifact outputs were excluded from acceptance.

## Archive-only rendering

```sh
.venv-experiment/bin/python -m flight_delay_prediction.reporting.final artifacts/diagnostics-repeat
.venv-experiment/bin/python -m flight_delay_prediction.reporting.final_shap artifacts/explanations-repeat --size 128
```

A fresh archive-only audit verified the numerical outputs, every PNG digest,
48 pages across the two PDFs, and all 18 SHAP contribution CSVs. The log is
`artifacts/acceptance-follow-up/archive-verification.log`.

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

## Technical acceptance

| Issue | Status | Evidence |
|---|---|---|
| #6 Inference | COMPLETED AND VERIFIED | Eleven verified model files, fitted preprocessing, calibrators and cutoffs. Synthetic contract checks and exact archived parity cover validation, task outputs, version metadata and feature routing. |
| #7 Streamlit | COMPLETED AND VERIFIED | Actual frozen bundles, six historical replay cases, task-specific TreeSHAP, cutoff and weather checks, browser evidence, AppTest and measured latency. Human-participant usability and mobile layouts are outside the recorded walkthrough. |
| #11 Reproducibility | COMPLETED AND VERIFIED | Python 3.14 environment pins, configuration validation, the README's 15-flight smoke test, full suite, package hashes, data acquisition sources, tuning budget and documented deviations. |
| #17 Archive diagnostics and SHAP | COMPLETED AND VERIFIED | Official scores, 374 archived slices, saved thresholds and original 95% intervals, 30 diagnostics and 18 SHAP panels. |
| #17 Classification learning curves | COMPLETED AND VERIFIED | Three series, nine development fits and three comparable archived full-size points. |
| #17 Regression learning curves and complete figure package | BLOCKED | The user paused the experiment after the active classifiers. Six LightGBM fits remain, followed by the two regression curves and the combined figure package. |

The authors should retain the stated limitations on retrospective aircraft
assignment, weather publication timing and the eight-month official
evaluation. A multi-year or pandemic subgroup comparison on the final
archive is unavailable. The source-license caveat and proposed tool
deviations are recorded in [reproducibility](REPRODUCIBILITY.md) and
[proposal traceability](PROPOSAL_TRACEABILITY.md).

## Development results at the pause

The classification runs completed for C cancellation, C delay ≥15 and
linked D delay ≥15. See
`artifacts/development-17/learning-curves-2026-12-24/completed-classification/`
in the Issue #17 worktree for the three PNGs, PDF and score metadata.
The nine completed checkpoints are in the parent run directory. Both
50% classifiers finished and wrote their checkpoints before the workers
stopped at the first regression task. The remaining six fits are the C and
linked D delay-minutes regressors at 10%, 25% and 50%. Their archived
100% measurements already exist. The full five-series report and combined
technical figure package await those six results.

| Series | Jul–Dec 2022 flights | AP at 10% | AP at 25% | AP at 50% | Archived AP at 100% |
|---|---:|---:|---:|---:|---:|
| C cancellation | 349,591 | 0.39676 | 0.40932 | 0.41688 | 0.41447 |
| C delay ≥15 | 342,046 | 0.46924 | 0.47380 | 0.47612 | 0.47682 |
| D linked delay ≥15 | 324,974 | 0.70612 | 0.71187 | 0.71394 | 0.71494 |

All of these are AP on uncalibrated probabilities with seed 42. The C and
D delay series use different eligibility cohorts. The source and restart
procedure are in [diagnostics](DIAGNOSTICS.md).

## Git handoff

Keep PR #36 and the shared branch history intact. Prepare the follow-up from
`feature/17-development-learning-curves` in its separate worktree. Leave
`docs/FINAL_COMPLETION_AUDIT_2026-12-23.md` and
`reports/presentation/DRAFT_slides.html` out of the PR. The serving checkout
already had these two paths staged when the follow-up began. Keep the
datasets, model files, output archives, experiment checkpoints, credentials
and environments local.

```sh
git add -- docs/DIAGNOSTICS.md docs/FROZEN_HANDOFF.md docs/PROPOSAL_TRACEABILITY.md docs/REPRODUCIBILITY.md src/flight_delay_prediction/reporting/archives.py src/flight_delay_prediction/reporting/learning.py
git diff --cached --check
git diff --cached --name-status
git commit -m "Add development classification learning curves and verify frozen handoff"
git push -u origin feature/17-development-learning-curves
```

Suggested PR title **Add development classification learning curves and verify
the frozen handoff**. Describe the nine completed classification fits, raw AP,
archived 100% markers, paused regression fits, browser evidence, full-suite
result, and package checksums. Reference #17 while the regression work is open.
