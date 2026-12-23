# Native TreeSHAP explanations

The explanation service loads the same trusted model bundles and uses the
same fitted encoder and cutoff validation as inference. CatBoost ShapValues,
XGBoost exact pred_contribs and LightGBM pred_contrib implement TreeSHAP using
the fitted trees' reference statistics. No separate SHAP package or external
background sample is needed. All three libraries are already pinned in
requirements.txt.

| Task | Additive output |
|---|---|
| Cancellation | Positive-class raw log-odds |
| Delay ≥15 min if operated | Positive-class raw log-odds |
| Nonnegative delay if operated | Unclipped model delay minutes |

The expected value plus contributions reconstructs the native model output
within absolute tolerance 0.0002 and relative tolerance 0.00002. The service
also checks the native output link against the estimator and returns the
postprocessed inference score separately. A probability calibrator or
regression clipping can change the final score. SHAP describes model behavior
and cannot establish causation.

Feature names follow the fitted encoder. Carrier and airport codes retain their
category identities, unseen codes follow the encoder's missing or reserved
category policy, and scheduled HHMM becomes minute_of_day. Distribution plots
use neutral points because nominal categories have no low-to-high order.
Local waterfalls retain the base value, sum the smaller contributions into
an OTHER bar and show the final additive output.

## Reproduce the validation report

The command accepts a selected freeze manifest and its archived predictions,
or a saved development metrics.json with `--families` in task order
(cancellation, delay_15, delay_minutes). The SHA-256 pins must originate from
a trusted artifact producer. Joblib can execute code.

For the local synthetic fixture from [DIAGNOSTICS.md](DIAGNOSTICS.md), the
following command calculates pins from the locally generated bundles. Real
experiments should use independently recorded trusted pins.

```sh
r=artifacts/diagnostics-synthetic
p="$r/selected-C/freeze_manifest.json"
a="$r/selected-A/freeze_manifest.json"
python -m flight_delay_prediction.reporting.shap_report \
  --manifest "$p" --sha256 "$(shasum -a 256 "$p" | cut -d ' ' -f 1)" \
  --fallback "$a" --fallback-sha256 "$(shasum -a 256 "$a" | cut -d ' ' -f 1)" \
  --features "$r/features" --weather "$r/weather" --set-c "$r/set-c" \
  --sample-size 128 --seed 42 --synthetic \
  --output reports/figures/validation/synthetic/shap-final
```

Use a fresh output directory on each invocation. For real validation inputs,
substitute the actual artifact pins and feature roots, and omit
`--synthetic`. Set A needs only schedule features. Set B needs weather and
Set C needs weather plus context. Missing weather requires compatible Set A
fallback artifacts.

The report uses July–December 2022 archived eligible IDs. It draws a uniform
sample without replacement per task from rows with available weather for the
primary-path global explanation. Rows routed to fallback are excluded from
that global distribution. It records sampled IDs, realized sample sizes,
native reference strategy, seed, selected artifact versions and reconstructed
outputs. The local cases use deterministic archived outcome selection. Ordinary
delay is below 15 minutes and uses the conditional classifier, severe delay is at least 60 minutes, and the
mispredicted case has the largest absolute regression error of at least 15
minutes among available-weather rows. Cancellation cases use cancellation
labels. The missing-weather case explains the Set A prediction and records the
archived primary score separately. Cases with no eligible records are marked
unavailable.

Only matching monthly feature partitions and selected IDs are retrieved for
explanation. The archived score tables and weather flags are read to determine
eligible IDs. For large models, reduce `--sample-size` to manage expensive
native TreeSHAP calculations. Global sampling and case selection are repeatable
for fixed source files and seed. Outputs include PNGs (320 dpi), a multipage
PDF, per-task NPZ files with signed SHAP values and expected values, encoded
CSV samples, and shap_metadata.json with provenance and checksums.

After final model freeze, the same command accepts replacement frozen manifests.
For the future approved Issue #8 evaluation, `--scored-results PATH/results.json
--allow-holdout` selects the archived final predictions bound to that manifest.
Use a separate output under reports/figures/holdout and the final permitted
feature roots. The development workflow uses validation only. The final-scoring
branch has no real holdout execution verification.

## Python and Streamlit

```python
from flight_delay_prediction.models.explain import explain_flight

explanation = explain_flight(service, "cancellation", schedule,
                             weather=weather, context=context)
print(explanation.scale, explanation.expected[0], explanation.raw_output[0])
print(explanation.features.columns, explanation.contributions[0])
```

Here service is the already loaded InferenceService, and the feature mappings
come from ReplayStore.inputs. This call shares the validated routing policy,
including weather staleness, cutoff checks and Set A fallback. No outcomes are
needed. The Streamlit Local explanation expander calls the same function on
demand and displays up to six positive and six negative contributions. Both delay tasks remain
conditional on operation. The figure CLI chooses cancellation explanations for
canceled flights using archived outcomes, independently of inference.

Run `python -m unittest discover -s tests -v` to exercise the explanation
service, report and replay integration.
