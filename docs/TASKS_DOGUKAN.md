# Doğukan Ogan Work Plan

You own source acquisition, the data pipeline, features, dataset quality, and the historical replay UI. Oğuz owns the training and prediction service. Use the [project blueprint](PROJECT_BLUEPRINT.md) for the shared contract and [Oğuz’s plan](TASKS_OGUZ.md) for dependencies. The six weeks are relative to kickoff.

## D1 · Week 1 · Audit sources and agree on the contract

- [ ] Locate the Kaggle flight data and BTS field definitions. Profile month, carrier, airport, label, and flight-key coverage and identify any sampling.
- [ ] Inventory airport and weather tables, map station and time-zone fields, and verify holiday sources. Record retrieval instructions, versions, checksums, licensing, and attribution.
- [ ] Review flight-network and weather prediction papers. Draft the source and leakage-control notes for the report.
- [ ] Draft a schema and a small synthetic fixture with an operated flight, a cancellation, a missing delay, and cutoff edge cases. Meet with Oğuz to settle targets, split ownership, and the initial feature allowlist.

**M1 handoff.** Send the source inventory, draft data contract, and fixture to Oğuz. Incorporate his review before publishing the schedule dataset.

## D2 · Week 2 · Deliver the schedule-only dataset

- [ ] Implement deterministic ingestion, monthly Parquet output, stable flight IDs, duplicate handling, and a documented policy for unresolved records.
- [ ] Normalize origin-local schedules to UTC. Compute the 60-minute cutoff and assign splits by service date. Cover midnight rollover and daylight-saving cases with tests.
- [ ] Generate separate labels and eligibility flags. Confirm treatment of diverted and canceled records, missing delay values, and the 14/15-minute boundary.
- [ ] Export Set A, the label tables, and the split manifest. Provide Oğuz with the 2019–2022 development data or build instructions and the fixture. Reserve 2023 labels for the frozen evaluation.

**M2 handoff.** Oğuz can join features and labels on one unique flight ID, run schedule-only baselines, and reconcile counts against your manifest.

## D3 · Week 3 · Deliver the enriched datasets

- [ ] Map origin and destination airports to weather stations and add airport metadata. Join weather backward from the cutoff. Test actual report time, bucket completeness, lag, and missing or stale observations.
- [ ] Add holiday indicators and schedule-derived airport traffic. Build available rolling carrier and route statistics from completed events before subsampling. Enable prior-leg features only if the cutoff-time aircraft assignment and completion are defensible.
- [ ] Package Sets B and C with feature allowlists and availability documentation. Publish monthly and airport-level coverage, missingness, and row-count results.
- [ ] Review Oğuz’s Set A results for unexpected data patterns. Resolve row-ID or eligibility discrepancies before freezing dataset membership.

**M3 handoff.** Oğuz receives versioned A–C inputs with identical flight membership within each task, a data dictionary, and an availability audit.

## D4 · Week 4 · Freeze data and prepare the demo lookup

- [ ] Add regression checks for joins, boundary rows, time-zone conversion, history availability, and leakage from outcome columns. Record any cancellation timestamp limitation.
- [ ] Check FAA history and aircraft coverage. Provide a dated, cutoff-safe Set D with comparable coverage if feasible. Otherwise document the exclusion and confirm the scope decision with Oğuz.
- [ ] Build the historical flight lookup around the exact feature rows used for training and evaluation. Prepare normal, delayed, canceled, missing-weather, and unknown-ID demo cases.
- [ ] Freeze data snapshot hashes, split membership, configs, and quality reports. Review Oğuz’s validation manifest and agree on readiness before releasing the holdout for scoring.

**M4 handoff.** Oğuz receives the frozen dataset manifest, test data build or access instructions, and a flight lookup fixture for inference integration.

## D5 · Week 5 · Build the historical replay UI and document the data

- [ ] Implement the Streamlit view for historical flight lookup. Show scheduled departure, cutoff, weather availability, model version, and all three model outputs with the conditional delay wording.
- [ ] Integrate Oğuz’s prediction service and render a representative explanation. Verify normal and missing-weather cases and show a clear message for an unknown flight.
- [ ] Write report sections on sources, target construction, time alignment, feature design, quality results, and data limitations. Review the evaluation findings for source-related errors.

**M5 handoff.** Oğuz can launch the app and see the same outputs for a demo case as the prediction service returns directly.

## D6 · Week 6 · Verify and assemble the release

- [ ] Write acquisition and rebuild instructions. Validate a clean setup through a small end-to-end run, record runtime and coverage, and fix reproducibility issues in the data steps.
- [ ] Assemble the final report and submission package with Oğuz’s evaluation sections and artifact references. Verify licensing and attribution in the release materials.
- [ ] Prepare and present the data-methods walkthrough. Rehearse the full workflow with Oğuz and jointly sign off on the final submission.

**M6 evidence.** A clean-checkout rebuild, an assembled report and runbook, a working demo, and the agreed submission package.
