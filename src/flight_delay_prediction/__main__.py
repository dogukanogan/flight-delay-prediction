"""Command-line entry point for building data and checking study settings."""

import argparse
import csv
from pathlib import Path
from zipfile import BadZipFile

from .data.study import load_study_config

DEFAULT_CONFIG = Path("configs/data/study.toml")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check_config = commands.add_parser("check-config", help="Validate the study settings.")
    check_config.add_argument("--config", type=Path, default=DEFAULT_CONFIG)

    ingest = commands.add_parser("ingest-kaggle", help="Stage a Kaggle ZIP as monthly Parquet.")
    ingest.add_argument("--archive", type=Path, required=True, help="Path to the Kaggle ZIP.")
    ingest.add_argument("--output", type=Path, required=True, help="New output directory.")
    ingest.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ingest.add_argument("--chunk-size", type=int, help="Maximum number of CSV rows per chunk.")

    schedule = commands.add_parser("build-set-a", help="Build typed schedule-only features.")
    schedule.add_argument("--staged", type=Path, required=True, help="Monthly Kaggle input directory.")
    schedule.add_argument("--airports", type=Path, required=True, help="Airport reference Parquet.")
    schedule.add_argument("--output", type=Path, required=True, help="New output directory.")
    schedule.add_argument("--config", type=Path, default=DEFAULT_CONFIG)

    labels = commands.add_parser("build-labels", help="Build typed labels matched to Set A features.")
    labels.add_argument("--staged", type=Path, required=True, help="Monthly Kaggle input directory.")
    labels.add_argument("--features", type=Path, required=True, help="Set A feature directory.")
    labels.add_argument("--output", type=Path, required=True, help="New output directory.")
    labels.add_argument("--config", type=Path, default=DEFAULT_CONFIG)

    baselines = commands.add_parser(
        "train-baselines", help="Fit Set A baselines on train and score validation."
    )
    baselines.add_argument("--features", type=Path, required=True, help="Set A feature directory.")
    baselines.add_argument("--labels", type=Path, required=True, help="Label directory with manifest.json.")
    baselines.add_argument("--output", type=Path, required=True, help="New output directory.")
    baselines.add_argument("--config", type=Path, default=DEFAULT_CONFIG)

    boosted = commands.add_parser(
        "train-boosted", help="Tune and fit CatBoost, LightGBM, and XGBoost on Set A."
    )
    boosted.add_argument("--features", type=Path, required=True, help="Set A feature directory.")
    boosted.add_argument("--labels", type=Path, required=True, help="Label directory with manifest.json.")
    boosted.add_argument("--output", type=Path, required=True, help="New output directory.")
    boosted.add_argument("--set-c-features", type=Path,
                         help="Set C directory from build-set-c. Adds calendar, traffic, and rolling columns.")
    boosted.add_argument("--regression-objective", choices=("squared", "absolute"), default="squared",
                         help="Loss for the delay-minutes regressors.")
    boosted.add_argument("--tasks", nargs="+", choices=("cancellation", "delay_15", "delay_minutes"),
                         help="Run only these tasks.")
    boosted.add_argument("--baselines", type=Path, help="Baseline run directory to compare against.")
    boosted.add_argument("--weather-features", type=Path,
                         help="Set B directory from build-set-b. Trains on feature set B instead of A.")
    boosted.add_argument("--families", nargs="+", choices=("catboost", "lightgbm", "xgboost"),
                         default=("catboost", "lightgbm", "xgboost"), help="Model families to run.")
    boosted.add_argument("--trials", type=int, default=12, help="Optuna trials per family and task.")
    boosted.add_argument("--tune-rows", type=int, default=300_000, help="Training rows used while tuning.")
    boosted.add_argument("--save-models", action="store_true",
                         help="Save fitted encoders and estimators for each task and family.")
    boosted.add_argument("--seed", type=int, default=42)
    boosted.add_argument("--config", type=Path, default=DEFAULT_CONFIG)

    boosted.add_argument("--set-d-features", type=Path, help="Set D directory: previous leg, delay tasks only.")

    bts = commands.add_parser("ingest-bts", help="Stage monthly BTS archives as typed Parquet.")
    bts.add_argument("--archives", type=Path, required=True, help="Directory of BTS monthly ZIP files.")
    bts.add_argument("--airports", type=Path, required=True, help="Airport reference Parquet.")
    bts.add_argument("--output", type=Path, required=True, help="New output directory.")
    bts.add_argument("--config", type=Path, default=DEFAULT_CONFIG)

    full = commands.add_parser("build-history-features", help="Build Set C v2 and Set D from the BTS history.")
    full.add_argument("--features", type=Path, required=True, help="Set A feature directory.")
    full.add_argument("--labels", type=Path, required=True, help="Label directory from build-labels.")
    full.add_argument("--history", type=Path, required=True, help="Directory from ingest-bts.")
    full.add_argument("--set-c-output", type=Path, required=True, help="New output directory.")
    full.add_argument("--set-d-output", type=Path, required=True, help="New output directory.")
    full.add_argument("--include-holdout", action="store_true", help="Also build 2023, which reads its outcomes.")
    full.add_argument("--prior-strength", type=float, default=10.0)
    full.add_argument("--outcome-lag-minutes", type=int, default=0)
    full.add_argument("--seed", type=int, default=42)
    full.add_argument("--config", type=Path, default=DEFAULT_CONFIG)

    set_c = commands.add_parser(
        "build-set-c", help="Build calendar, scheduled traffic, and rolling statistic columns.")
    set_c.add_argument("--features", type=Path, required=True, help="Set A feature directory.")
    set_c.add_argument("--labels", type=Path, required=True, help="Label directory from build-labels.")
    set_c.add_argument("--output", type=Path, required=True, help="New output directory.")
    set_c.add_argument("--prior-strength", type=float, default=10.0,
                       help="Rates behave as if this many flights at the 2019-2021 rate were added to each window.")
    set_c.add_argument("--include-holdout", action="store_true",
                       help="Also build 2023 partitions. Reads 2023 outcomes; use only for the frozen evaluation.")
    set_c.add_argument("--outcome-lag-minutes", type=int, default=0,
                       help="Treat every outcome as known this much later. A sensitivity check on the timing rule.")
    set_c.add_argument("--seed", type=int, default=42)
    set_c.add_argument("--config", type=Path, default=DEFAULT_CONFIG)

    freeze = commands.add_parser(
        "freeze-experiment",
        help="Refit the chosen models, calibrate, set thresholds on 2022, and write the freeze manifest.")
    freeze.add_argument("--runs", type=Path, nargs="+", required=True,
                        help="Boosted run directories to choose from. All must use the same feature set.")
    freeze.add_argument("--features", type=Path, required=True, help="Set A feature directory.")
    freeze.add_argument("--labels", type=Path, required=True, help="Label directory from build-labels.")
    freeze.add_argument("--weather-features", type=Path, help="Set B directory, if the runs used it.")
    freeze.add_argument("--set-c-features", type=Path, help="Set C directory, if the runs used it.")
    freeze.add_argument("--set-d-features", type=Path, help="Set D directory, if the runs used it.")
    freeze.add_argument("--output", type=Path, required=True, help="New output directory.")
    freeze.add_argument("--seed", type=int, default=42)
    freeze.add_argument("--allow-dirty", action="store_true",
                        help="Freeze from a working tree with uncommitted changes. Not for the final freeze.")
    freeze.add_argument("--config", type=Path, default=DEFAULT_CONFIG)

    score = commands.add_parser(
        "score-holdout", help="Score the frozen A, B, and C models once on 2023, or rehearse on 2022.")
    score.add_argument("--models", type=Path, nargs="+", required=True,
                       help="The three freeze-experiment output directories.")
    score.add_argument("--signed", type=Path, nargs="+", required=True,
                       help="The three reviewed freeze manifests, as committed under frozen/.")
    score.add_argument("--features", type=Path, required=True, help="Set A feature directory.")
    score.add_argument("--labels", type=Path, required=True, help="Label directory from build-labels.")
    score.add_argument("--weather-features", type=Path, required=True, help="Set B directory.")
    score.add_argument("--set-c-features", type=Path, required=True, help="Set C directory.")
    score.add_argument("--set-d-features", type=Path, help="Set D directory, if Set D models are given.")
    score.add_argument("--output", type=Path, required=True, help="New output directory.")
    score.add_argument("--rehearsal", action="store_true",
                       help="Run on 2022 to check the pipeline. Reads no 2023 row and needs no sign-off.")
    score.add_argument("--bootstrap", type=int, default=100, help="Day-level bootstrap resamples.")
    score.add_argument("--seed", type=int, default=42)
    score.add_argument("--config", type=Path, default=DEFAULT_CONFIG)

    set_b = commands.add_parser("build-set-b", help="Join cutoff-safe weather to the Set A features.")
    set_b.add_argument("--features", type=Path, required=True, help="Set A feature directory.")
    set_b.add_argument("--airports", type=Path, required=True, help="Airport reference Parquet.")
    set_b.add_argument("--weather", type=Path, required=True, help="Airport hourly weather Parquet.")
    set_b.add_argument("--output", type=Path, required=True, help="New output directory.")
    set_b.add_argument("--report-lag-minutes", type=int, default=0,
                       help="Extra delay between an observation time and its availability.")
    set_b.add_argument("--max-age-minutes", type=int, default=360)
    set_b.add_argument("--stale-after-minutes", type=int, default=120)
    set_b.add_argument("--config", type=Path, default=DEFAULT_CONFIG)

    compare = commands.add_parser(
        "compare-runs", help="Compare two boosted runs on the same validation flights."
    )
    compare.add_argument("--a", type=Path, required=True, help="Reference run directory.")
    compare.add_argument("--b", type=Path, required=True, help="Run directory to compare with it.")
    compare.add_argument("--output", type=Path, required=True, help="New output directory.")
    compare.add_argument("--bootstrap", type=int, default=100, help="Day-level bootstrap resamples.")
    compare.add_argument("--seed", type=int, default=42)
    compare.add_argument("--config", type=Path, default=DEFAULT_CONFIG)

    args = parser.parse_args()
    try:
        study = load_study_config(args.config)
        if args.command == "ingest-kaggle":
            from .data.kaggle import DEFAULT_CHUNK_SIZE, ingest_kaggle

            chunk_size = DEFAULT_CHUNK_SIZE if args.chunk_size is None else args.chunk_size
            report = ingest_kaggle(args.archive, args.output, study, chunk_size)
            print(
                f"Read {report['rows_read']:,} rows. Wrote {report['rows_written']:,} rows "
                f"across {report['months_written']} months. Rejected {report['rows_rejected']:,} rows."
            )
            print(f"Report: {args.output / 'ingest_report.json'}")
            return 0
        if args.command == "build-set-a":
            from .data.schedule import build_schedule_features

            report = build_schedule_features(args.staged, args.airports, args.output, study)
            print(
                f"Read {report['rows_read']:,} rows. Wrote {report['rows_written']:,} features. "
                f"Excluded {report['rows_excluded']:,} rows."
            )
            print(f"Report: {args.output / 'schedule_report.json'}")
            return 0
        if args.command == "build-labels":
            from .data.labels import build_labels

            report = build_labels(args.staged, args.features, args.output, study)
            print(f"Wrote {report['rows_written']:,} label rows matching the features.")
            print(f"Manifest: {args.output / 'manifest.json'}")
            return 0
        if args.command == "train-baselines":
            from .models.train_baselines import run_baselines

            manifest = run_baselines(args.features, args.labels, args.output)
            for task, summary in manifest["tasks"].items():
                print(f"{task}: {summary['train_eligible_count']:,} training rows")
            print(f"Metrics: {args.output / 'metrics.json'}")
            return 0
        if args.command == "train-boosted":
            from .models.train_boosted import run_boosted

            manifest = run_boosted(
                args.features, args.labels, args.output, args.trials, args.tune_rows,
                args.seed, args.baselines, families=tuple(args.families), weather=args.weather_features, set_c=args.set_c_features,
                regression_objective=args.regression_objective,
                only_tasks=tuple(args.tasks) if args.tasks else None, save_models=args.save_models,
                set_d=args.set_d_features,
            )
            for task, summary in manifest["tasks"].items():
                print(f"{task}: {summary['train_eligible_count']:,} training rows, "
                      f"{summary['trials_per_family']} trials per family")
            print(f"Metrics: {args.output / 'metrics.json'}")
            return 0
        if args.command == "freeze-experiment":
            from .models.freeze import MANIFEST_NAME, freeze_experiment

            manifest = freeze_experiment(args.runs, args.features, args.labels, args.output,
                                         args.weather_features, args.set_c_features, args.seed, args.allow_dirty,
                                         args.set_d_features)
            for task, entry in manifest["tasks"].items():
                extra = f", threshold {entry['threshold']:.4f}, scores {entry['scores_used']}" if "threshold" in entry else ""
                print(f"{task}: {entry['family']} from {entry['run']}{extra}")
            print(f"Manifest: {args.output / MANIFEST_NAME} (status {manifest['status']})")
            return 0
        if args.command == "score-holdout":
            from .evaluation.holdout import score_holdout

            result = score_holdout(
                args.models, args.signed, args.features, args.labels, args.weather_features,
                args.set_c_features, args.output, args.rehearsal, args.bootstrap, args.seed, args.set_d_features)
            print(f"{result['run']}: scored {', '.join(result['tasks'])}")
            print(f"Results: {args.output / 'results.json'}")
            return 0
        if args.command == "ingest-bts":
            from .data.bts import ingest_bts

            report = ingest_bts(args.archives, args.airports, args.output, study)
            print(f"{report['rows']:,} flights across {len(report['months'])} months.")
            return 0
        if args.command == "build-history-features":
            from .data.full_history import build_history_features

            report = build_history_features(
                args.features, args.labels, args.history, args.set_c_output, args.set_d_output,
                args.include_holdout, args.prior_strength, seed=args.seed,
                outcome_lag_minutes=args.outcome_lag_minutes, holdout_start=study.splits["test"].start)
            print(f"{report['set_c']['rows']:,} flights; {report['set_d']['linked_share']:.1%} have a linked "
                  f"previous leg; {report['set_c']['point_in_time_rows_checked']:,} rows recounted.")
            return 0
        if args.command == "build-set-c":
            from .data.set_c import build_set_c

            report = build_set_c(args.features, args.labels, args.output, args.include_holdout,
                                 args.prior_strength, seed=args.seed,
                                 outcome_lag_minutes=args.outcome_lag_minutes)
            print(f"{report['rows']:,} flights, {len(report['model_inputs'])} columns, "
                  f"{report['point_in_time_rows_checked']:,} rows checked against a brute-force recount.")
            print(f"Report: {args.output / 'set_c_report.json'}")
            return 0
        if args.command == "build-set-b":
            from .data.weather import build_weather_features

            report = build_weather_features(
                args.features, args.airports, args.weather, args.output,
                args.report_lag_minutes, args.max_age_minutes, args.stale_after_minutes,
            )
            print(
                f"{report['rows']:,} flights. Origin weather matched {report['origin_matched']:,}, "
                f"destination {report['destination_matched']:,}, both {report['both_matched']:,}."
            )
            print(f"Report: {args.output / 'weather_report.json'}")
            return 0
        if args.command == "compare-runs":
            from .evaluation.compare import compare_runs

            result = compare_runs(args.a, args.b, args.output, args.bootstrap, args.seed)
            for row in result["rows"]:
                print(f"{row['task']:14} {row['family']:9} {row['window']:24} "
                      f"{row['metric']:3} {row['a']:.4f} -> {row['b']:.4f} ({row['difference']:+.4f})"
                      + (f" CI [{row['ci_low']:+.4f}, {row['ci_high']:+.4f}]" if row.get("ci_low") is not None else ""))
            print(f"Comparison: {args.output / 'comparison.json'}")
            return 0
    except (OSError, ValueError, csv.Error, BadZipFile) as error:
        commands.choices[args.command].error(str(error))

    print(f"Prediction cutoff is {study.cutoff_minutes} minutes before departure.")
    for name, window in study.splits.items():
        print(f"{name}: {window.start} through {window.end}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
