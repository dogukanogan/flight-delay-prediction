"""Build typed label tables that join one-to-one with the Set A features."""

import hashlib
import json
import math
import platform
import subprocess
from datetime import datetime, timezone
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from .fixture import SET_A_COLUMNS
from .kaggle import REQUIRED_COLUMNS
from .schedule import FEATURE_SCHEMA, resolve_source_rows
from .study import StudyConfig

DELAY_THRESHOLD_MINUTES = 15

LABEL_SCHEMA = pa.schema([
    pa.field("flight_id", pa.string(), nullable=False),
    pa.field("cancelled", pa.int8()),
    pa.field("departure_delay_minutes", pa.float64()),
    pa.field("diverted", pa.int8()),
    pa.field("cancellation_eligible", pa.bool_(), nullable=False),
    pa.field("delay_eligible", pa.bool_(), nullable=False),
    pa.field("delay_15_target", pa.int8()),
    pa.field("nonnegative_delay_target_minutes", pa.float64()),
])


def parse_flag(value) -> int | None:
    """Return 0 or 1 for a binary source flag, otherwise null."""
    number = parse_number(value)
    return int(number) if number in (0.0, 1.0) else None


def parse_number(value) -> float | None:
    """Return a finite float, otherwise null."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def label_row(flight_id: str, row: dict) -> dict:
    """Apply the schedule data contract target rules to one source row."""
    cancelled = parse_flag(row["CANCELLED"])
    delay = parse_number(row["DEP_DELAY"])
    delay_eligible = cancelled == 0 and delay is not None
    return {
        "flight_id": flight_id,
        "cancelled": cancelled,
        "departure_delay_minutes": delay,
        "diverted": parse_flag(row["DIVERTED"]),
        "cancellation_eligible": cancelled is not None,
        "delay_eligible": delay_eligible,
        "delay_15_target": int(delay >= DELAY_THRESHOLD_MINUTES) if delay_eligible else None,
        "nonnegative_delay_target_minutes": max(0.0, delay) if delay_eligible else None,
    }


def build_labels(staged: Path, features: Path, output: Path, study: StudyConfig) -> dict:
    """Publish one label partition for every Set A feature partition.

    A source flight without a retained feature row stays excluded. A feature
    row without a source label row is a validation failure and nothing is
    published.
    """
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}. Choose a new output directory.")
    partitions = sorted(staged.glob("service_month=*/flights.parquet"))
    if not partitions:
        raise ValueError(f"No monthly flights.parquet files found in {staged}.")
    feature_report = features / "schedule_report.json"
    if not feature_report.is_file():
        raise ValueError(f"{features} is not a Set A build: schedule_report.json is missing.")

    expected_months = set(json.loads(feature_report.read_text(encoding="utf-8"))["rows_by_service_month"])
    staged_months = {path.parent.name.removeprefix("service_month=") for path in partitions}
    if not expected_months <= staged_months:
        missing = ", ".join(sorted(expected_months - staged_months))
        raise ValueError(f"Staged data lacks months present in the features: {missing}.")

    totals = Counter()
    split_counts = Counter()
    eligible = {split: Counter() for split in ("train", "validation", "test")}
    skipped = Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as scratch:
        result = Path(scratch) / "result"
        result.mkdir()
        for partition in partitions:
            month = partition.parent.name.removeprefix("service_month=")
            if month not in expected_months:
                skipped["month_without_features"] += pq.ParquetFile(partition).metadata.num_rows
                continue
            parquet = pq.ParquetFile(partition)
            missing = REQUIRED_COLUMNS.difference(parquet.schema_arrow.names)
            if missing:
                raise ValueError(f"{partition}: missing columns: {', '.join(sorted(missing))}.")
            raw = parquet.read().to_pylist()
            totals["rows_read"] += len(raw)

            splits = _feature_splits(features, month)
            labels = {split: [] for split in set(splits.values())}
            reasons = Counter()

            def record_exclusion(_source_row, _flight_id, reason):
                reasons[reason] += 1

            for key, _first, row in resolve_source_rows(raw, month, record_exclusion):
                split = splits.pop(key.flight_id, None)
                if split is None:
                    skipped["no_retained_feature_row"] += 1
                    continue
                labels[split].append(label_row(key.flight_id, row))
            if splits:
                sample = sorted(splits)[:3]
                raise ValueError(
                    f"{month}: {len(splits)} feature flight IDs have no label row, e.g. {sample}."
                )
            skipped.update(reasons)

            for split, rows in labels.items():
                directory = result / f"split={split}" / f"service_month={month}"
                directory.mkdir(parents=True)
                pq.write_table(
                    pa.Table.from_pylist(rows, schema=LABEL_SCHEMA), directory / "labels.parquet"
                )
                split_counts[split] += len(rows)
                counts = eligible[split]
                for row in rows:
                    counts["cancellation"] += row["cancellation_eligible"]
                    counts["delay_15"] += row["delay_eligible"]
                    counts["delay_minutes"] += row["delay_eligible"]
                    counts["cancelled_positive"] += row["cancelled"] == 1
                    counts["delay_15_positive"] += row["delay_15_target"] == 1
                    counts["cancelled_with_recorded_delay"] += (
                        row["cancelled"] == 1 and row["departure_delay_minutes"] is not None
                    )
                    counts["diverted"] += row["diverted"] == 1
            del raw, labels

        report = {
            "delay_threshold_minutes": DELAY_THRESHOLD_MINUTES,
            "rows_read": totals["rows_read"],
            "rows_written": sum(split_counts.values()),
            "rows_by_split": dict(split_counts),
            "source_rows_not_labeled": dict(skipped),
            "task_counts_by_split": {split: dict(counts) for split, counts in eligible.items()},
        }
        (result / "labels_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        manifest = _build_manifest(staged, features, result, report, study)
        (result / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        result.rename(output)
    report["manifest"] = manifest
    return report


def _schema_description(schema: pa.Schema) -> dict:
    return {field.name: f"{field.type}{'' if field.nullable else ' not null'}" for field in schema}


def _build_manifest(staged, features, labels, report, study) -> dict:
    feature_report = json.loads((features / "schedule_report.json").read_text(encoding="utf-8"))
    ingest_path = staged / "ingest_report.json"
    ingest = json.loads(ingest_path.read_text(encoding="utf-8")) if ingest_path.is_file() else {}
    # Every partition on both sides is checked for the one-to-one ID match
    # before the checksums are recorded.
    files = {}
    for side, root, name in (("features", features, "features.parquet"), ("labels", labels, "labels.parquet")):
        for path in sorted(root.glob(f"split=*/service_month=*/{name}")):
            files[f"{side}/{path.relative_to(root).as_posix()}"] = file_sha256(path)
    feature_keys = {k.removeprefix("features/") for k in files if k.startswith("features/")}
    label_keys = {k.removeprefix("labels/") for k in files if k.startswith("labels/")}
    if {k.replace("features.parquet", "labels.parquet") for k in feature_keys} != label_keys:
        raise ValueError("Feature and label partitions differ by split or month.")
    for key in sorted(label_keys):
        feature_ids = pq.read_table(
            features / key.replace("labels.parquet", "features.parquet"), columns=["flight_id"]
        ).column("flight_id").to_pylist()
        label_ids = pq.read_table(labels / key, columns=["flight_id"]).column("flight_id").to_pylist()
        if len(set(label_ids)) != len(label_ids) or set(label_ids) != set(feature_ids) or len(label_ids) != len(feature_ids):
            raise ValueError(f"{key}: label flight IDs do not match the feature flight IDs.")
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "build": {"python": platform.python_version(), "git_commit": _git_commit()},
        "source": {
            "archive_name": ingest.get("archive_name"),
            "archive_sha256": ingest.get("archive_sha256"),
            "csv_member": ingest.get("csv_member"),
            "staged_rows_read": ingest.get("rows_read"),
            "staged_rows_rejected": ingest.get("rows_rejected"),
            "airport_reference": feature_report.get("airport_reference"),
            "airport_reference_sha256": feature_report.get("airport_reference_sha256"),
        },
        "prediction_cutoff_minutes": study.cutoff_minutes,
        "splits": {
            name: {"start": window.start.isoformat(), "end": window.end.isoformat()}
            for name, window in study.splits.items()
        },
        "model_input_allowlist": list(SET_A_COLUMNS),
        "feature_schema": _schema_description(FEATURE_SCHEMA),
        "label_schema": _schema_description(LABEL_SCHEMA),
        "feature_rows_by_split": feature_report["rows_by_split"],
        "label_rows_by_split": report["rows_by_split"],
        "feature_exclusions_by_reason": feature_report["exclusions_by_reason"],
        "source_rows_not_labeled": report["source_rows_not_labeled"],
        "task_counts_by_split": report["task_counts_by_split"],
        "delay_threshold_minutes": DELAY_THRESHOLD_MINUTES,
        "file_sha256": files,
    }


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _feature_splits(features: Path, month: str) -> dict[str, str]:
    """Map every feature flight ID for a month to its split."""
    splits = {}
    for path in sorted(features.glob(f"split=*/service_month={month}/features.parquet")):
        split = path.parent.parent.name.removeprefix("split=")
        for flight_id in pq.ParquetFile(path).read(columns=["flight_id"]).column("flight_id").to_pylist():
            if flight_id in splits:
                raise ValueError(f"{month}: duplicate feature flight ID {flight_id}.")
            splits[flight_id] = split
    return splits


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
