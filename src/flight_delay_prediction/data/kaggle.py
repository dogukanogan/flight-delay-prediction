"""Stage raw Kaggle flight records as monthly Parquet partitions."""

import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import date
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.parquet as pq

from .study import StudyConfig

DEFAULT_CHUNK_SIZE = 100_000
REQUIRED_COLUMNS = {
    "FL_DATE", "DOT_CODE", "FL_NUMBER", "ORIGIN", "DEST", "CRS_DEP_TIME",
    "CRS_ELAPSED_TIME", "DISTANCE", "CANCELLED", "DEP_DELAY", "DIVERTED",
}


def ingest_kaggle(
    archive: Path,
    output: Path,
    study: StudyConfig,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> dict:
    """Read the ZIP and publish monthly partitions only after a complete run."""
    if chunk_size < 1:
        raise ValueError("Chunk size must be positive.")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}. Choose a new output directory.")

    with archive.open("rb") as source:
        checksum = hashlib.file_digest(source, "sha256").hexdigest()
        source.seek(0)
        with ZipFile(source) as files:
            members = [item for item in files.infolist() if item.filename.lower().endswith(".csv")]
            if len(members) != 1:
                raise ValueError("The Kaggle ZIP must contain exactly one CSV file.")
            member = members[0]
            with files.open(member) as raw, io.TextIOWrapper(
                raw, encoding="utf-8-sig", newline=""
            ) as text:
                reader = csv.reader(text, strict=True)
                header = next(reader, [])
                if len(header) != len(set(header)) or any(not name.strip() for name in header):
                    raise ValueError("The CSV header contains a blank or duplicate column name.")
                missing = REQUIRED_COLUMNS.difference(header)
                if missing:
                    raise ValueError(f"Missing required CSV columns: {', '.join(sorted(missing))}.")

                output.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as scratch:
                    staging = Path(scratch) / "result"
                    staging.mkdir()
                    report = _write_partitions(reader, header, staging, study, chunk_size)
                    report.update(
                        archive_name=archive.name,
                        archive_sha256=checksum,
                        csv_member=member.filename,
                        columns=header,
                    )
                    (staging / "ingest_report.json").write_text(
                        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                    )
                    staging.rename(output)
    return report


def _write_partitions(reader, header, staging, study, chunk_size):
    schema = pa.schema([pa.field(name, pa.string()) for name in header])
    date_index = header.index("FL_DATE")
    month_counts = Counter()
    reject_counts = Counter()
    rows_read = 0
    writers = {}

    with ExitStack() as stack:
        rejects_file = stack.enter_context(
            (staging / "rejected_rows.csv").open("w", encoding="utf-8", newline="")
        )
        rejects = csv.writer(rejects_file)
        rejects.writerow(["source_record", "reason"])

        while chunk := list(islice(reader, chunk_size)):
            groups = defaultdict(list)
            for record, row in enumerate(chunk, start=rows_read + 1):
                month, reason = _partition_key(row, len(header), date_index, study)
                if reason:
                    reject_counts[reason] += 1
                    rejects.writerow([record, reason])
                else:
                    groups[month].append(row)
            rows_read += len(chunk)

            for month, rows in groups.items():
                if month not in writers:
                    partition = staging / f"service_month={month}"
                    partition.mkdir()
                    writers[month] = stack.enter_context(
                        pq.ParquetWriter(partition / "flights.parquet", schema)
                    )
                columns = [
                    pa.array((value or None for value in column), type=pa.string())
                    for column in zip(*rows)
                ]
                writers[month].write_table(pa.Table.from_arrays(columns, schema=schema))
                month_counts[month] += len(rows)

    return {
        "rows_read": rows_read,
        "rows_written": sum(month_counts.values()),
        "rows_rejected": sum(reject_counts.values()),
        "months_written": len(month_counts),
        "rows_by_service_month": dict(month_counts),
        "rejections_by_reason": dict(reject_counts),
    }


def _partition_key(row, column_count, date_index, study):
    if len(row) != column_count:
        return None, "wrong_column_count"
    raw_date = row[date_index]
    try:
        service_date = date.fromisoformat(raw_date)
    except ValueError:
        return None, "invalid_service_date"
    if raw_date != service_date.isoformat():
        return None, "invalid_service_date"
    if study.split_for(service_date) is None:
        return None, "outside_study_window"
    return raw_date[:7], None
