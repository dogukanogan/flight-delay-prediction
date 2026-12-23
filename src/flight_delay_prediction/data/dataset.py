"""Load matched Set A features and labels. The test split is opt-in."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

DEVELOPMENT_SPLITS = ("train", "validation")
ALL_SPLITS = DEVELOPMENT_SPLITS + ("test",)


def load_split(features: Path, labels: Path, split: str, allow_holdout: bool = False) -> pa.Table:
    """Return features joined one-to-one with labels for one split.

    The January-August 2023 holdout is reserved for the frozen evaluation, so
    the test split requires allow_holdout=True.
    """
    if split not in ALL_SPLITS:
        raise ValueError(f"Unknown split {split!r}.")
    if split == "test" and not allow_holdout:
        raise PermissionError("The test split is reserved for the frozen final evaluation.")

    tables = []
    for path in sorted(features.glob(f"split={split}/service_month=*/features.parquet")):
        label_path = labels / path.relative_to(features).with_name("labels.parquet")
        feature_table = _sorted(pq.read_table(path))
        label_table = _sorted(pq.read_table(label_path))
        if not feature_table.column("flight_id").equals(label_table.column("flight_id")):
            raise ValueError(f"{path}: feature and label flight IDs differ.")
        for name in label_table.column_names[1:]:
            feature_table = feature_table.append_column(name, label_table.column(name))
        tables.append(feature_table)
    if not tables:
        raise ValueError(f"No {split} partitions found in {features}.")
    return pa.concat_tables(tables)


def load_development(features: Path, labels: Path) -> pa.Table:
    """Return train and validation rows only."""
    return pa.concat_tables(load_split(features, labels, split) for split in DEVELOPMENT_SPLITS)


def read_manifest(labels: Path) -> dict:
    return json.loads((labels / "manifest.json").read_text(encoding="utf-8"))


def _sorted(table: pa.Table) -> pa.Table:
    return table.take(pc.sort_indices(table, [("flight_id", "ascending")]))


def weather_inputs(weather: Path) -> list[str]:
    """Names of the Set B columns that may be model inputs, from the weather report."""
    return _report_inputs(weather / "weather_report.json")


def set_c_inputs(set_c: Path) -> list[str]:
    """Names of the Set C columns that may be model inputs, from the Set C report."""
    return _report_inputs(set_c / "set_c_report.json")


def attach_weather(table: pa.Table, weather: Path, split: str) -> tuple[pa.Table, list[str]]:
    """Append the Set B model inputs, cast to float64, to a joined feature and label table.

    Rows are matched on flight_id. Every flight must have exactly one weather row.
    """
    return _attach(table, weather, split, "weather.parquet", weather_inputs(weather), "weather")


def attach_set_c(table: pa.Table, set_c: Path, split: str) -> tuple[pa.Table, list[str]]:
    """Append the Set C model inputs, cast to float64, matched on flight_id."""
    return _attach(table, set_c, split, "set_c.parquet", set_c_inputs(set_c), "Set C")


def set_d_inputs(set_d: Path) -> list[str]:
    """Names of the previous-leg columns that may be model inputs, from the Set D report."""
    return _report_inputs(set_d / "set_d_report.json")


def attach_set_d(table: pa.Table, set_d: Path, split: str) -> tuple[pa.Table, list[str]]:
    """Append the Set D inputs plus prior_link, which says whether Set D applies to a flight."""
    names = set_d_inputs(set_d)
    table, _ = _attach(table, set_d, split, "set_d.parquet", [*names, "prior_link"], "Set D")
    return table, names


def linked_only(table: pa.Table) -> pa.Table:
    """The flights with a usable previous leg, the only ones the Set D models see."""
    return table.filter(pc.equal(table.column("prior_link"), 1.0))


def _report_inputs(path: Path) -> list[str]:
    return list(json.loads(path.read_text(encoding="utf-8"))["model_inputs"])


def _attach(table, directory, split, filename, names, label) -> tuple[pa.Table, list[str]]:
    parts = [
        pq.read_table(path, columns=["flight_id", *names])
        for path in sorted(directory.glob(f"split={split}/service_month=*/{filename}"))
    ]
    if not parts:
        raise ValueError(f"No {split} {label} partitions found in {directory}.")
    extra = _sorted(pa.concat_tables(parts))
    base = _sorted(table)
    if not base.column("flight_id").equals(extra.column("flight_id")):
        raise ValueError(f"{split}: {label} flight IDs do not match the feature flight IDs.")
    for name in names:
        base = base.append_column(name, extra.column(name).cast(pa.float64()))
    return base, names
