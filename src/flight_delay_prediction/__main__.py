"""Command-line entry point for project checks."""

import argparse
from pathlib import Path

from .data.study import load_study_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check_config = commands.add_parser("check-config", help="Validate the study settings.")
    check_config.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data/study.toml"),
        help="Path to the study TOML file.",
    )
    args = parser.parse_args()

    try:
        study = load_study_config(args.config)
    except (OSError, ValueError) as error:
        check_config.error(str(error))

    print(f"Prediction cutoff is {study.cutoff_minutes} minutes before departure.")
    for name, window in study.splits.items():
        print(f"{name}: {window.start} through {window.end}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
