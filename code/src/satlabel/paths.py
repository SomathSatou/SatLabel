"""Project path helpers (vault root, data dir, benchmark files)."""

import os
from pathlib import Path


def project_root() -> Path:
    """Return the SatLabel project root (the directory containing ``code/``).

    Can be overridden with the ``SATLABEL_ROOT`` environment variable.
    """
    env = os.environ.get("SATLABEL_ROOT")
    if env:
        return Path(env)
    # src/satlabel/paths.py -> satlabel -> src -> code -> SatLabel
    return Path(__file__).resolve().parents[3]


def data_dir() -> Path:
    return project_root() / "data"


def benchmark_dir() -> Path:
    return project_root() / "benchmark"


def results_csv() -> Path:
    return benchmark_dir() / "resultats.csv"


def logs_dir() -> Path:
    return benchmark_dir() / "logs"
