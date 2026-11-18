"""Normalized logging of benchmark runs into ``benchmark/resultats.csv``.

Column order is fixed by the project workflow (``/sat-research
benchmark-log``); helpers also capture compute costs (train time, peak
VRAM, parameter count, inference throughput).
"""

from __future__ import annotations

import csv
import time
from contextlib import contextmanager
from datetime import date
from pathlib import Path

import torch

COLUMNS = [
    "date",
    "methode",
    "famille",
    "dataset",
    "subset",
    "metriques_qualite",
    "params_M",
    "vram_Go",
    "tps_train_min",
    "imgs_par_s",
    "heures_prep",
    "env",
    "notes",
]


def format_metrics(metrics: dict[str, float]) -> str:
    return ";".join(f"{k}={v:.4f}" for k, v in metrics.items())


def count_params_m(module: torch.nn.Module) -> float:
    """Trainable parameter count in millions."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad) / 1e6


def reset_peak_vram() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def peak_vram_gb() -> float | None:
    if not torch.cuda.is_available():
        return None
    return torch.cuda.max_memory_allocated() / 1e9


@contextmanager
def timed():
    """Context manager yielding a callable returning elapsed minutes."""
    start = time.perf_counter()
    yield lambda: (time.perf_counter() - start) / 60.0


def append_resultats_csv(csv_path: Path, **row) -> Path:
    """Append one normalized line to ``resultats.csv`` (header auto-created).

    Keyword arguments match :data:`COLUMNS`; ``metriques_qualite`` accepts a
    dict and is serialized as ``k=v;k=v``. Unknown keys are ignored.
    """
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    record = {col: "" for col in COLUMNS}
    record["date"] = date.today().isoformat()
    for key, value in row.items():
        if key not in record:
            continue
        if key == "metriques_qualite" and isinstance(value, dict):
            value = format_metrics(value)
        if isinstance(value, float):
            value = f"{value:.4f}"
        record[key] = str(value) if value is not None else ""

    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(record)
    return csv_path
