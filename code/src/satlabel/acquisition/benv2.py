"""Acquisition of the BigEarthNet v2 subset redistributed by GeoBench-2.

The GeoBench-2 ``m-bigearthnetv2`` dataset ships as a single ``.tortilla``
archive (~9.1 GB, 28 000 patches, S1 + S2, 19-class CLC multi-label) hosted
on Hugging Face under ``aialliance/benv2``. Splits are GeoBench-2's own
train/validation/test splits and differ from the official reBEN splits.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

SPLITS = ("train", "validation", "test")
TORTILLA_NAME = "geobench_benv2.tortilla"
TORTILLA_SHA256 = "821c2f429c3e85c158c758bbb215bf61170a2451a11284efaf0f89cef97e468a"


def _dataset_class():
    from geobench_v2.datasets import GeoBenchBENV2

    return GeoBenchBENV2


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def find_tortilla(root: Path) -> Path | None:
    for candidate in (root / TORTILLA_NAME, *root.rglob(TORTILLA_NAME)):
        if candidate.is_file():
            return candidate
    return None


def download(root: Path) -> Path:
    """Download the tortilla archive into ``root`` and verify its checksum."""
    root.mkdir(parents=True, exist_ok=True)
    cls = _dataset_class()
    cls(root=root, split="train", download=True)
    tortilla = find_tortilla(root)
    if tortilla is None:
        raise FileNotFoundError(f"{TORTILLA_NAME} not found under {root}")
    digest = sha256_file(tortilla)
    if digest != TORTILLA_SHA256:
        raise ValueError(f"sha256 mismatch: {digest} != {TORTILLA_SHA256}")
    return tortilla


def census(root: Path) -> dict[str, int]:
    """Return the number of samples per split."""
    cls = _dataset_class()
    return {split: len(cls(root=root, split=split)) for split in SPLITS}


def write_manifest(root: Path) -> Path:
    tortilla = find_tortilla(root)
    manifest = {
        "dataset": "m-bigearthnetv2",
        "source": "GeoBench-2 / aialliance benv2 (Hugging Face)",
        "license": "CDLA-Permissive-1.0 (annotations) + Copernicus open (imagery)",
        "tortilla": str(tortilla) if tortilla else None,
        "sha256": sha256_file(tortilla) if tortilla else None,
        "splits": census(root),
        "num_classes": 19,
        "note": "GeoBench-2 splits differ from the official reBEN splits.",
    }
    out = root / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out
