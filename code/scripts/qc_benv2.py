#!/usr/bin/env python3
"""QC of the local BigEarthNet v2 (GeoBench-2) subset.

Reports per-split sample counts and label distribution, checks the class
scheme against the expected 19 reBEN classes, and renders a grid of RGB
samples to ``data/benv2/qc/``.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from satlabel.datamodules import ALL_S2_BANDS
from satlabel.paths import data_dir

RGB_BANDS = ("B04", "B03", "B02")
NUM_SAMPLE_TILES = 12


def _dataset(root: Path, split: str):
    from geobench_v2.datasets import GeoBenchBENV2

    return GeoBenchBENV2(
        root=root,
        split=split,
        band_order={"s2": list(ALL_S2_BANDS)},
        return_stacked_image=True,
    )


def unnormalize(images: torch.Tensor, stats: dict) -> torch.Tensor:
    means = torch.tensor([stats["means"][b] for b in ALL_S2_BANDS],
                         dtype=images.dtype)[:, None, None]
    stds = torch.tensor([stats["stds"][b] for b in ALL_S2_BANDS],
                        dtype=images.dtype)[:, None, None]
    return images * stds + means


def rgb_uint8(image: torch.Tensor, stats: dict) -> np.ndarray:
    """Normalized stacked image -> uint8 RGB for display."""
    raw = unnormalize(image, stats)
    idx = [ALL_S2_BANDS.index(b) for b in RGB_BANDS]
    rgb = raw[idx].permute(1, 2, 0).numpy()
    return np.clip(rgb / 3000.0 * 255.0, 0, 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=data_dir() / "benv2")
    parser.add_argument("--out", type=Path, default=None,
                        help="QC output dir (default: <root>/qc)")
    args = parser.parse_args()
    out_dir = args.out or args.root / "qc"
    out_dir.mkdir(parents=True, exist_ok=True)

    from geobench_v2.datasets import GeoBenchBENV2

    stats = GeoBenchBENV2.normalization_stats
    label_names = list(GeoBenchBENV2.label_names)
    print(f"num_classes={len(label_names)} (expected 19)")

    tiles: list[np.ndarray] = []
    titles: list[str] = []
    for split in ("train", "validation", "test"):
        ds = _dataset(args.root, split)
        loader = DataLoader(ds, batch_size=256, num_workers=4)
        counts = torch.zeros(len(label_names), dtype=torch.long)
        n = 0
        for batch in loader:
            counts += batch["label"].sum(dim=0)
            n += batch["label"].shape[0]
            if split == "train" and len(tiles) < NUM_SAMPLE_TILES:
                for i in range(min(NUM_SAMPLE_TILES - len(tiles), batch["image"].shape[0])):
                    tiles.append(rgb_uint8(batch["image"][i], stats))
                    pos = [label_names[j] for j in batch["label"][i].nonzero().flatten().tolist()]
                    titles.append("\n".join(pos[:2]) + ("..." if len(pos) > 2 else ""))
        print(f"{split}: {n} samples")
        hist_path = out_dir / f"labels_hist_{split}.png"
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar(range(len(label_names)), counts.numpy())
        ax.set_xticks(range(len(label_names)))
        ax.set_xticklabels(label_names, rotation=60, ha="right", fontsize=7)
        ax.set_ylabel("positives")
        ax.set_title(f"Label distribution — {split} ({n} samples)")
        fig.tight_layout()
        fig.savefig(hist_path, dpi=120)
        plt.close(fig)
        print(f"  histogram -> {hist_path}")

    fig, axes = plt.subplots(3, 4, figsize=(12, 10))
    for ax, tile, title in zip(axes.flat, tiles, titles):
        ax.imshow(tile)
        ax.set_title(title, fontsize=6)
        ax.axis("off")
    fig.suptitle("BigEarthNet v2 (GeoBench-2) — RGB samples (train)")
    fig.tight_layout()
    sample_path = out_dir / "samples_rgb.png"
    fig.savefig(sample_path, dpi=120)
    plt.close(fig)
    print(f"RGB grid -> {sample_path}")


if __name__ == "__main__":
    main()
