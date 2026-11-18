"""Thin LightningDataModule wrappers around ``geobench_v2`` datasets."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import lightning.pytorch as pl
from torch.utils.data import DataLoader

from satlabel.paths import data_dir

ALL_S2_BANDS = ("B01", "B02", "B03", "B04", "B05", "B06",
                "B07", "B08", "B8A", "B09", "B11", "B12")


class Benv2DataModule(pl.LightningDataModule):
    """LightningDataModule over :class:`geobench_v2.datasets.GeoBenchBENV2`.

    Samples are returned as ``{"image": [C,H,W], "label": [19]}`` with
    ``C = len(bands)`` (stacked, z-score normalized).
    """

    def __init__(
        self,
        root: Path | None = None,
        bands: Sequence[str] = ("B04", "B03", "B02"),
        batch_size: int = 128,
        eval_batch_size: int = 256,
        num_workers: int = 4,
        download: bool = False,
    ) -> None:
        super().__init__()
        self.root = Path(root) if root else data_dir() / "benv2"
        self.band_order = {"s2": list(bands)}
        self.batch_size = batch_size
        self.eval_batch_size = eval_batch_size
        self.num_workers = num_workers
        self.download = download

    def _dataset(self, split: str):
        from geobench_v2.datasets import GeoBenchBENV2

        return GeoBenchBENV2(
            root=self.root,
            split=split,
            band_order=self.band_order,
            return_stacked_image=True,
            download=self.download,
        )

    def setup(self, stage: str | None = None) -> None:
        if stage in (None, "fit"):
            self.train_ds = self._dataset("train")
            self.val_ds = self._dataset("validation")
        if stage in (None, "test"):
            self.test_ds = self._dataset("test")

    def _loader(self, ds, batch_size: int, shuffle: bool) -> DataLoader:
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_ds, self.batch_size, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_ds, self.eval_batch_size, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        return self._loader(self.test_ds, self.eval_batch_size, shuffle=False)
