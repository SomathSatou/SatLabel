"""LightningModule for multi-label scene classification (timm backbones)."""

from __future__ import annotations

import lightning.pytorch as pl
import timm
import torch
import torch.nn as nn

from satlabel.eval.metrics import build_metrics


class MultiLabelClassifier(pl.LightningModule):
    """timm model + BCEWithLogitsLoss for BigEarthNet v2 multi-label."""

    def __init__(
        self,
        model_name: str = "resnet50",
        num_classes: int = 19,
        pretrained: bool = True,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
        img_size: int | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        kwargs: dict = {}
        if img_size:
            kwargs["img_size"] = img_size
        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes,
            in_chans=3,
            **kwargs,
        )
        self.criterion = nn.BCEWithLogitsLoss()
        self.val_metrics = build_metrics(num_classes)
        self.test_metrics = build_metrics(num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def _shared_step(self, batch: dict, stage: str) -> torch.Tensor:
        x, y = batch["image"], batch["label"].float()
        logits = self.model(x)
        loss = self.criterion(logits, y)
        self.log(
            f"{stage}/loss",
            loss,
            on_step=stage == "train",
            on_epoch=True,
            prog_bar=stage != "test",
        )
        if stage != "train":
            getattr(self, f"{stage}_metrics").update(
                torch.sigmoid(logits.detach()), y.int()
            )
        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, "val")

    def test_step(self, batch, batch_idx):
        return self._shared_step(batch, "test")

    def _log_metrics(self, stage: str) -> None:
        metrics = getattr(self, f"{stage}_metrics")
        result = metrics.compute()
        metrics.reset()
        self.log_dict(
            {f"{stage}/{k}": v for k, v in result.items()},
            prog_bar=stage == "val",
        )

    def on_validation_epoch_end(self) -> None:
        self._log_metrics("val")

    def on_test_epoch_end(self) -> None:
        self._log_metrics("test")

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.trainer.max_epochs
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}
