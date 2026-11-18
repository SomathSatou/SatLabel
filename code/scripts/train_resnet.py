#!/usr/bin/env python3
"""Train a timm classifier (ResNet-50 by default) on BigEarthNet v2."""

import argparse
import time
from pathlib import Path

import lightning.pytorch as pl
import yaml
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.loggers import TensorBoardLogger

from satlabel.datamodules import Benv2DataModule
from satlabel.eval.results_log import (
    append_resultats_csv,
    count_params_m,
    peak_vram_gb,
    reset_peak_vram,
)
from satlabel.models.multilabel_classifier import MultiLabelClassifier
from satlabel.paths import data_dir, logs_dir, results_csv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fast-dev-run", action="store_true",
                        help="Single batch smoke test")
    parser.add_argument("--max-epochs", type=int, default=None)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    pl.seed_everything(cfg.get("seed", 42), workers=True)

    dm = Benv2DataModule(
        root=cfg["data"].get("root") or data_dir() / "benv2",
        bands=cfg["data"]["bands"],
        batch_size=cfg["data"]["batch_size"],
        eval_batch_size=cfg["data"].get("eval_batch_size", 256),
        num_workers=cfg["data"].get("num_workers", 4),
    )
    model = MultiLabelClassifier(
        model_name=cfg["model"]["name"],
        num_classes=cfg["model"]["num_classes"],
        pretrained=cfg["model"].get("pretrained", True),
        lr=cfg["model"]["lr"],
        weight_decay=cfg["model"]["weight_decay"],
        img_size=cfg["model"].get("img_size"),
    )

    run_name = cfg["run"]["methode"]
    logger = TensorBoardLogger(save_dir=str(logs_dir()), name=run_name)
    callbacks = [
        ModelCheckpoint(monitor="val/mAP_macro", mode="max", save_top_k=1),
        LearningRateMonitor(logging_interval="epoch"),
    ]
    patience = cfg["trainer"].get("early_stop_patience")
    if patience:
        callbacks.append(
            EarlyStopping(monitor="val/mAP_macro", mode="max", patience=patience)
        )

    trainer = pl.Trainer(
        max_epochs=args.max_epochs or cfg["trainer"]["max_epochs"],
        precision=cfg["trainer"].get("precision", "bf16-mixed"),
        accelerator="gpu",
        devices=1,
        logger=logger,
        callbacks=callbacks,
        fast_dev_run=args.fast_dev_run,
        log_every_n_steps=20,
    )

    if args.fast_dev_run:
        trainer.fit(model, datamodule=dm)
        print("fast_dev_run OK")
        return

    reset_peak_vram()
    t0 = time.perf_counter()
    trainer.fit(model, datamodule=dm)
    train_min = (time.perf_counter() - t0) / 60.0

    t0 = time.perf_counter()
    trainer.test(model, datamodule=dm, ckpt_path="best")
    n_test = len(dm.test_ds)
    imgs_par_s = n_test / (time.perf_counter() - t0)

    metrics = {
        k.replace("test/", ""): float(v)
        for k, v in trainer.callback_metrics.items()
        if k.startswith("test/") and k != "test/loss"
    }
    print("test metrics:", {k: round(v, 4) for k, v in metrics.items()})

    append_resultats_csv(
        results_csv(),
        methode=run_name,
        famille="classification",
        dataset="BigEarthNetV2",
        subset=cfg["run"]["subset"],
        metriques_qualite=metrics,
        params_M=count_params_m(model),
        vram_Go=peak_vram_gb(),
        tps_train_min=train_min,
        imgs_par_s=imgs_par_s,
        heures_prep=cfg["run"].get("heures_prep", 0),
        env=cfg["run"]["env"],
        notes=cfg["run"]["notes"],
    )
    print(f"row appended -> {results_csv()}")


if __name__ == "__main__":
    main()
