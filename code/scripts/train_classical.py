#!/usr/bin/env python3
"""Train a classical ML baseline (Random Forest or XGBoost) on BENv2.

Model family is selected by ``model.type`` in the YAML config
(``random_forest`` | ``xgboost``). Features are the shared spectral
statistics + band indices from :mod:`satlabel.models.rf_baseline`.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from satlabel.datamodules import ALL_S2_BANDS
from satlabel.eval.metrics import compute_multilabel_metrics
from satlabel.eval.results_log import append_resultats_csv
from satlabel.models.rf_baseline import (
    extract_features,
    positive_class_scores,
    unnormalize_s2,
)
from satlabel.paths import data_dir, results_csv


def build_model(cfg: dict, seed: int):
    mtype = cfg["model"].get("type", "random_forest")
    if mtype == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(
            n_estimators=cfg["model"].get("n_estimators", 300),
            max_depth=cfg["model"].get("max_depth"),
            n_jobs=cfg["model"].get("n_jobs", -1),
            random_state=seed,
        )
    if mtype == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=cfg["model"].get("n_estimators", 300),
            max_depth=cfg["model"].get("max_depth", 8),
            learning_rate=cfg["model"].get("learning_rate", 0.1),
            subsample=cfg["model"].get("subsample", 0.9),
            colsample_bytree=cfg["model"].get("colsample_bytree", 0.9),
            tree_method=cfg["model"].get("tree_method", "hist"),
            device=cfg["model"].get("device", "cpu"),
            n_jobs=cfg["model"].get("n_jobs", -1),
            random_state=seed,
        )
    raise ValueError(f"unknown model.type: {mtype}")


def model_scores(model, X: np.ndarray) -> np.ndarray:
    """P(y=1) per label, handling sklearn list-style and xgboost ndarray."""
    proba = model.predict_proba(X)
    if isinstance(proba, np.ndarray):
        if proba.ndim == 3:
            return proba[:, :, 1]  # xgboost multi-output: [N, n_labels, 2]
        if proba.ndim == 2:
            return proba  # xgboost multi-output binary: positive probs
    return positive_class_scores(model, X)


def load_split(root: Path, split: str, batch_size: int, num_workers: int,
               dataset_cls, max_samples: int | None = None):
    ds = dataset_cls(
        root=root, split=split, band_order={"s2": list(ALL_S2_BANDS)},
        return_stacked_image=True,
    )
    loader = DataLoader(ds, batch_size=batch_size, num_workers=num_workers)
    feats, targets = [], []
    seen = 0
    for batch in loader:
        raw = unnormalize_s2(batch["image"], dataset_cls)
        feats.append(extract_features(raw))
        targets.append(batch["label"].numpy())
        seen += len(batch["label"])
        if max_samples and seen >= max_samples:
            break
    return np.concatenate(feats)[:max_samples], np.concatenate(targets)[:max_samples]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--max-train-samples", type=int, default=None)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    root = Path(cfg["data"].get("root") or data_dir() / "benv2")
    num_workers = cfg["data"].get("num_workers", 4)
    batch_size = cfg["data"].get("eval_batch_size", 256)

    from geobench_v2.datasets import GeoBenchBENV2

    t0 = time.perf_counter()
    X_train, y_train = load_split(
        root, "train", batch_size, num_workers, GeoBenchBENV2,
        max_samples=args.max_train_samples,
    )
    prep_hours = (time.perf_counter() - t0) / 3600.0
    print(f"features: {X_train.shape}, labels: {y_train.shape} "
          f"(extraction {prep_hours * 60:.1f} min)")

    model = build_model(cfg, cfg.get("seed", 42))
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_min = (time.perf_counter() - t0) / 60.0
    print(f"fit done in {train_min:.1f} min")

    X_test, y_test = load_split(root, "test", batch_size, num_workers,
                                GeoBenchBENV2)
    t0 = time.perf_counter()
    scores = model_scores(model, X_test)
    infer_s = time.perf_counter() - t0
    imgs_par_s = len(X_test) / infer_s

    metrics = compute_multilabel_metrics(
        torch.tensor(scores), torch.tensor(y_test), num_classes=y_test.shape[1]
    )
    print("test metrics:", {k: round(v, 4) for k, v in metrics.items()})
    print(f"inference: {imgs_par_s:.0f} img/s")

    append_resultats_csv(
        results_csv(),
        methode=cfg["run"]["methode"],
        famille="classique",
        dataset="BigEarthNetV2",
        subset=cfg["run"]["subset"],
        metriques_qualite=metrics,
        params_M=cfg["run"].get("params_M", "n/a"),
        vram_Go=cfg["run"].get("vram_Go", 0),
        tps_train_min=train_min,
        imgs_par_s=imgs_par_s,
        heures_prep=prep_hours,
        env=cfg["run"]["env"],
        notes=cfg["run"]["notes"],
    )
    print(f"row appended -> {results_csv()}")


if __name__ == "__main__":
    main()
