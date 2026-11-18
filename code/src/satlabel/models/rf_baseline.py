"""Random Forest baseline on spectral statistics and band indices.

Features per patch: per-band mean + std over the 12 Sentinel-2 bands plus
NDVI, NDWI (McFeeters) and NDBI — 27 features total. Multi-label
predictions come from scikit-learn's native multi-output random forest.
"""

from __future__ import annotations

import numpy as np
import torch

from satlabel.datamodules import ALL_S2_BANDS

_FEATURE_BANDS = ALL_S2_BANDS


def unnormalize_s2(images: torch.Tensor, dataset_cls) -> torch.Tensor:
    """Invert the z-score normalization of a stacked [N, C, H, W] S2 batch.

    ``images`` channels must follow :data:`ALL_S2_BANDS` order; the band
    statistics are taken from ``GeoBenchBENV2.normalization_stats``.
    """
    stats = dataset_cls.normalization_stats
    means = torch.tensor([stats["means"][b] for b in _FEATURE_BANDS],
                         dtype=images.dtype, device=images.device)
    stds = torch.tensor([stats["stds"][b] for b in _FEATURE_BANDS],
                        dtype=images.dtype, device=images.device)
    return images * stds[None, :, None, None] + means[None, :, None, None]


def extract_features(images: torch.Tensor | np.ndarray) -> np.ndarray:
    """Compute the 27-dim feature vector for each patch.

    ``images``: raw reflectance, ``[N, 12, H, W]`` in :data:`ALL_S2_BANDS`
    order. Returns ``[N, 27]`` float32.
    """
    if isinstance(images, torch.Tensor):
        images = images.cpu().numpy()
    images = images.astype(np.float64)
    means = images.mean(axis=(2, 3))
    stds = images.std(axis=(2, 3))

    idx = {b: i for i, b in enumerate(_FEATURE_BANDS)}

    def ratio_mean(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return ((a - b) / (a + b + 1e-6)).mean(axis=(1, 2))

    ndvi = ratio_mean(images[:, idx["B08"]], images[:, idx["B04"]])
    ndwi = ratio_mean(images[:, idx["B03"]], images[:, idx["B08"]])
    ndbi = ratio_mean(images[:, idx["B11"]], images[:, idx["B08"]])

    feats = np.concatenate(
        [means, stds, ndvi[:, None], ndwi[:, None], ndbi[:, None]], axis=1
    )
    return feats.astype(np.float32)


def positive_class_scores(model, X: np.ndarray) -> np.ndarray:
    """Return P(y=1) per label for a multi-output sklearn forest.

    Handles labels that are constant in the training data (a single
    ``classes_`` entry) by returning 0 for the absent positive class.
    """
    probas = model.predict_proba(X)
    scores = np.zeros((X.shape[0], len(probas)), dtype=np.float64)
    for i, p in enumerate(probas):
        classes = list(model.classes_[i])
        scores[:, i] = p[:, classes.index(1)] if 1 in classes else 0.0
    return scores
