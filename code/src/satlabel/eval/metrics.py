"""Multi-label classification metrics (reBEN convention).

Macro/micro Average Precision (mAP) plus F1 and F2 scores at a fixed
decision threshold, following the BigEarthNet / reBEN evaluation setup
(Clasen et al., 2025).
"""

from torchmetrics import MetricCollection
from torchmetrics.classification import (
    MultilabelAveragePrecision,
    MultilabelF1Score,
    MultilabelFBetaScore,
)


def build_metrics(num_classes: int, threshold: float = 0.5) -> MetricCollection:
    """Return the standard SatLabel multi-label metric collection."""
    return MetricCollection(
        {
            "mAP_micro": MultilabelAveragePrecision(
                num_labels=num_classes, average="micro"
            ),
            "mAP_macro": MultilabelAveragePrecision(
                num_labels=num_classes, average="macro"
            ),
            "F1_micro": MultilabelF1Score(
                num_labels=num_classes, threshold=threshold, average="micro"
            ),
            "F1_macro": MultilabelF1Score(
                num_labels=num_classes, threshold=threshold, average="macro"
            ),
            "F2_micro": MultilabelFBetaScore(
                num_labels=num_classes,
                beta=2.0,
                threshold=threshold,
                average="micro",
            ),
            "F2_macro": MultilabelFBetaScore(
                num_labels=num_classes,
                beta=2.0,
                threshold=threshold,
                average="macro",
            ),
        }
    )


def compute_multilabel_metrics(
    scores, targets, num_classes: int, threshold: float = 0.5
) -> dict[str, float]:
    """One-shot metrics on score (proba) and multi-hot target tensors."""
    metrics = build_metrics(num_classes, threshold)
    result = metrics(scores, targets.int())
    return {k: float(v) for k, v in result.items()}
