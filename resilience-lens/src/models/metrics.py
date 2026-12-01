"""Segmentation evaluation metrics: per-class IoU, per-class F1, macro averages, and confusion matrix."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.models import DAMAGE_CLASS_NAMES


def compute_confusion_matrix(
    preds: np.ndarray,
    targets: np.ndarray,
    num_classes: int = 5,
    ignore_index: int = 255,
) -> np.ndarray:
    """Accumulate ``(num_classes, num_classes)`` confusion matrix (rows=true, cols=pred)."""
    mask = (targets != ignore_index) & (targets >= 0) & (targets < num_classes)
    t = targets[mask].astype(np.int64)
    p = preds[mask].astype(np.int64)
    idx = t * num_classes + p
    cm = np.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    return cm


def metrics_from_confusion_matrix(
    cm: np.ndarray,
    class_names: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Compute per-class IoU, per-class F1, overall accuracy, and macro metrics."""
    names = class_names or DAMAGE_CLASS_NAMES
    num_classes = cm.shape[0]
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    support = cm.sum(axis=1).astype(np.int64)

    per_class: dict[str, dict[str, float | int]] = {}
    ious: list[float] = []
    f1s: list[float] = []
    damage_f1s: list[float] = []

    for c in range(num_classes):
        denom_iou = tp[c] + fp[c] + fn[c]
        iou = float(tp[c] / denom_iou) if denom_iou > 0 else 0.0
        denom_f1 = 2.0 * tp[c] + fp[c] + fn[c]
        f1 = float((2.0 * tp[c]) / denom_f1) if denom_f1 > 0 else 0.0
        precision = float(tp[c] / (tp[c] + fp[c])) if (tp[c] + fp[c]) > 0 else 0.0
        recall = float(tp[c] / (tp[c] + fn[c])) if (tp[c] + fn[c]) > 0 else 0.0

        label = names.get(c, str(c))
        per_class[label] = {
            "class_id": c,
            "iou": round(iou, 4),
            "f1": round(f1, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "support_px": int(support[c]),
        }
        ious.append(iou)
        f1s.append(f1)
        if c >= 1:
            damage_f1s.append(f1)

    total_px = float(cm.sum())
    overall_acc = float(tp.sum() / total_px) if total_px > 0 else 0.0

    return {
        "overall_accuracy": round(overall_acc, 4),
        "macro_iou": round(float(np.mean(ious)), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "damage_macro_f1": round(float(np.mean(damage_f1s)), 4) if damage_f1s else 0.0,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }
