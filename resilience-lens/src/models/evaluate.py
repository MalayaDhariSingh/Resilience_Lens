"""Held-out xBD evaluation: overall, per-event, per-class metrics and confusion image."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.config import load_config, resolve_project_path
from src.models.metrics import compute_confusion_matrix, metrics_from_confusion_matrix
from src.models.predict import load_trained_model, predict_pair


def evaluate_held_out(checkpoint: Path | None = None, quick: bool = False) -> dict:
    data_cfg = load_config("data")["xbd"]
    out_dir = resolve_project_path(load_config("model")["outputs"]["dir"])
    pdir = resolve_project_path(data_cfg["processed_dir"])
    manifest = pdir / ("manifest_quick.csv" if quick else "manifest_full.csv")
    df = pd.read_csv(manifest)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    model, mtype = load_trained_model(checkpoint)

    cms = []
    true_counts = np.zeros(5, dtype=np.int64)
    pred_counts = np.zeros(5, dtype=np.int64)
    per_event = {}
    event_rows = defaultdict(list)
    for _, row in test_df.iterrows():
        pre = np.asarray(Image.open(pdir / row["pre_path"]).convert("RGB"))
        post = np.asarray(Image.open(pdir / row["post_path"]).convert("RGB"))
        gt = np.asarray(Image.open(pdir / row["mask_path"]), dtype=np.uint8)
        pred = predict_pair(model, pre, post)["pred_mask"]
        cm = compute_confusion_matrix(pred, gt, num_classes=5, ignore_index=255)
        cms.append(cm)
        valid = gt != 255
        true_counts += np.bincount(gt[valid].ravel(), minlength=5)
        pred_counts += np.bincount(pred[valid].ravel(), minlength=5)
        event_rows[str(row["event"])].append(cm)

    overall_cm = np.sum(cms, axis=0)
    overall = metrics_from_confusion_matrix(overall_cm)
    for event, event_cms in event_rows.items():
        per_event[event] = metrics_from_confusion_matrix(np.sum(event_cms, axis=0))

    report = {
        "model_type": mtype,
        "mode": "quick" if quick else "full",
        "held_out_events": sorted(event_rows),
        "n_test_crops": len(test_df),
        "class_distribution_pixels": {
            "true": {name: int(true_counts[i]) for i, name in enumerate(["background", "no-damage", "minor-damage", "major-damage", "destroyed"])},
            "predicted": {name: int(pred_counts[i]) for i, name in enumerate(["background", "no-damage", "minor-damage", "major-damage", "destroyed"])},
        },
        "overall": overall,
        "per_event": per_event,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    names = ["background", "no-damage", "minor-damage", "major-damage", "destroyed"]
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    im = ax.imshow(overall_cm, cmap="Blues")
    ax.set_xticks(range(5), names, rotation=35, ha="right")
    ax.set_yticks(range(5), names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Held-Out Test Confusion Matrix (ASSUMPTION: pixel-level)")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{overall_cm[i, j]:,}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    print(json.dumps(report, indent=2))
    print(f"Saved outputs/metrics.json and {out_dir / 'confusion_matrix.png'}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained xBD model on held-out test events.")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    evaluate_held_out(args.checkpoint, args.quick)


if __name__ == "__main__":
    main()
