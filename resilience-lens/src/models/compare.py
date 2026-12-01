"""Compare saved Phase 2 damage model evaluation JSONs and plot per-class F1 / IoU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import load_config, resolve_project_path


def load_metrics_reports(outputs_dir: Path) -> list[dict[str, Any]]:
    """Load all ``*_metrics.json`` files from ``outputs_dir``."""
    reports: list[dict[str, Any]] = []
    for p in sorted(outputs_dir.glob("*_metrics.json")):
        reports.append(json.loads(p.read_text(encoding="utf-8")))
    return reports


def plot_model_comparison(reports: list[dict[str, Any]], out_png: Path) -> None:
    """Save a grouped bar chart of per-class F1 across evaluated models."""
    if not reports:
        return
    classes = list(reports[0]["test_metrics"]["per_class"].keys())
    x = np.arange(len(classes))
    width = 0.8 / max(1, len(reports))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, rep in enumerate(reports):
        label = f"{rep['model_type']} ({rep['mode']})"
        f1s = [rep["test_metrics"]["per_class"][c]["f1"] for c in classes]
        ax.bar(x + i * width, f1s, width=width, label=label)

    ax.set_xticks(x + width * (len(reports) - 1) / 2)
    ax.set_xticklabels(classes, rotation=15)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("F1 Score")
    ax.set_title("Building Damage Segmentation — Per-Class Test F1 (Event-Disjoint)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare damage model metrics in outputs/.")
    parser.add_argument("--outputs-dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir = args.outputs_dir or resolve_project_path(load_config("model")["outputs"]["dir"])
    reports = load_metrics_reports(out_dir)
    if not reports:
        print(f"No *_metrics.json files found in {out_dir}")
        return

    print(f"{'Model':<20} | {'Acc':>6} | {'mIoU':>6} | {'mF1':>6} | {'DmgF1':>6} | {'Time(s)':>7}")
    print("-" * 68)
    for rep in reports:
        tm = rep["test_metrics"]
        name = f"{rep['model_type']}({rep['mode']})"
        print(
            f"{name:<20} | {tm['overall_accuracy']:>6.4f} | {tm['macro_iou']:>6.4f} | "
            f"{tm['macro_f1']:>6.4f} | {tm['damage_macro_f1']:>6.4f} | {rep['training_seconds']:>7.1f}"
        )

    chart_path = out_dir / "model_comparison_f1.png"
    plot_model_comparison(reports, chart_path)
    print(f"Saved comparison chart -> {chart_path}")


if __name__ == "__main__":
    main()
