"""Evaluate damage segmentation robustness across cloud coverage levels (0% to 60%).

Compares:
  (1) Clean images (baseline)
  (2) Clouded images with no occlusion handling
  (3) Clouded images with occlusion detection + hot-deck spatial imputation
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.cloud.impute import impute_occluded_damage
from src.cloud.simulate import apply_synthetic_clouds
from src.config import load_config, resolve_project_path
from src.models.metrics import compute_confusion_matrix, metrics_from_confusion_matrix
from src.models.predict import load_trained_model, predict_pair


def evaluate_cloud_robustness(
    checkpoint_path: Path | None = None,
    n_crops: int = 100,
    quick: bool = False,
) -> dict[str, Any]:
    """Run clean vs clouded vs imputed evaluation across configured cloud coverage levels."""
    data_cfg = load_config("data")["xbd"]
    cloud_cfg = load_config("cloud")["cloud"]
    model_cfg = load_config("model")

    processed_dir = resolve_project_path(data_cfg["processed_dir"])
    manifest = processed_dir / ("manifest_quick.csv" if quick else "manifest_full.csv")
    df = pd.read_csv(manifest)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    if n_crops > 0 and len(test_df) > n_crops:
        # Deterministic subsample containing buildings
        bldg_df = test_df[(test_df["px_1"] + test_df["px_2"] + test_df["px_3"] + test_df["px_4"]) > 100]
        if len(bldg_df) >= n_crops:
            test_df = bldg_df.iloc[:n_crops].reset_index(drop=True)
        else:
            test_df = test_df.iloc[:n_crops].reset_index(drop=True)

    model, mtype = load_trained_model(checkpoint_path)
    coverages = [float(c) for c in cloud_cfg["coverage_levels"]]
    base_seed = int(cloud_cfg["seed"])

    # Precompute cloud-free building probabilities from (pre, pre) once per crop (no ground-truth leakage)
    pre_bld_probs: list[np.ndarray] = []
    crops_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Pre-disaster building ref", leave=False):
        pre = np.asarray(Image.open(processed_dir / row["pre_path"]).convert("RGB"))
        post = np.asarray(Image.open(processed_dir / row["post_path"]).convert("RGB"))
        gt = np.asarray(Image.open(processed_dir / row["mask_path"]), dtype=np.uint8)
        crops_cache.append((pre, post, gt))
        pre_ref = predict_pair(model, pre, pre)
        pre_bld_probs.append(pre_ref["building_prob"])

    results_rows: list[dict[str, Any]] = []

    for cov in coverages:
        cm_raw = np.zeros((5, 5), dtype=np.int64)
        cm_imp = np.zeros((5, 5), dtype=np.int64)

        for idx, (pre, post, gt) in enumerate(
            tqdm(crops_cache, total=len(crops_cache), desc=f"Cloud eval cov={int(cov * 100)}%", leave=False)
        ):
            if cov <= 0.0:
                post_in = post
            else:
                post_in, _ = apply_synthetic_clouds(post, coverage=cov, seed=base_seed + idx)

            pred = predict_pair(model, pre, post_in)
            cm_raw += compute_confusion_matrix(pred["pred_mask"], gt, num_classes=5, ignore_index=255)

            if cov <= 0.0:
                cm_imp += compute_confusion_matrix(pred["pred_mask"], gt, num_classes=5, ignore_index=255)
            else:
                imp = impute_occluded_damage(
                    post_in,
                    pred["probs"],
                    pred["building_prob"],
                    pre_building_prob=pre_bld_probs[idx],
                )
                cm_imp += compute_confusion_matrix(imp["imputed_mask"], gt, num_classes=5, ignore_index=255)

        m_raw = metrics_from_confusion_matrix(cm_raw)
        m_imp = metrics_from_confusion_matrix(cm_imp)

        # Also compute building-only accuracy (classes 1..4) so improvements aren't drowned out by background
        bld_acc_raw = float(np.diag(cm_raw)[1:].sum() / max(1, cm_raw[1:].sum()))
        bld_acc_imp = float(np.diag(cm_imp)[1:].sum() / max(1, cm_imp[1:].sum()))

        results_rows.append(
            {
                "coverage_pct": int(round(cov * 100)),
                "no_handling_acc": m_raw["overall_accuracy"],
                "no_handling_mIoU": m_raw["macro_iou"],
                "no_handling_dmg_mF1": m_raw["damage_macro_f1"],
                "no_handling_bld_acc": round(bld_acc_raw, 4),
                "imputed_acc": m_imp["overall_accuracy"],
                "imputed_mIoU": m_imp["macro_iou"],
                "imputed_dmg_mF1": m_imp["damage_macro_f1"],
                "imputed_bld_acc": round(bld_acc_imp, 4),
            }
        )

    out_dir = resolve_project_path(model_cfg["outputs"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    res_df = pd.DataFrame(results_rows)
    res_df.to_csv(out_dir / "cloud_eval_table.csv", index=False)

    payload = {
        "model_type": mtype,
        "n_test_crops": len(test_df),
        "note": "Simplified approximation of Abuoliem et al. (Scientific Reports 2026), not an exact reproduction.",
        "results": results_rows,
    }
    (out_dir / "cloud_eval_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Save accuracy & damage macro F1 vs cloud coverage chart
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    covs = res_df["coverage_pct"]

    axes[0].plot(covs, res_df["no_handling_acc"], "o--", label="Clouded (No Handling)")
    axes[0].plot(covs, res_df["imputed_acc"], "s-", label="Clouded + Spatial Imputation")
    axes[0].set_title("Overall Accuracy vs Cloud Coverage")
    axes[0].set_xlabel("Cloud Coverage (%)")
    axes[0].set_ylabel("Overall Pixel Accuracy")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(covs, res_df["no_handling_dmg_mF1"], "o--", label="Clouded (No Handling)")
    axes[1].plot(covs, res_df["imputed_dmg_mF1"], "s-", label="Clouded + Spatial Imputation")
    axes[1].set_title("Damage Macro F1 vs Cloud Coverage")
    axes[1].set_xlabel("Cloud Coverage (%)")
    axes[1].set_ylabel("Damage Macro F1 (Classes 1–4)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_dir / "cloud_robustness_curve.png", dpi=150)
    plt.close(fig)

    print("\n=== Cloud Robustness Evaluation ===")
    print(res_df.to_string(index=False))
    print(f"\nSaved table -> {out_dir / 'cloud_eval_table.csv'}")
    print(f"Saved chart -> {out_dir / 'cloud_robustness_curve.png'}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate cloud robustness and spatial imputation.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint path (defaults to best available).")
    parser.add_argument("--n-crops", type=int, default=80, help="Number of test crops to evaluate.")
    parser.add_argument("--quick", action="store_true", help="Use quick manifest (35 test crops).")
    args = parser.parse_args()
    evaluate_cloud_robustness(checkpoint_path=args.checkpoint, n_crops=args.n_crops, quick=args.quick)


if __name__ == "__main__":
    main()
