"""Training & evaluation CLI for Resilience Lens building damage models (CPU-friendly).

Saves best model checkpoint and honest per-class IoU/F1 + confusion matrix JSON to ``outputs/``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import load_config, resolve_project_path
from src.data.xbd_dataset import XBDCropDataset
from src.models.damage_models import build_damage_model
from src.models.losses import CombinedDamageLoss
from src.models.metrics import compute_confusion_matrix, metrics_from_confusion_matrix


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: CombinedDamageLoss,
    device: torch.device,
    num_classes: int = 5,
    ignore_index: int = 255,
) -> tuple[float, dict[str, Any]]:
    """Run evaluation on a DataLoader and return (avg_loss, metrics_dict)."""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)

    for batch in loader:
        x = batch["image"].to(device)
        dmg_y = batch["damage_mask"].to(device)
        bld_y = batch["building_mask"].to(device)

        out = model(x)
        loss = criterion(
            out["damage_logits"],
            dmg_y,
            out.get("building_logits"),
            bld_y,
        )
        total_loss += float(loss.item())
        n_batches += 1

        preds = torch.argmax(out["damage_logits"], dim=1).cpu().numpy()
        targets = dmg_y.cpu().numpy()
        cm += compute_confusion_matrix(preds, targets, num_classes=num_classes, ignore_index=ignore_index)

    avg_loss = total_loss / max(1, n_batches)
    metrics = metrics_from_confusion_matrix(cm)
    return avg_loss, metrics


def train_and_evaluate(
    model_type: str = "unet",
    quick: bool = False,
    epochs: int | None = None,
    batch_size: int | None = None,
    lr: float | None = None,
) -> dict[str, Any]:
    """Train Model A (U-Net) or Model B (SegFormer-b0) and evaluate on held-out test events."""
    data_cfg = load_config("data")["xbd"]
    model_cfg = load_config("model")
    tcfg = model_cfg["training"]
    lcfg = model_cfg["loss"]

    seed = int(tcfg["seed"])
    set_seed(seed)

    n_epochs = epochs if epochs is not None else int(tcfg["epochs_quick"] if quick else tcfg["epochs"])
    bs = batch_size if batch_size is not None else int(tcfg["batch_size"])
    learning_rate = lr if lr is not None else float(tcfg["learning_rate"])
    ignore_idx = int(data_cfg.get("ignore_index", 255))
    num_classes = int(data_cfg["num_classes"])

    train_ds = XBDCropDataset("train", quick=quick, augment=True)
    val_ds = XBDCropDataset("val", quick=quick, augment=False)
    test_ds = XBDCropDataset("test", quick=quick, augment=False)

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=int(tcfg["num_workers"]))
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=int(tcfg["num_workers"]))
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=int(tcfg["num_workers"]))

    device = torch.device("cpu")
    model = build_damage_model(model_type, model_cfg).to(device)
    criterion = CombinedDamageLoss(
        num_classes=num_classes,
        focal_gamma=float(lcfg["focal_gamma"]),
        focal_weight=float(lcfg["focal_weight"]),
        dice_weight=float(lcfg["dice_weight"]),
        building_loss_weight=float(lcfg["building_loss_weight"]),
        class_weights=list(lcfg["class_weights"]),
        ignore_index=ignore_idx,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=float(tcfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, n_epochs), eta_min=learning_rate * 0.05
    )

    out_dir = resolve_project_path(model_cfg["outputs"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "quick" if quick else "full"
    ckpt_path = out_dir / f"{model_type}_{tag}_best.pt"
    metrics_path = out_dir / f"{model_type}_{tag}_metrics.json"

    best_score = -1.0
    history: list[dict[str, Any]] = []
    start_time = time.time()

    print(
        f"Training {model_type} ({tag}): train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}, "
        f"epochs={n_epochs}, batch_size={bs}, pretrained={getattr(model, 'used_pretrained', False)}"
    )

    for epoch in range(1, n_epochs + 1):
        model.train()
        running_loss = 0.0
        steps = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{n_epochs} [{model_type}]", leave=False):
            x = batch["image"].to(device)
            dmg_y = batch["damage_mask"].to(device)
            bld_y = batch["building_mask"].to(device)

            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out["damage_logits"], dmg_y, out.get("building_logits"), bld_y)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item())
            steps += 1

        train_loss = running_loss / max(1, steps)
        scheduler.step()
        val_loss, val_metrics = evaluate_model(model, val_loader, criterion, device, num_classes, ignore_idx)

        # Checkpoint selection based on damage-class macro F1 (classes 1..4) + macro IoU
        score = 0.5 * val_metrics["damage_macro_f1"] + 0.5 * val_metrics["macro_iou"]
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_macro_iou": val_metrics["macro_iou"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_damage_macro_f1": val_metrics["damage_macro_f1"],
            }
        )
        print(
            f"Epoch {epoch:02d}/{n_epochs:02d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_mIoU={val_metrics['macro_iou']:.4f} | val_dmg_mF1={val_metrics['damage_macro_f1']:.4f}"
        )

        if score >= best_score:
            best_score = score
            torch.save(
                {
                    "model_type": model_type,
                    "epoch": epoch,
                    "state_dict": model.state_dict(),
                    "used_pretrained": getattr(model, "used_pretrained", False),
                    "val_metrics": val_metrics,
                },
                ckpt_path,
            )

    elapsed_sec = round(time.time() - start_time, 1)

    # Load best checkpoint for final held-out test evaluation
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    test_loss, test_metrics = evaluate_model(model, test_loader, criterion, device, num_classes, ignore_idx)

    report = {
        "model_type": model_type,
        "mode": tag,
        "used_pretrained": getattr(model, "used_pretrained", False),
        "epochs_trained": n_epochs,
        "best_epoch": int(ckpt["epoch"]),
        "training_seconds": elapsed_sec,
        "dataset_sizes": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        "split_events": data_cfg["split_events"],
        "checkpoint_path": str(ckpt_path),
        "history": history,
        "test_loss": round(test_loss, 4),
        "test_metrics": test_metrics,
    }
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== Test Results ({model_type}, {tag}, {elapsed_sec}s) ===")
    print(f"Overall Acc: {test_metrics['overall_accuracy']:.4f} | Macro IoU: {test_metrics['macro_iou']:.4f} | Damage Macro F1: {test_metrics['damage_macro_f1']:.4f}")
    for cls_name, stats in test_metrics["per_class"].items():
        print(f"  {cls_name:<15} IoU={stats['iou']:.4f}  F1={stats['f1']:.4f}  (px={stats['support_px']})")
    print(f"Saved checkpoint -> {ckpt_path}")
    print(f"Saved metrics    -> {metrics_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train xBD building damage segmentation model on CPU.")
    parser.add_argument("--model", default="unet", choices=["unet", "segformer"], help="Model architecture.")
    parser.add_argument("--quick", action="store_true", help="Train on ~200 crops for fast testing.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    args = parser.parse_args()

    train_and_evaluate(
        model_type=args.model,
        quick=args.quick,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
