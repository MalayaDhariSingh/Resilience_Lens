"""Inference utilities for trained building damage segmentation models."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.config import load_config, resolve_project_path
from src.data.xbd_dataset import encode_pre_post_pair
from src.models import DAMAGE_CLASS_NAMES
from src.models.damage_models import build_damage_model


def load_trained_model(checkpoint_path: Path | None = None, model_type: str | None = None) -> tuple[torch.nn.Module, str]:
    """Load a trained damage checkpoint from ``outputs/``.

    If ``checkpoint_path`` is omitted, searches for full then quick checkpoints.
    """
    model_cfg = load_config("model")
    out_dir = resolve_project_path(model_cfg["outputs"]["dir"])

    if checkpoint_path is None:
        candidates = [
            out_dir / "unet_full_best.pt",
            out_dir / "segformer_full_best.pt",
            out_dir / "unet_quick_best.pt",
            out_dir / "segformer_quick_best.pt",
        ]
        for cand in candidates:
            if cand.exists():
                checkpoint_path = cand
                break
    if checkpoint_path is None or not checkpoint_path.exists():
        raise FileNotFoundError(
            f"No trained checkpoint found in {out_dir}. Run `python -m src.models.train` first."
        )

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    mtype = model_type or ckpt.get("model_type", "unet")
    model = build_damage_model(mtype, model_cfg, try_pretrained=False)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model, mtype


@torch.no_grad()
def predict_pair(
    model: torch.nn.Module,
    pre_rgb: np.ndarray,
    post_rgb: np.ndarray,
) -> dict[str, np.ndarray]:
    """Run CPU inference on a single ``(H, W, 3)`` uint8 pre/post pair.

    Supports both 256x256 crops and larger images (tiled cleanly in 256x256 patches).
    Returns:
        - ``pred_mask``: ``(H, W)`` uint8 predicted class IDs (0..4)
        - ``probs``: ``(5, H, W)`` float32 softmax probabilities
        - ``building_prob``: ``(H, W)`` float32 building footprint probability
    """
    h, w, _ = pre_rgb.shape
    model.eval()

    if h == 256 and w == 256:
        x = encode_pre_post_pair(pre_rgb, post_rgb).unsqueeze(0)
        out = model(x)
        probs = F.softmax(out["damage_logits"], dim=1).squeeze(0).cpu().numpy()
        bld_prob = torch.sigmoid(out["building_logits"]).squeeze(0).squeeze(0).cpu().numpy()
        return {
            "pred_mask": np.argmax(probs, axis=0).astype(np.uint8),
            "probs": probs.astype(np.float32),
            "building_prob": bld_prob.astype(np.float32),
        }

    # Tile arbitrary sizes in 256x256 blocks
    probs_full = np.zeros((5, h, w), dtype=np.float32)
    bld_full = np.zeros((h, w), dtype=np.float32)
    counts = np.zeros((h, w), dtype=np.float32)

    tile = 256
    ys = list(range(0, max(1, h - tile + 1), tile))
    xs = list(range(0, max(1, w - tile + 1), tile))
    if ys[-1] + tile < h:
        ys.append(h - tile)
    if xs[-1] + tile < w:
        xs.append(w - tile)

    for y in ys:
        for x0 in xs:
            pre_crop = pre_rgb[y : y + tile, x0 : x0 + tile]
            post_crop = post_rgb[y : y + tile, x0 : x0 + tile]
            inp = encode_pre_post_pair(pre_crop, post_crop).unsqueeze(0)
            out = model(inp)
            probs_full[:, y : y + tile, x0 : x0 + tile] += (
                F.softmax(out["damage_logits"], dim=1).squeeze(0).cpu().numpy()
            )
            bld_full[y : y + tile, x0 : x0 + tile] += (
                torch.sigmoid(out["building_logits"]).squeeze(0).squeeze(0).cpu().numpy()
            )
            counts[y : y + tile, x0 : x0 + tile] += 1.0

    probs_full /= np.maximum(counts[None, :, :], 1.0)
    bld_full /= np.maximum(counts, 1.0)
    return {
        "pred_mask": np.argmax(probs_full, axis=0).astype(np.uint8),
        "probs": probs_full,
        "building_prob": bld_full,
    }


def summarize_prediction(pred_mask: np.ndarray) -> dict[str, Any]:
    """Summarize pixel shares and building damage distribution from a prediction mask."""
    counts = np.bincount(pred_mask.ravel(), minlength=5)
    total = int(pred_mask.size)
    building_px = int(counts[1:].sum())
    return {
        "total_px": total,
        "building_px": building_px,
        "class_pixels": {DAMAGE_CLASS_NAMES[i]: int(counts[i]) for i in range(5)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run building damage inference on a pre/post pair.")
    parser.add_argument("--pre", type=Path, required=True, help="Path to pre-disaster PNG.")
    parser.add_argument("--post", type=Path, required=True, help="Path to post-disaster PNG.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional checkpoint .pt path.")
    parser.add_argument("--out", type=Path, default=None, help="Optional output mask PNG path.")
    args = parser.parse_args()

    model, mtype = load_trained_model(args.checkpoint)
    pre_rgb = np.asarray(Image.open(args.pre).convert("RGB"))
    post_rgb = np.asarray(Image.open(args.post).convert("RGB"))
    res = predict_pair(model, pre_rgb, post_rgb)
    summary = summarize_prediction(res["pred_mask"])
    print(f"Model: {mtype} | Summary: {summary}")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(res["pred_mask"], mode="L").save(args.out)
        print(f"Saved prediction mask -> {args.out}")


if __name__ == "__main__":
    main()
