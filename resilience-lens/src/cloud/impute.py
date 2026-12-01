"""Cloud occlusion detection and hot-deck spatial damage imputation.

IMPORTANT: This module is a simplified approximation of Abuoliem et al.
(Scientific Reports, 2026), NOT an exact reproduction.
It detects occluded regions using local brightness and local image entropy, then
imputes damage class probabilities in occluded buildings from nearby, similarly
sized, visible neighboring buildings weighted by distance and footprint size.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import binary_closing, binary_opening, label
from skimage.filters.rank import entropy
from skimage.morphology import disk

from src.config import load_config


def detect_occluded_regions(
    post_rgb: np.ndarray,
    brightness_threshold: float | None = None,
    entropy_threshold: float | None = None,
    entropy_window: int | None = None,
) -> np.ndarray:
    """Detect cloud/smoke occluded regions using brightness and local Shannon entropy.

    Clouds and thick smoke plumes exhibit elevated brightness and low local texture
    (low Shannon entropy) compared to urban roofs, roads, and vegetation.
    """
    dcfg = load_config("cloud")["detection"]
    b_thresh = float(brightness_threshold if brightness_threshold is not None else dcfg["brightness_threshold"])
    e_thresh = float(entropy_threshold if entropy_threshold is not None else dcfg["entropy_threshold"])
    win = int(entropy_window if entropy_window is not None else dcfg["entropy_window"])

    gray_u8 = np.clip(
        0.299 * post_rgb[:, :, 0] + 0.587 * post_rgb[:, :, 1] + 0.114 * post_rgb[:, :, 2],
        0,
        255,
    ).astype(np.uint8)
    brightness = gray_u8.astype(np.float32) / 255.0
    local_ent = entropy(gray_u8, disk(max(2, win // 2)))

    raw_mask = (brightness >= b_thresh) & (local_ent <= e_thresh)
    cleaned = binary_opening(raw_mask, structure=np.ones((3, 3), dtype=bool))
    cleaned = binary_closing(cleaned, structure=np.ones((5, 5), dtype=bool))
    return cleaned.astype(bool)


def impute_occluded_damage(
    post_rgb: np.ndarray,
    probs: np.ndarray,
    building_prob: np.ndarray,
    occluded_mask: np.ndarray | None = None,
    pre_building_prob: np.ndarray | None = None,
) -> dict[str, Any]:
    """Impute building damage probabilities in occluded areas via hot-deck spatial neighbor weighting.

    Approximation of Abuoliem et al. (Scientific Reports, 2026), not an exact reproduction.

    Args:
        post_rgb: ``(H, W, 3)`` post-disaster RGB image (possibly clouded).
        probs: ``(5, H, W)`` predicted damage probabilities from the segmentation model.
        building_prob: ``(H, W)`` predicted building probability map from ``(pre, post)``.
        occluded_mask: Optional precomputed ``(H, W)`` boolean occlusion mask; if None,
            detected automatically via ``detect_occluded_regions``.
        pre_building_prob: Optional ``(H, W)`` cloud-free building probability map (e.g.,
            from running the model on ``(pre, pre)``) to localize buildings under clouds and
            suppress white-cloud false positives on background pixels.

    Returns:
        Dictionary with ``imputed_mask``, ``imputed_probs``, ``occluded_mask``,
        ``num_visible_buildings``, ``num_imputed_buildings``.
    """
    icfg = load_config("cloud")["imputation"]
    max_radius = float(icfg["max_neighbor_radius_px"])
    size_weight = float(icfg["size_similarity_weight"])
    dist_decay = float(icfg["distance_decay_px"])

    occ = occluded_mask if occluded_mask is not None else detect_occluded_regions(post_rgb)
    out_probs = probs.copy()

    # Visible pixels use post-disaster predictions; occluded pixels rely on cloud-free
    # pre_building_prob when available so white clouds do not trigger false building detections.
    vis_bld = ((building_prob >= 0.45) | (probs[1:].sum(axis=0) >= 0.50)) & (~occ)
    if pre_building_prob is not None:
        occ_bld = (pre_building_prob >= 0.45) & occ
        bld_binary = vis_bld | occ_bld
        # Suppress cloud-induced false positives on non-building occluded pixels
        occ_bg = occ & (~occ_bld)
        if occ_bg.any():
            out_probs[0, occ_bg] = 0.95
            out_probs[1:, occ_bg] = 0.0125
    else:
        occ_bld = (building_prob >= 0.55) & occ
        bld_binary = vis_bld | occ_bld

    if not occ.any() or not bld_binary.any():
        return {
            "imputed_mask": np.argmax(out_probs, axis=0).astype(np.uint8),
            "imputed_probs": out_probs,
            "occluded_mask": occ,
            "num_visible_buildings": 0,
            "num_imputed_buildings": 0,
        }

    labeled, n_bld = label(bld_binary)
    if n_bld == 0:
        return {
            "imputed_mask": np.argmax(out_probs, axis=0).astype(np.uint8),
            "imputed_probs": out_probs,
            "occluded_mask": occ,
            "num_visible_buildings": 0,
            "num_imputed_buildings": 0,
        }

    visible_donors: list[dict[str, Any]] = []
    occluded_targets: list[dict[str, Any]] = []

    for b_id in range(1, n_bld + 1):
        comp = labeled == b_id
        area = int(comp.sum())
        if area < 9:
            continue
        ys, xs = np.where(comp)
        cy, cx = float(ys.mean()), float(xs.mean())
        occ_px = comp & occ
        vis_px = comp & (~occ)
        occ_frac = float(occ_px.sum()) / float(area)

        if int(vis_px.sum()) >= 6 and occ_frac < 0.50:
            # Visible donor building: summarize its damage class distribution [1..4]
            dmg_dist = probs[1:, vis_px].mean(axis=1)
            s = float(dmg_dist.sum())
            dmg_dist = dmg_dist / s if s > 1e-6 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            visible_donors.append(
                {
                    "id": b_id,
                    "cy": cy,
                    "cx": cx,
                    "area": float(area),
                    "dmg_dist": dmg_dist.astype(np.float32),
                }
            )
        if occ_px.any():
            occluded_targets.append(
                {
                    "id": b_id,
                    "cy": cy,
                    "cx": cx,
                    "area": float(area),
                    "occ_px": occ_px,
                    "vis_px": vis_px,
                }
            )

    if not visible_donors or not occluded_targets:
        return {
            "imputed_mask": np.argmax(out_probs, axis=0).astype(np.uint8),
            "imputed_probs": out_probs,
            "occluded_mask": occ,
            "num_visible_buildings": len(visible_donors),
            "num_imputed_buildings": 0,
        }

    # Global fallback damage prior across visible buildings in the tile
    global_dmg_prior = np.mean([d["dmg_dist"] for d in visible_donors], axis=0)

    num_imputed = 0
    for tgt in occluded_targets:
        # Prefer visible portion of the SAME building if substantial (>= 10 visible px)
        weights: list[float] = []
        dists_list: list[np.ndarray] = []

        for donor in visible_donors:
            dist = float(np.hypot(tgt["cy"] - donor["cy"], tgt["cx"] - donor["cx"]))
            if dist > max_radius:
                continue
            size_ratio = abs(np.log(max(tgt["area"], 1.0) / max(donor["area"], 1.0)))
            w = float(np.exp(-dist / dist_decay) * np.exp(-size_weight * size_ratio))
            if w > 1e-6:
                weights.append(w)
                dists_list.append(donor["dmg_dist"])

        if weights:
            w_arr = np.asarray(weights, dtype=np.float32)
            w_arr /= w_arr.sum()
            imputed_dmg = np.sum(np.stack(dists_list, axis=0) * w_arr[:, None], axis=0)
        else:
            imputed_dmg = global_dmg_prior

        # Assign imputed damage distribution to occluded pixels of this building
        occ_px = tgt["occ_px"]
        bg_p = np.minimum(out_probs[0, occ_px], 0.15)
        fg_scale = 1.0 - bg_p
        out_probs[0, occ_px] = bg_p
        for cls_idx in range(1, 5):
            out_probs[cls_idx, occ_px] = fg_scale * imputed_dmg[cls_idx - 1]
        num_imputed += 1

    return {
        "imputed_mask": np.argmax(out_probs, axis=0).astype(np.uint8),
        "imputed_probs": out_probs,
        "occluded_mask": occ,
        "num_visible_buildings": len(visible_donors),
        "num_imputed_buildings": num_imputed,
    }
