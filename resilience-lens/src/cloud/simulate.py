"""Synthetic cloud/smoke occlusion generator and optional CloudSEN12 mask loader."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import zoom

from src.config import load_config, resolve_project_path


def generate_fractal_noise(
    height: int,
    width: int,
    octaves: int = 4,
    persistence: float = 0.55,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate smooth 2D multi-octave value noise normalized to ``[0.0, 1.0]``."""
    gen = rng or np.random.default_rng(42)
    total = np.zeros((height, width), dtype=np.float32)
    amplitude = 1.0
    max_amp = 0.0

    for octave in range(octaves):
        freq = 2 ** (octave + 2)
        grid_h = max(2, freq)
        grid_w = max(2, freq)
        low_res = gen.uniform(0.0, 1.0, size=(grid_h, grid_w)).astype(np.float32)
        zoom_y = height / float(grid_h)
        zoom_x = width / float(grid_w)
        upsampled = zoom(low_res, (zoom_y, zoom_x), order=1)
        upsampled = upsampled[:height, :width]
        if upsampled.shape != (height, width):
            pad_y = height - upsampled.shape[0]
            pad_x = width - upsampled.shape[1]
            upsampled = np.pad(upsampled, ((0, max(0, pad_y)), (0, max(0, pad_x))), mode="edge")[
                :height, :width
            ]
        total += amplitude * upsampled
        max_amp += amplitude
        amplitude *= persistence

    total /= max(max_amp, 1e-6)
    lo, hi = float(total.min()), float(total.max())
    if hi - lo > 1e-6:
        total = (total - lo) / (hi - lo)
    return total.astype(np.float32)


def _try_load_cloudsen12_mask(
    height: int,
    width: int,
    cloudsen_dir: Path,
    rng: np.random.Generator,
) -> np.ndarray | None:
    """Load and resize an offline CloudSEN12 cloud mask if available."""
    if not cloudsen_dir.exists():
        return None
    files = sorted(
        [p for p in cloudsen_dir.iterdir() if p.suffix.lower() in {".png", ".tif", ".tiff", ".npy"}]
    )
    if not files:
        return None
    chosen = files[int(rng.integers(0, len(files)))]
    if chosen.suffix.lower() == ".npy":
        arr = np.load(chosen).astype(np.float32)
    else:
        arr = np.asarray(Image.open(chosen).convert("L"), dtype=np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0
    if arr.shape != (height, width):
        arr = zoom(arr, (height / arr.shape[0], width / arr.shape[1]), order=1)[:height, :width]
    return np.clip(arr, 0.0, 1.0)


def apply_synthetic_clouds(
    post_rgb: np.ndarray,
    coverage: float = 0.30,
    seed: int = 42,
    use_cloudsen12_if_available: bool = True,
    smoke_mode: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Overlay procedural cloud/smoke occlusion onto a post-disaster RGB image.

    Args:
        post_rgb: ``(H, W, 3)`` uint8 RGB image.
        coverage: Target occluded fraction in ``[0.0, 0.60]``.
        seed: Random seed for reproducible cloud masks.
        use_cloudsen12_if_available: If offline masks exist in ``data/cloudsen12/``, use them.
        smoke_mode: If True, tint clouds slightly warmer/grayer to mimic wildfire smoke.

    Returns:
        clouded_rgb: ``(H, W, 3)`` uint8 occluded image.
        cloud_mask: ``(H, W)`` boolean ground-truth occlusion mask (``alpha >= 0.35``).
    """
    coverage = float(np.clip(coverage, 0.0, 0.60))
    h, w, _ = post_rgb.shape
    if coverage <= 0.0:
        return post_rgb.copy(), np.zeros((h, w), dtype=bool)

    cfg = load_config("cloud")["cloud"]
    rng = np.random.default_rng(seed)

    alpha: np.ndarray | None = None
    if use_cloudsen12_if_available:
        cs_dir = resolve_project_path(cfg.get("cloudsen12_dir", "data/cloudsen12"))
        cs_mask = _try_load_cloudsen12_mask(h, w, cs_dir, rng)
        if cs_mask is not None:
            alpha = cs_mask

    if alpha is None:
        noise = generate_fractal_noise(
            h,
            w,
            octaves=int(cfg["noise_octaves"]),
            persistence=float(cfg["persistence"]),
            rng=rng,
        )
        # Threshold at (1 - coverage) quantile so dense cloud core covers ~coverage of pixels
        thresh = float(np.quantile(noise, 1.0 - coverage))
        feather = 0.14
        alpha = np.clip((noise - (thresh - feather * 0.5)) / feather, 0.0, 1.0)
        # Make core opaque while keeping soft semi-transparent edges
        alpha = np.where(noise >= thresh, np.maximum(alpha, 0.88), alpha * 0.65)

    # Cloud/smoke texture color
    texture = generate_fractal_noise(h, w, octaves=3, persistence=0.5, rng=rng)
    if smoke_mode:
        base_color = np.array([195.0, 192.0, 188.0], dtype=np.float32)
        cloud_layer = base_color[None, None, :] + texture[:, :, None] * 45.0
    else:
        base_color = np.array([228.0, 232.0, 238.0], dtype=np.float32)
        cloud_layer = base_color[None, None, :] + texture[:, :, None] * 27.0
    cloud_layer = np.clip(cloud_layer, 0.0, 255.0)

    blended = (1.0 - alpha[:, :, None]) * post_rgb.astype(np.float32) + alpha[:, :, None] * cloud_layer
    clouded_rgb = np.clip(blended, 0.0, 255.0).astype(np.uint8)
    cloud_mask = alpha >= 0.35
    return clouded_rgb, cloud_mask
