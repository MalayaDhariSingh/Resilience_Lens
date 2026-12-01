"""Unit tests for src.cloud (synthetic cloud simulation and hot-deck imputation)."""

import numpy as np

from src.cloud.impute import detect_occluded_regions, impute_occluded_damage
from src.cloud.simulate import apply_synthetic_clouds
from src.config import load_config


def test_cloud_module_and_config() -> None:
    cfg = load_config("cloud")
    assert 0.0 in cfg["cloud"]["coverage_levels"]
    assert max(cfg["cloud"]["coverage_levels"]) <= 0.60


def test_apply_synthetic_clouds_coverage() -> None:
    img = np.random.default_rng(0).integers(30, 120, size=(256, 256, 3), dtype=np.uint8)
    clean, mask0 = apply_synthetic_clouds(img, coverage=0.0)
    assert np.array_equal(clean, img)
    assert not mask0.any()

    clouded, mask30 = apply_synthetic_clouds(img, coverage=0.30, seed=7)
    assert clouded.shape == img.shape
    frac = float(mask30.mean())
    assert 0.15 <= frac <= 0.50


def test_detect_and_impute_occluded_damage() -> None:
    rng = np.random.default_rng(1)
    post = rng.integers(30, 140, size=(128, 128, 3), dtype=np.uint8)
    # Place bright uniform cloud patch in top-left quadrant
    post[10:50, 10:50, :] = 245

    occ = detect_occluded_regions(post)
    assert occ[20:40, 20:40].mean() > 0.5

    probs = np.zeros((5, 128, 128), dtype=np.float32)
    probs[0] = 1.0
    bld_prob = np.zeros((128, 128), dtype=np.float32)

    # Visible donor building at (20:35, 70:85) with major-damage (class 3)
    bld_prob[20:35, 70:85] = 0.9
    probs[0, 20:35, 70:85] = 0.05
    probs[3, 20:35, 70:85] = 0.95

    # Occluded target building under cloud at (20:35, 20:35)
    bld_prob[20:35, 20:35] = 0.85
    probs[0, 20:35, 20:35] = 0.9  # model failed under cloud -> predicts background

    res = impute_occluded_damage(post, probs, bld_prob, occluded_mask=occ)
    assert res["num_visible_buildings"] >= 1
    assert res["num_imputed_buildings"] >= 1
    # Occluded building pixels should now be imputed as class 3 (major-damage)
    assert int(np.bincount(res["imputed_mask"][20:35, 20:35].ravel(), minlength=5).argmax()) == 3
