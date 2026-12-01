"""Unit tests for src.recovery (HAZUS extraction, Monte Carlo curves, Bruneau/Cimellaro metrics)."""

import numpy as np

from src.config import load_config
from src.recovery.recovery_model import (
    extract_building_damage_counts,
    hazus_flood_restoration_days,
    simulate_area_recovery,
    simulate_building_recovery,
    threshold_days_summary,
)


def test_recovery_module_and_config() -> None:
    cfg = load_config("recovery")
    dists = cfg["recovery_distributions"]
    assert set(dists.keys()) == {1, 2, 3, 4}
    assert len(cfg["hazus_flood_restoration_tables"]) == 12
    for tbl in cfg["hazus_flood_restoration_tables"]:
        assert tbl["status"] == "SOURCED"


def test_building_recovery_monotonic_and_uncertain() -> None:
    res1 = simulate_building_recovery(1, n_draws=100, horizon_days=365)
    res4 = simulate_building_recovery(4, n_draws=100, horizon_days=365)
    assert res1["resilience_index"]["median"] == 100.0
    assert res4["resilience_index"]["p10"] < res4["resilience_index"]["p90"]
    assert res4["loss_of_resilience"]["median"] > res1["loss_of_resilience"]["median"]


def test_area_recovery_and_mask_counting() -> None:
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[5:15, 5:15] = 1
    mask[25:35, 25:35] = 3
    mask[45:55, 45:55] = 4
    counts = extract_building_damage_counts(mask)
    assert counts == {1: 1, 2: 0, 3: 1, 4: 1}

    area = simulate_area_recovery(counts, n_draws=100, horizon_days=365)
    assert area["total_buildings"] == 3
    assert area["resilience_index"]["p10"] <= area["resilience_index"]["median"] <= area["resilience_index"]["p90"]


def test_hazus_flood_restoration_lookup() -> None:
    r0 = hazus_flood_restoration_days(0.0, "residential")
    assert r0["max_days_restoration"] == 0
    r1 = hazus_flood_restoration_days(0.6, "residential")  # ~1.97 ft -> 0-4 ft -> 360 days (Table 6-4)
    assert r1["max_days_restoration"] == 360
    assert r1["status"] == "SOURCED"


def test_threshold_days_summary_first_crossing() -> None:
    t = np.array([0, 10, 20, 30, 40])
    q = np.array([
        [30.0, 60.0, 80.0, 90.0, 100.0],
        [50.0, 60.0, 70.0, 80.0, 100.0],
        [20.0, 30.0, 40.0, 50.0, 60.0],
    ])

    threshold50 = threshold_days_summary(q, t, 50.0)
    assert threshold50["median"] == 10.0
    assert threshold50["p10"] == 2.0
    assert threshold50["p90"] == 26.0
    assert threshold50["never_recovered"] == 0

    threshold90 = threshold_days_summary(q, t, 90.0)
    assert threshold90["median"] == 35.0
    assert threshold90["never_recovered"] == 1
