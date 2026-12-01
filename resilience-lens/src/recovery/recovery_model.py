"""Post-disaster downtime and recovery modeling (Phase 4).

Implements:
- Lognormal repair/restoration durations (parameters marked ASSUMPTION where HAZUS Flood
  lacks discrete structural damage-state curves; sourced Flood depth-restoration tables
  6-4 to 6-15 are used for flood depth lookups).
- Trigonometric functionality recovery trajectory Q(t) (Cimellaro et al., 2010).
- Bruneau resilience triangle: Loss of Resilience = integral(100 - Q(t)) dt (Bruneau et al., 2003).
- Cimellaro resilience index: R = (1/T) * integral(Q(t)) dt (Cimellaro et al., 2010).
- Always computes uncertainty ranges (median, 10th-90th percentiles) via Monte Carlo.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import label

from src.config import load_config
from src.models import DAMAGE_CLASS_NAMES

METERS_TO_FEET = 3.280839895


def _trapz(y: np.ndarray, x: np.ndarray, axis: int = -1) -> np.ndarray:
    """NumPy 1.x / 2.x compatible trapezoidal integration."""
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return fn(y, x=x, axis=axis)


def _uncertainty_summary(arr: np.ndarray) -> dict[str, float]:
    """Return median and 10th/90th percentile uncertainty summary."""
    return {
        "median": round(float(np.median(arr)), 2),
        "p10": round(float(np.percentile(arr, 10)), 2),
        "p90": round(float(np.percentile(arr, 90)), 2),
    }


def simulate_building_recovery(
    damage_class: int,
    n_draws: int | None = None,
    horizon_days: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Monte Carlo simulation of functionality Q(t) for a single building damage class (1..4)."""
    cfg = load_config("recovery")
    sim_cfg = cfg["simulation"]
    draws = int(n_draws if n_draws is not None else sim_cfg["monte_carlo_draws"])
    horizon = int(horizon_days if horizon_days is not None else sim_cfg["horizon_days"])
    rng = np.random.default_rng(int(seed if seed is not None else sim_cfg["seed"]) + int(damage_class))

    dists = cfg["recovery_distributions"]
    if damage_class not in dists:
        raise ValueError(f"Unsupported damage_class={damage_class}. Expected one of {list(dists.keys())}.")

    params = dists[damage_class]
    median_days = float(params["median_days"])
    beta = float(params["beta"])
    q0 = float(params["initial_functionality_pct"])

    t_days = np.arange(0, horizon + 1, dtype=np.float64)

    if q0 >= 100.0:
        q_curves = np.full((draws, len(t_days)), 100.0, dtype=np.float64)
        durations = np.zeros(draws, dtype=np.float64)
    else:
        # Lognormal repair duration D ~ Lognormal(ln(median_days), beta)
        durations = np.exp(np.log(max(median_days, 1e-3)) + rng.normal(0.0, beta, size=draws))
        durations = np.clip(durations, 1.0, float(horizon * 3))
        progress = np.clip(t_days[None, :] / durations[:, None], 0.0, 1.0)
        # Cimellaro et al. (2010) smooth trigonometric recovery trajectory
        rec_frac = 0.5 * (1.0 - np.cos(np.pi * progress))
        q_curves = q0 + (100.0 - q0) * rec_frac

    lor_draws = _trapz(100.0 - q_curves, t_days, axis=1)  # Bruneau loss of resilience (%-days)
    res_idx_draws = _trapz(q_curves, t_days, axis=1) / float(horizon)  # Cimellaro index (%)

    return {
        "damage_class": damage_class,
        "damage_name": params["name"],
        "status": params["status"],
        "t_days": t_days.tolist(),
        "q_median": np.median(q_curves, axis=0).tolist(),
        "q_p10": np.percentile(q_curves, 10, axis=0).tolist(),
        "q_p90": np.percentile(q_curves, 90, axis=0).tolist(),
        "downtime_days": _uncertainty_summary(durations),
        "loss_of_resilience": _uncertainty_summary(lor_draws),
        "resilience_index": _uncertainty_summary(res_idx_draws),
    }


def extract_building_damage_counts(pred_mask: np.ndarray, min_pixels: int = 12) -> dict[int, int]:
    """Count connected building instances per damage class (1..4) from a segmentation mask."""
    bld_binary = pred_mask > 0
    labeled, n_bld = label(bld_binary)
    counts = {1: 0, 2: 0, 3: 0, 4: 0}
    for b_id in range(1, n_bld + 1):
        comp = labeled == b_id
        if int(comp.sum()) < min_pixels:
            continue
        vals = pred_mask[comp]
        cls_counts = np.bincount(vals[vals > 0], minlength=5)
        cls_id = int(np.argmax(cls_counts[1:])) + 1
        counts[cls_id] += 1
    return counts


def simulate_area_recovery(
    damage_counts: dict[int, int],
    n_draws: int | None = None,
    horizon_days: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Aggregate Monte Carlo functionality Q(t), Bruneau LoR, and Cimellaro R across buildings in an area."""
    cfg = load_config("recovery")
    sim_cfg = cfg["simulation"]
    draws = int(n_draws if n_draws is not None else sim_cfg["monte_carlo_draws"])
    horizon = int(horizon_days if horizon_days is not None else sim_cfg["horizon_days"])
    rng = np.random.default_rng(int(seed if seed is not None else sim_cfg["seed"]))

    t_days = np.arange(0, horizon + 1, dtype=np.float64)
    total_buildings = sum(max(0, int(v)) for v in damage_counts.values())

    if total_buildings == 0:
        ones = np.full(len(t_days), 100.0)
        return {
            "total_buildings": 0,
            "damage_counts": damage_counts,
            "t_days": t_days.tolist(),
            "q_draws": np.tile(ones, (int(sim_cfg["monte_carlo_draws"]), 1)),
            "q_median": ones.tolist(),
            "q_p10": ones.tolist(),
            "q_p90": ones.tolist(),
            "loss_of_resilience": {"median": 0.0, "p10": 0.0, "p90": 0.0},
            "resilience_index": {"median": 100.0, "p10": 100.0, "p90": 100.0},
            "status": "ASSUMPTION",
        }

    dists = cfg["recovery_distributions"]
    q_area = np.zeros((draws, len(t_days)), dtype=np.float64)

    for cls_id, count in damage_counts.items():
        cnt = int(count)
        if cnt <= 0 or cls_id not in dists:
            continue
        params = dists[cls_id]
        median_days = float(params["median_days"])
        beta = float(params["beta"])
        q0 = float(params["initial_functionality_pct"])

        if q0 >= 100.0:
            q_area += cnt * 100.0
            continue

        # Simulate individual buildings per draw so area uncertainty reflects portfolio variance
        d_mat = np.exp(np.log(max(median_days, 1e-3)) + rng.normal(0.0, beta, size=(draws, cnt)))
        d_mat = np.clip(d_mat, 1.0, float(horizon * 3))
        # (draws, cnt, T)
        progress = np.clip(t_days[None, None, :] / d_mat[:, :, None], 0.0, 1.0)
        q_cls = q0 + (100.0 - q0) * 0.5 * (1.0 - np.cos(np.pi * progress))
        q_area += q_cls.sum(axis=1)

    q_area /= float(total_buildings)
    lor_draws = _trapz(100.0 - q_area, t_days, axis=1)
    res_idx_draws = _trapz(q_area, t_days, axis=1) / float(horizon)

    return {
        "total_buildings": total_buildings,
        "damage_counts": {int(k): int(v) for k, v in damage_counts.items()},
        "t_days": t_days.tolist(),
        "q_draws": q_area,
        "q_median": np.median(q_area, axis=0).tolist(),
        "q_p10": np.percentile(q_area, 10, axis=0).tolist(),
        "q_p90": np.percentile(q_area, 90, axis=0).tolist(),
        "loss_of_resilience": _uncertainty_summary(lor_draws),
        "resilience_index": _uncertainty_summary(res_idx_draws),
        "status": "ASSUMPTION",
    }


def hazus_flood_restoration_days(depth_m: float, building_type: str = "residential") -> dict[str, Any]:
    """Lookup SOURCED maximum restoration time (days) from FEMA Hazus 6.1 Flood Tables 6-4 to 6-15."""
    cfg = load_config("recovery")
    occ_map = cfg["building_type_to_hazus_occupancy"]
    btype = building_type.lower() if building_type.lower() in occ_map else "residential"
    occ_info = occ_map[btype]
    hazus_code = occ_info["hazus_occupancy"]

    if depth_m <= 0.0:
        return {
            "max_days_restoration": 0,
            "hazus_occupancy": hazus_code,
            "table_ref": occ_info["table_ref"],
            "status": "SOURCED",
        }

    depth_ft = depth_m * METERS_TO_FEET
    chosen_table = None
    for tbl in cfg["hazus_flood_restoration_tables"]:
        if hazus_code in tbl["table_name"]:
            chosen_table = tbl
            break

    days = 0
    if chosen_table is not None:
        rows = chosen_table["rows"]
        days = int(rows[-1]["max_days_restoration"])
        for row in rows:
            if float(row["min_depth_ft"]) <= depth_ft <= float(row["max_depth_ft"]):
                days = int(row["max_days_restoration"])
                break

    return {
        "max_days_restoration": days,
        "hazus_occupancy": hazus_code,
        "table_ref": occ_info["table_ref"],
        "status": "SOURCED",
    }


def simulate_flood_asset_recovery(
    depth_m: float,
    damage_ratio: float,
    building_type: str = "residential",
    n_draws: int = 200,
    horizon_days: int = 365,
    seed: int = 42,
) -> dict[str, Any]:
    """Estimate flood recovery time & Cimellaro index combining SOURCED Hazus max days with ASSUMPTION uncertainty."""
    info = hazus_flood_restoration_days(depth_m, building_type)
    max_days = float(info["max_days_restoration"])

    if depth_m <= 0.0 or damage_ratio <= 0.0 or max_days <= 0.0:
        return {
            "downtime_days": {"median": 0.0, "p10": 0.0, "p90": 0.0},
            "resilience_index": {"median": 100.0, "p10": 100.0, "p90": 100.0},
            "hazus_table_ref": info["table_ref"],
            "status": info["status"],
        }

    # ASSUMPTION: Hazus Flood reports "Maximum Days for Restoration"; we model median repair time
    # as 60% of the sourced maximum (scaled gently by damage_ratio) with lognormal beta=0.40.
    rng = np.random.default_rng(seed)
    median_days = max(1.0, max_days * (0.35 + 0.50 * min(1.0, damage_ratio)))
    durations = np.exp(np.log(median_days) + rng.normal(0.0, 0.40, size=n_draws))
    durations = np.clip(durations, 1.0, max_days * 1.5)

    q0 = max(0.0, 100.0 * (1.0 - min(1.0, damage_ratio * 1.15)))
    t_days = np.arange(0, horizon_days + 1, dtype=np.float64)
    progress = np.clip(t_days[None, :] / durations[:, None], 0.0, 1.0)
    q_curves = q0 + (100.0 - q0) * 0.5 * (1.0 - np.cos(np.pi * progress))
    res_idx_draws = _trapz(q_curves, t_days, axis=1) / float(horizon_days)

    return {
        "downtime_days": _uncertainty_summary(durations),
        "resilience_index": _uncertainty_summary(res_idx_draws),
        "hazus_table_ref": info["table_ref"],
        "status": "PARTIAL_SOURCED_ASSUMPTION",
    }


def threshold_days_summary(q_curves: np.ndarray, t_days: np.ndarray, threshold: float) -> dict[str, Any]:
    """Compute the first day each Monte Carlo curve reaches a recovery threshold.

    If Q(0) is already >= threshold, day 0 is valid. If a draw never reaches the threshold
    within the supplied horizon, it is counted as "never recovered" and excluded from percentiles.
    """
    if q_curves.ndim != 2:
        raise ValueError("q_curves must have shape (n_draws, n_times)")
    if len(t_days) != q_curves.shape[1]:
        raise ValueError("t_days length must match q_curves width")

    crossings: list[float] = []
    never_recovered = 0
    for curve in q_curves:
        hits = np.flatnonzero(curve >= threshold)
        if len(hits):
            crossings.append(float(t_days[hits[0]]))
        else:
            never_recovered += 1

    valid = np.asarray(crossings, dtype=np.float64)
    if len(valid) == 0:
        return {
            "label": f"Days to {int(threshold):d}%",
            "median": None,
            "p10": None,
            "p90": None,
            "never_recovered": int(never_recovered),
            "status": "never_recovered",
        }
    return {
        "label": f"Days to {int(threshold):d}%",
        "median": round(float(np.median(valid)), 1),
        "p10": round(float(np.percentile(valid, 10)), 1),
        "p90": round(float(np.percentile(valid, 90)), 1),
        "never_recovered": int(never_recovered),
        "status": "partial" if never_recovered else "recovered",
    }


def extract_building_instances(pred_mask: np.ndarray, min_pixels: int = 12) -> list[dict[str, Any]]:
    """Return connected-building instances with majority-vote damage class.

    ASSUMPTION: connected components are used as footprint proxies; xBD polygon localization
    is not reconstructed here. Consumers should label this "connected-component proxy".
    """
    labeled, n_buildings = label(pred_mask > 0)
    rows: list[dict[str, Any]] = []
    for building_id in range(1, n_buildings + 1):
        component = labeled == building_id
        pixels = int(component.sum())
        if pixels < min_pixels:
            continue
        vals = pred_mask[component]
        vals = vals[vals > 0]
        if len(vals) == 0:
            continue
        cls_counts = np.bincount(vals, minlength=5)
        damage_class = int(np.argmax(cls_counts[1:])) + 1
        rows.append({
            "building_id": f"BLD-{len(rows) + 1:04d}",
            "predicted_damage_class": int(damage_class),
            "predicted_damage_name": DAMAGE_CLASS_NAMES[int(damage_class)],
            "pixels": pixels,
        })
    return rows
