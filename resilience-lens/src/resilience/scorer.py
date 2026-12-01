"""IPCC-style flood risk & climate resilience scorer (Phase 5).

Combines:
- Hazard: flood depth sampled from GeoTIFF (WRI Aqueduct / JRC or SYNTHETIC demo)
- Exposure: asset replacement value ($)
- Vulnerability: Huizinga et al. (2017) JRC piecewise-linear flood depth-damage curves
- Scenarios: Current climate vs Future climate (RCP 4.5 / SSP2-4.5 equivalent) via an
  adjustable hazard multiplier (transparent simplification, not a climate projection)
- Recovery: Phase 4 Cimellaro resilience index & HAZUS Flood restoration times
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import load_config
from src.recovery.recovery_model import simulate_flood_asset_recovery
from src.resilience.hazard import get_hazard_raster_path, sample_flood_depths, validate_portfolio_df


def evaluate_depth_damage(
    depth_m: float,
    region: str,
    building_type: str,
    dd_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Interpolate fractional flood damage ratio [0, 1] from JRC depth-damage curve."""
    cfg = dd_cfg or load_config("depth_damage")
    curves = cfg["curves"]
    reg = region if region in curves else cfg["default_region"]
    btype = building_type.lower() if building_type.lower() in curves[reg] else "residential"
    entry = curves[reg][btype]

    if depth_m <= 0.0:
        ratio = 0.0
    else:
        ratio = float(np.interp(depth_m, entry["depths_m"], entry["damage_ratio"]))
    return {
        "damage_ratio": float(np.clip(ratio, 0.0, 1.0)),
        "region": reg,
        "building_type_used": btype,
        "curve_status": entry["status"],
        "curve_source": entry.get("table_name", ""),
        "pdf_page": entry.get("pdf_page"),
    }


def score_portfolio(
    portfolio_df: pd.DataFrame,
    region: str = "North America",
    scenario_key: str = "current",
    return_period_years: int = 100,
    custom_multiplier: float | None = None,
    raster_path: Path | None = None,
    building_type_override: str | None = None,
) -> dict[str, Any]:
    """Compute per-asset flood risk, downtime uncertainty, and 0-100 resilience score."""
    df = validate_portfolio_df(portfolio_df)
    dd_cfg = load_config("depth_damage")
    sc_cfg = load_config("scenarios")

    sc_info = sc_cfg["scenarios"].get(scenario_key, sc_cfg["scenarios"]["current"])
    multiplier = float(custom_multiplier if custom_multiplier is not None else sc_info["hazard_depth_multiplier"])

    if raster_path is None:
        r_path, is_synth = get_hazard_raster_path()
    else:
        r_path, is_synth = raster_path, False

    base_depths = sample_flood_depths(
        df["lat"].to_numpy(),
        df["lon"].to_numpy(),
        r_path,
        return_period_years=return_period_years,
    )
    eff_depths = np.clip(base_depths * multiplier, 0.0, 20.0)

    scoring_cfg = sc_cfg["scoring"]
    risk_w = float(scoring_cfg["risk_weight"])
    rec_w = float(scoring_cfg["recovery_weight"])
    ref_max_d = float(scoring_cfg["reference_max_depth_m"])

    rows: list[dict[str, Any]] = []
    for idx, asset in df.iterrows():
        depth_m = float(eff_depths[idx])
        btype = building_type_override or str(asset["building_type"])
        dd = evaluate_depth_damage(depth_m, region=region, building_type=btype, dd_cfg=dd_cfg)
        dmg_ratio = dd["damage_ratio"]
        val = float(asset["value"])
        expected_loss = val * dmg_ratio

        # Phase 4 flood recovery estimation (SOURCED Hazus Flood max days + ASSUMPTION uncertainty)
        rec = simulate_flood_asset_recovery(
            depth_m=depth_m,
            damage_ratio=dmg_ratio,
            building_type=dd["building_type_used"],
            n_draws=150,
            seed=42 + idx,
        )

        # IPCC Risk = Hazard x Exposure x Vulnerability
        hazard_norm = float(np.clip(depth_m / max(ref_max_d, 0.1), 0.0, 1.0))
        risk_component_0_100 = 100.0 * (1.0 - dmg_ratio)
        rec_idx = rec["resilience_index"]["median"]
        resilience_score = float(np.clip(risk_w * risk_component_0_100 + rec_w * rec_idx, 0.0, 100.0))

        rows.append(
            {
                "id": asset["id"],
                "lat": float(asset["lat"]),
                "lon": float(asset["lon"]),
                "building_type": dd["building_type_used"],
                "value": val,
                "base_depth_m": round(float(base_depths[idx]), 3),
                "effective_depth_m": round(depth_m, 3),
                "hazard_intensity": round(hazard_norm, 3),
                "damage_ratio": round(dmg_ratio, 4),
                "expected_loss_usd": round(expected_loss, 2),
                "downtime_median_days": rec["downtime_days"]["median"],
                "downtime_p10_days": rec["downtime_days"]["p10"],
                "downtime_p90_days": rec["downtime_days"]["p90"],
                "recovery_index_median": rec["resilience_index"]["median"],
                "resilience_score": round(resilience_score, 2),
                "jrc_curve_status": dd["curve_status"],
                "jrc_table": dd["curve_source"],
                "hazus_table": rec["hazus_table_ref"],
            }
        )

    scored_df = pd.DataFrame(rows)
    total_val = float(scored_df["value"].sum())
    total_loss = float(scored_df["expected_loss_usd"].sum())

    summary = {
        "scenario_key": scenario_key,
        "scenario_label": sc_info["label"],
        "hazard_multiplier": multiplier,
        "return_period_years": return_period_years,
        "region": region,
        "is_synthetic_hazard": is_synth,
        "hazard_raster": r_path.name,
        "num_assets": len(scored_df),
        "avg_resilience_score": round(float(scored_df["resilience_score"].mean()), 2),
        "median_resilience_score": round(float(scored_df["resilience_score"].median()), 2),
        "min_resilience_score": round(float(scored_df["resilience_score"].min()), 2),
        "total_portfolio_value_usd": round(total_val, 2),
        "total_expected_loss_usd": round(total_loss, 2),
        "portfolio_loss_pct": round(100.0 * total_loss / max(total_val, 1.0), 2),
        "flooded_assets_count": int((scored_df["effective_depth_m"] > 0.01).sum()),
    }

    worst_10 = scored_df.sort_values("resilience_score", ascending=True).head(10).reset_index(drop=True)
    return {
        "assets": scored_df,
        "summary": summary,
        "worst_10": worst_10,
    }
