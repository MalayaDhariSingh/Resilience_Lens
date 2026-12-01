"""Unit tests for src.resilience (JRC extraction, synthetic hazard, IPCC resilience scoring)."""

import numpy as np
import pandas as pd

from src.config import load_config
from src.resilience.hazard import generate_sample_portfolio, generate_synthetic_hazard_raster, sample_flood_depths
from src.resilience.scorer import evaluate_depth_damage, score_portfolio


def test_resilience_module_and_configs() -> None:
    dd = load_config("depth_damage")
    sc = load_config("scenarios")
    assert dd["default_region"] in dd["curves"]
    assert dd["curves"]["North America"]["residential"]["status"] == "SOURCED"
    assert dd["curves"]["Asia"]["commercial"]["status"] == "SOURCED"
    assert "current" in sc["scenarios"]
    assert "future_rcp45_ssp245" in sc["scenarios"]


def test_evaluate_depth_damage_interpolation() -> None:
    d0 = evaluate_depth_damage(0.0, "North America", "residential")
    d1 = evaluate_depth_damage(1.0, "North America", "residential")
    d3 = evaluate_depth_damage(3.0, "North America", "residential")
    assert d0["damage_ratio"] == 0.0
    assert d1["damage_ratio"] == 0.58  # exact JRC Table 3-4 value
    assert d3["damage_ratio"] == 0.85  # exact JRC Table 3-4 value
    assert d1["curve_status"] == "SOURCED"


def test_score_portfolio_end_to_end(tmp_path) -> None:
    tif = generate_synthetic_hazard_raster(tmp_path / "synth.tif")
    csv_path = generate_sample_portfolio(tmp_path / "assets.csv", n_assets=25)
    df = pd.read_csv(csv_path)

    res_cur = score_portfolio(df, region="North America", scenario_key="current", raster_path=tif)
    res_fut = score_portfolio(df, region="North America", scenario_key="future_rcp45_ssp245", raster_path=tif)

    assert len(res_cur["assets"]) == 25
    assert len(res_cur["worst_10"]) == 10
    assert 0.0 <= res_cur["summary"]["avg_resilience_score"] <= 100.0
    # Higher future hazard multiplier should result in higher or equal expected loss
    assert res_fut["summary"]["total_expected_loss_usd"] >= res_cur["summary"]["total_expected_loss_usd"]


def test_jrc_spot_checks_across_regions_and_types() -> None:
    assert evaluate_depth_damage(1.0, "North America", "residential")["damage_ratio"] == 0.58
    assert evaluate_depth_damage(3.0, "North America", "commercial")["damage_ratio"] == 0.69
    assert evaluate_depth_damage(1.0, "Asia", "industrial")["damage_ratio"] == 0.48
    assert evaluate_depth_damage(2.0, "Africa", "residential")["damage_ratio"] == 0.64


def test_synthetic_hazard_has_depth_range(tmp_path) -> None:
    tif = generate_synthetic_hazard_raster(tmp_path / "synth.tif")
    csv = generate_sample_portfolio(tmp_path / "assets.csv", n_assets=200)
    df = pd.read_csv(csv)
    depths = sample_flood_depths(df["lat"].tolist(), df["lon"].tolist(), tif, 100)
    assert float(depths.min()) == 0.0
    assert float(depths.max()) > 1.0
    assert len(set(np.round(depths, 3))) > 20


def test_real_hazard_requires_crs(tmp_path) -> None:
    import rasterio
    from rasterio.transform import from_origin
    from src.resilience.hazard import validate_hazard_raster_crs

    tif = tmp_path / "no_crs.tif"
    with rasterio.open(tif, "w", driver="GTiff", height=2, width=2, count=1, dtype="float32", transform=from_origin(0, 2, 1, 1)):
        pass
    try:
        validate_hazard_raster_crs(tif)
        assert False, "CRS-less raster should be rejected"
    except ValueError:
        assert True
