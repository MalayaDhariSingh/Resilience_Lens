"""Flood hazard GeoTIFF sampling and synthetic demo hazard/portfolio generation.

If no real GeoTIFF (WRI Aqueduct or JRC Global Flood Hazard map) is present in
``./data/hazard/``, generates a clearly-labeled SYNTHETIC demo flood-depth GeoTIFF
and a 200-asset demo CSV portfolio so the app runs offline end-to-end.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import transform
from scipy.ndimage import gaussian_filter

from src.config import load_config, resolve_project_path

# Demo bounding box (Houston/Galveston coastal corridor, North America)
DEMO_BOUNDS = (-95.45, 29.55, -95.05, 29.85)  # (west, south, east, north)


def generate_synthetic_hazard_raster(out_path: Path | None = None, seed: int = 42) -> Path:
    """Create a clearly-labeled SYNTHETIC 2-band (10-yr, 100-yr) flood depth GeoTIFF in meters."""
    cfg = load_config("data")["hazard"]
    target = out_path or (resolve_project_path(cfg["dir"]) / cfg["synthetic_filename"])
    target.parent.mkdir(parents=True, exist_ok=True)

    width, height = 256, 256
    west, south, east, north = DEMO_BOUNDS
    xs = np.linspace(0.0, 1.0, width)
    ys = np.linspace(0.0, 1.0, height)
    gx, gy = np.meshgrid(xs, ys)

    # Meandering river channel + coastal surge gradient (SYNTHETIC demo only)
    river_center_y = 0.50 + 0.12 * np.sin(2.0 * np.pi * gx)
    river_depth = 2.8 * np.exp(-((gy - river_center_y) ** 2) / (2.0 * 0.11**2))

    coastal_gradient = 2.2 * np.clip((0.18 + gy * 0.82) ** 1.9, 0.0, 1.0)
    trib_center_x = 0.66 + 0.07 * np.cos(2.0 * np.pi * gy)
    trib_depth = 1.5 * np.exp(-((gx - trib_center_x) ** 2) / (2.0 * 0.05**2)) * (gy > 0.25)

    rng = np.random.default_rng(seed)
    noise = gaussian_filter(rng.normal(0.0, 0.16, size=(height, width)), sigma=9.0)

    depth_100yr = np.clip(river_depth + trib_depth + coastal_gradient + noise - 0.85, 0.0, 5.5)
    depth_100yr = depth_100yr.astype(np.float32)
    depth_10yr = np.clip(depth_100yr * 0.55 - 0.15, 0.0, 4.0).astype(np.float32)

    transform = from_bounds(west, south, east, north, width, height)
    with rasterio.open(
        target,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=2,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
        nodata=-9999.0,
    ) as dst:
        dst.write(depth_10yr, 1)
        dst.write(depth_100yr, 2)
        dst.set_band_description(1, "SYNTHETIC_10yr_flood_depth_m")
        dst.set_band_description(2, "SYNTHETIC_100yr_flood_depth_m")
        dst.update_tags(SOURCE="SYNTHETIC_DEMO_RASTER_NOT_REAL_HAZARD")

    return target


def get_hazard_raster_path() -> tuple[Path, bool]:
    """Return ``(raster_path, is_synthetic)``. Uses real GeoTIFF in ``data/hazard/`` if present."""
    cfg = load_config("data")["hazard"]
    hazard_dir = resolve_project_path(cfg["dir"])
    hazard_dir.mkdir(parents=True, exist_ok=True)
    synth_name = cfg["synthetic_filename"]

    real_tifs = sorted(
        [
            p
            for p in hazard_dir.iterdir()
            if p.suffix.lower() in {".tif", ".tiff"} and p.name != synth_name
        ]
    )
    if real_tifs:
        return real_tifs[0], False

    synth_path = hazard_dir / synth_name
    if not synth_path.exists():
        generate_synthetic_hazard_raster(synth_path)
    return synth_path, True


def sample_flood_depths(
    lats: list[float] | np.ndarray,
    lons: list[float] | np.ndarray,
    raster_path: Path,
    return_period_years: int = 100,
) -> np.ndarray:
    """Sample flood depth (meters) at asset ``(lat, lon)`` coordinates using ``rasterio``."""
    lon_arr = np.asarray(lons, dtype=np.float64)
    lat_arr = np.asarray(lats, dtype=np.float64)
    with rasterio.open(raster_path) as src:
        if src.crs is None:
            raise ValueError(f"Hazard raster has no CRS: {raster_path.name}")
        if src.crs.is_geographic:
            xs, ys = lon_arr, lat_arr
        else:
            xs, ys = transform("EPSG:4326", src.crs, lon_arr.tolist(), lat_arr.tolist())
            xs, ys = np.asarray(xs), np.asarray(ys)
        coords = list(zip(xs, ys))
        band_idx = 1 if (src.count >= 2 and return_period_years <= 20) else min(2, src.count)
        vals = np.array([float(v[0]) for v in src.sample(coords, indexes=band_idx)], dtype=np.float32)
        nodata = src.nodata
        if nodata is not None:
            vals = np.where(np.isclose(vals, nodata), 0.0, vals)
        # If single-band raster and 10-yr requested, scale transparently (ASSUMPTION)
        if src.count == 1 and return_period_years <= 20:
            vals = vals * 0.55
    return np.clip(vals, 0.0, 20.0)


def generate_sample_portfolio(out_csv: Path | None = None, n_assets: int | None = None) -> Path:
    """Generate a ~200-asset demo CSV (id, lat, lon, building_type, value)."""
    cfg = load_config("data")["portfolio"]
    target = out_csv or resolve_project_path(cfg["sample_csv"])
    target.parent.mkdir(parents=True, exist_ok=True)
    n = int(n_assets if n_assets is not None else cfg["num_demo_assets"])
    rng = np.random.default_rng(int(cfg["seed"]))

    west, south, east, north = DEMO_BOUNDS
    # Mix clustered urban corridors + scattered assets inside DEMO_BOUNDS
    lats = rng.uniform(south + 0.02, north - 0.02, size=n)
    lons = rng.uniform(west + 0.02, east - 0.02, size=n)
    btypes = rng.choice(["residential", "commercial", "industrial"], size=n, p=[0.60, 0.25, 0.15])

    values = np.empty(n, dtype=np.float64)
    for i, bt in enumerate(btypes):
        if bt == "residential":
            values[i] = np.round(rng.lognormal(mean=np.log(380_000), sigma=0.45), -3)
        elif bt == "commercial":
            values[i] = np.round(rng.lognormal(mean=np.log(1_850_000), sigma=0.60), -3)
        else:
            values[i] = np.round(rng.lognormal(mean=np.log(3_400_000), sigma=0.65), -3)

    df = pd.DataFrame(
        {
            "id": [f"ASSET-{i + 1:04d}" for i in range(n)],
            "lat": np.round(lats, 6),
            "lon": np.round(lons, 6),
            "building_type": btypes,
            "value": values.astype(np.int64),
        }
    )
    df.to_csv(target, index=False)
    return target


def load_or_create_sample_portfolio() -> pd.DataFrame:
    """Load the demo asset portfolio CSV, creating it if absent."""
    cfg = load_config("data")["portfolio"]
    csv_path = resolve_project_path(cfg["sample_csv"])
    if not csv_path.exists():
        generate_sample_portfolio(csv_path)
    return pd.read_csv(csv_path)


def validate_portfolio_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate required columns (id, lat, lon, building_type, value) on an asset CSV."""
    required = {"id", "lat", "lon", "building_type", "value"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Portfolio CSV missing required columns: {sorted(missing)}")
    out = df.copy()
    out["lat"] = pd.to_numeric(out["lat"], errors="coerce")
    out["lon"] = pd.to_numeric(out["lon"], errors="coerce")
    out["value"] = pd.to_numeric(out["value"], errors="coerce")
    out = out.dropna(subset=["lat", "lon", "value"]).reset_index(drop=True)
    out["building_type"] = out["building_type"].astype(str).str.lower().str.strip()
    return out


def validate_hazard_raster_crs(raster_path: Path) -> dict[str, Any]:
    """Validate that a flood raster has a CRS and report whether it is geographic."""
    with rasterio.open(raster_path) as src:
        if src.crs is None:
            raise ValueError(f"Hazard raster has no CRS: {raster_path.name}")
        epsg = src.crs.to_epsg()
        if epsg is None:
            raise ValueError(f"Hazard raster has an unsupported/non-EPSG CRS: {src.crs}")
        return {
            "crs": src.crs.to_string(),
            "epsg": epsg,
            "is_geographic": bool(src.crs.is_geographic),
            "bounds": tuple(src.bounds),
        }
