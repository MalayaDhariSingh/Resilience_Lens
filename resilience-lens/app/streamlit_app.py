"""Resilience Lens — Two-Tab Streamlit Application (Phase 6).

Tab 1: Damage & Recovery (xBD satellite damage segmentation, simulated cloud occlusion &
       spatial imputation, Monte Carlo Q(t) recovery curves with uncertainty bands)
Tab 2: Resilience Score (Flood hazard GeoTIFF sampling, Huizinga et al. 2017 JRC curves,
       IPCC risk x recovery resilience score, OpenStreetMap portfolio map, CSV export)

Includes a visible Assumptions & Limitations section distinguishing SOURCED parameters
from ASSUMPTION placeholders.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure project root is importable when launched via `streamlit run app/streamlit_app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import folium
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_folium import st_folium

from src.cloud.impute import impute_occluded_damage
from src.cloud.simulate import apply_synthetic_clouds
from src.config import load_config, resolve_project_path
from src.models import DAMAGE_CLASS_NAMES
from src.models.predict import load_trained_model, predict_pair
from src.recovery.recovery_model import (
    extract_building_damage_counts,
    extract_building_instances,
    simulate_area_recovery,
    simulate_building_recovery,
    threshold_days_summary,
)
from src.resilience.hazard import load_or_create_sample_portfolio, validate_portfolio_df
from src.resilience.scorer import score_portfolio

# Distinct RGBA colors for classes 0..4 (0=transparent background)
CLASS_COLORS_RGB = {
    0: (0, 0, 0),
    1: (46, 204, 113),   # no-damage: green
    2: (241, 196, 15),   # minor-damage: yellow
    3: (230, 126, 34),   # major-damage: orange
    4: (231, 76, 60),    # destroyed: red
}


@st.cache_resource
def get_cached_model(model_choice: str):
    """Load and cache the selected damage segmentation checkpoint on CPU."""
    out_dir = resolve_project_path(load_config("model")["outputs"]["dir"])
    if model_choice == "SegFormer-b0 (mit-b0)":
        for fname in ("segformer_full_best.pt", "segformer_quick_best.pt"):
            if (out_dir / fname).exists():
                return load_trained_model(out_dir / fname, model_type="segformer")
    else:
        for fname in ("unet_full_best.pt", "unet_quick_best.pt"):
            if (out_dir / fname).exists():
                return load_trained_model(out_dir / fname, model_type="unet")
    return load_trained_model(None)


@st.cache_data
def load_test_manifest() -> pd.DataFrame:
    """Load cached xBD test split manifest for Tab 1 scene selection."""
    data_cfg = load_config("data")["xbd"]
    pdir = resolve_project_path(data_cfg["processed_dir"])
    for name in ("manifest_full.csv", "manifest_quick.csv"):
        mpath = pdir / name
        if mpath.exists():
            df = pd.read_csv(mpath)
            test_df = df[df["split"] == "test"].copy()
            # Prefer scenes with buildings
            test_df["bld_px"] = test_df["px_1"] + test_df["px_2"] + test_df["px_3"] + test_df["px_4"]
            test_df["high_damage_px"] = test_df["px_3"] + test_df["px_4"]
            return test_df.sort_values(["high_damage_px", "bld_px"], ascending=False).reset_index(drop=True)
    return pd.DataFrame()


def overlay_damage_mask(rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """Blend 5-class damage mask (classes 1..4) onto an RGB image."""
    out = rgb.astype(np.float32).copy()
    for cls_id in (1, 2, 3, 4):
        sel = mask == cls_id
        if sel.any():
            color = np.array(CLASS_COLORS_RGB[cls_id], dtype=np.float32)
            out[sel] = (1.0 - alpha) * out[sel] + alpha * color
    return np.clip(out, 0, 255).astype(np.uint8)


def render_tab1_damage_recovery() -> None:
    st.subheader("Satellite Building Damage & Post-Disaster Recovery")
    st.info(
        "**ASSUMPTION NOTICE:** xBD contains no ground-truth recovery time, outage, or claims data. "
        "The recovery curves below use assumption-based lognormal repair distributions (supplemented by "
        "FEMA Hazus Flood depth-restoration bounds in Tab 2) and require calibration with real claims or outage records."
    )

    test_df = load_test_manifest()
    if test_df.empty:
        st.warning("No preprocessed xBD test crops found in `data/processed/`. Run `python -m src.data.preprocess_xbd` first.")
        return

    col_cfg1, col_cfg2, col_cfg3 = st.columns([2, 1.5, 1.5])
    with col_cfg1:
        events = sorted(test_df["event"].unique().tolist())
        sel_event = st.selectbox("Held-out Test Disaster Event", events, index=0)
        ev_df = test_df[test_df["event"] == sel_event].head(30).reset_index(drop=True)
        crop_idx = st.selectbox(
            "Sample 256×256 Scene",
            list(range(len(ev_df))),
            format_func=lambda i: f"{ev_df.loc[i, 'crop_id']} (bld px: {int(ev_df.loc[i, 'bld_px'])})",
        )
    with col_cfg2:
        model_choice = st.selectbox("Damage Model (CPU)", ["SegFormer-b0 (mit-b0)", "U-Net (ResNet18)"])
        smoke_mode = st.checkbox("Smoke-tinted occlusion", value=False)
    with col_cfg3:
        cloud_pct = st.slider("Simulated Cloud Cover (%)", min_value=0, max_value=60, value=30, step=5)
        horizon_days = st.slider("Recovery Horizon (days)", min_value=90, max_value=730, value=365, step=30)

    row = ev_df.iloc[crop_idx]
    pdir = resolve_project_path(load_config("data")["xbd"]["processed_dir"])
    pre_rgb = np.asarray(Image.open(pdir / row["pre_path"]).convert("RGB"))
    post_rgb = np.asarray(Image.open(pdir / row["post_path"]).convert("RGB"))
    gt_mask = np.asarray(Image.open(pdir / row["mask_path"]), dtype=np.uint8)

    try:
        model, mtype = get_cached_model(model_choice)
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    if cloud_pct > 0:
        clouded_post, true_cloud_mask = apply_synthetic_clouds(
            post_rgb, coverage=cloud_pct / 100.0, seed=42 + int(crop_idx), smoke_mode=smoke_mode
        )
    else:
        clouded_post = post_rgb
        true_cloud_mask = np.zeros(post_rgb.shape[:2], dtype=bool)

    pred_clouded = predict_pair(model, pre_rgb, clouded_post)
    if cloud_pct > 0:
        pre_ref = predict_pair(model, pre_rgb, pre_rgb)
        imp_res = impute_occluded_damage(
            clouded_post,
            pred_clouded["probs"],
            pred_clouded["building_prob"],
            pre_building_prob=pre_ref["building_prob"],
        )
        final_mask = imp_res["imputed_mask"]
    else:
        imp_res = None
        final_mask = pred_clouded["pred_mask"]

    # Visual comparison row
    c1, c2, c3, c4 = st.columns(4)
    c1.image(pre_rgb, caption="Pre-Disaster (RGB)", use_container_width=True)
    c2.image(
        clouded_post,
        caption=f"Post-Disaster ({cloud_pct}% synthetic cloud)",
        use_container_width=True,
    )
    c3.image(
        overlay_damage_mask(clouded_post, pred_clouded["pred_mask"]),
        caption=f"Prediction: No Cloud Handling ({mtype})",
        use_container_width=True,
    )
    c4.image(
        overlay_damage_mask(pre_rgb, final_mask),
        caption="Prediction + Spatial Imputation" if cloud_pct > 0 else "Ground Truth Overlay",
        use_container_width=True,
    )

    if cloud_pct > 0 and imp_res is not None:
        st.caption(
            f"Legend: Green = no-damage | Yellow = minor | Orange = major | Red = destroyed. "
            f"Detected occluded area: {imp_res['occluded_mask'].mean() * 100:.1f}% "
            f"(simulated mask: {true_cloud_mask.mean() * 100:.1f}%). "
            f"Visible donor buildings: {imp_res['num_visible_buildings']}, "
            f"Imputed occluded buildings: {imp_res['num_imputed_buildings']}."
        )
        with st.expander("Show Ground-Truth Mask vs Imputed Prediction"):
            g1, g2 = st.columns(2)
            g1.image(overlay_damage_mask(post_rgb, gt_mask), caption="xBD Ground Truth", use_container_width=True)
            g2.image(overlay_damage_mask(pre_rgb, final_mask), caption="Imputed Prediction", use_container_width=True)
    else:
        st.caption("Legend: Green = no-damage | Yellow = minor | Orange = major | Red = destroyed.")

    # Phase 4 Recovery Curve & Uncertainty Summary
    st.markdown("### Area Downtime & Recovery Trajectory (Monte Carlo, 500 draws)")
    bld_counts = extract_building_damage_counts(final_mask)
    rec = simulate_area_recovery(bld_counts, horizon_days=horizon_days)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Detected Buildings", f"{rec['total_buildings']}")
    ri = rec["resilience_index"]
    m2.metric("Cimellaro Resilience Index", f"{ri['median']:.1f}%", f"10th–90th: {ri['p10']:.1f}%–{ri['p90']:.1f}%")
    lor = rec["loss_of_resilience"]
    m3.metric("Bruneau Loss of Resilience", f"{lor['median']:.0f} %-d", f"10th–90th: {lor['p10']:.0f}–{lor['p90']:.0f}")
    m4.metric("Destroyed / Major Bldgs", f"{bld_counts[4]} / {bld_counts[3]}")

    t50 = threshold_days_summary(np.asarray(rec["q_draws"]), np.asarray(rec["t_days"]), 50.0)
    t90 = threshold_days_summary(np.asarray(rec["q_draws"]), np.asarray(rec["t_days"]), 90.0)
    th1, th2 = st.columns(2)
    for col, result, label in ((th1, t50, "ASSUMPTION Days to 50% Functionality"), (th2, t90, "ASSUMPTION Days to 90% Functionality")):
        with col:
            if result["status"] == "never_recovered":
                col.metric(label, "Never recovered", f"Never within horizon: {result['never_recovered']} draws")
            else:
                never_text = f" | Never recovered: {result['never_recovered']} draws" if result["never_recovered"] else ""
                col.metric(label, f"{result['median']:.0f} days", f"10th–90th: {result['p10']:.0f}–{result['p90']:.0f} days{never_text}")

    col_plot, col_tbl = st.columns([2, 1])
    with col_plot:
        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        t = rec["t_days"]
        ax.fill_between(t, rec["q_p10"], rec["q_p90"], alpha=0.25, color="#1f77b4", label="10th–90th percentile band")
        ax.plot(t, rec["q_median"], color="#1f77b4", linewidth=2.2, label="Median functionality Q(t)")
        ax.axhline(100.0, linestyle="--", color="gray", linewidth=0.9)
        ax.set_ylim(0, 105)
        ax.set_xlim(0, horizon_days)
        ax.set_xticks(np.linspace(0, horizon_days, 7))
        ax.set_xlabel("Days Since Disaster (t)")
        ax.set_ylabel("Area Functionality Q(t) [%]")
        ax.set_title("Post-Disaster Functionality Recovery (ASSUMPTION-based)", pad=12)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_tbl:
        summary_rows = [
            {"Damage Class": DAMAGE_CLASS_NAMES[c], "Detected Buildings": bld_counts[c]}
            for c in (1, 2, 3, 4)
        ]
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    st.markdown("### ASSUMPTION-Based Per-Building Recovery Summary")
    st.caption("Building localization: connected-component proxy over predicted mask; not xBD polygon-derived buildings.")
    building_rows = extract_building_instances(final_mask)
    if building_rows:
        building_table = []
        for row in building_rows:
            damage_cls = row["predicted_damage_class"]
            if damage_cls in (1, 2, 3, 4):
                building_rec = simulate_building_recovery(damage_cls, n_draws=500, horizon_days=horizon_days)
                downtime = building_rec["downtime_days"]
                building_table.append({
                    "building id": row["building_id"],
                    "predicted damage class": row["predicted_damage_name"],
                    "median recovery days": downtime["median"],
                    "p10": downtime["p10"],
                    "p90": downtime["p90"],
                })
        st.dataframe(pd.DataFrame(building_table).head(200), use_container_width=True, hide_index=True)
    else:
        st.info("No connected building components met the minimum pixel threshold.")

    st.markdown("### Model Quality (Held-Out Test Events)")
    selected_model_key = "segformer" if model_choice.startswith("SegFormer") else "unet"
    selected_model_name = "SegFormer-b0 (mit-b0)" if selected_model_key == "segformer" else "U-Net (ResNet18)"
    metrics_path = resolve_project_path(f"outputs/{selected_model_key}_full_metrics.json")
    if not metrics_path.exists():
        metrics_path = resolve_project_path(f"outputs/{selected_model_key}_quick_metrics.json")
    if metrics_path.exists():
        metrics_report = json.loads(metrics_path.read_text(encoding="utf-8"))
        overall = metrics_report["test_metrics"]
        st.caption(f"Metrics belong to: **{selected_model_name}** ({metrics_report['mode']} checkpoint)")
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Damage Macro F1", f"{overall['damage_macro_f1']:.3f}")
        q2.metric("Pixel Accuracy", f"{overall['overall_accuracy']:.3f}")
        q3.metric("Macro IoU", f"{overall['macro_iou']:.3f}")
        q4.metric("Macro F1", f"{overall['macro_f1']:.3f}")
        pc_rows = [{"class": name, **stats} for name, stats in overall["per_class"].items()]
        st.dataframe(pd.DataFrame(pc_rows), use_container_width=True, hide_index=True)
        weak = [name for name, stats in overall["per_class"].items() if name != "background" and stats["f1"] < 0.30]
        if weak:
            st.warning("Weak held-out classes: " + ", ".join(weak) + ". Overall accuracy should not be interpreted as reliable damage localization.")
        cm_path = resolve_project_path("outputs/confusion_matrix.png")
        if cm_path.exists():
            st.image(str(cm_path), caption="Held-out confusion matrix", use_container_width=True)
    else:
        st.info("Run `python -m src.models.evaluate --quick` or `--checkpoint ...` to generate held-out metrics.")

    st.caption("Pixel accuracy is inflated by the dominant background class; Damage Macro F1 is the headline damage-quality metric.")

    st.markdown("### Cloud Robustness")
    cloud_csv = resolve_project_path("outputs/cloud_eval_table.csv")
    cloud_chart = resolve_project_path("outputs/cloud_robustness_curve.png")
    if cloud_csv.exists():
        cloud_df = pd.read_csv(cloud_csv)
        st.dataframe(cloud_df, use_container_width=True)
        if "imputed_dmg_mF1" in cloud_df and cloud_df["imputed_dmg_mF1"].max() < cloud_df["no_handling_dmg_mF1"].max():
            st.caption("The simplified imputation may not help; weak or no improvement is reported plainly.")
    if cloud_chart.exists():
        st.image(str(cloud_chart), caption="Accuracy and damage F1 versus synthetic cloud coverage", use_container_width=True)


def render_tab2_resilience_score() -> None:
    st.subheader("Portfolio Flood Risk & Climate Resilience Score")

    dd_cfg = load_config("depth_damage")
    sc_cfg = load_config("scenarios")

    col_u1, col_u2 = st.columns([1.4, 1.6])
    with col_u1:
        source_mode = st.radio(
            "Asset Portfolio Source",
            ["Built-in 200-asset demo CSV", "Upload custom CSV (id, lat, lon, building_type, value)"],
        )
        uploaded_file = None
        if source_mode.startswith("Upload"):
            uploaded_file = st.file_uploader("Upload asset CSV", type=["csv"])

        if uploaded_file is not None:
            try:
                raw_df = pd.read_csv(uploaded_file)
                portfolio_df = validate_portfolio_df(raw_df)
            except Exception as exc:
                st.error(f"Invalid CSV: {exc}")
                return
        else:
            portfolio_df = load_or_create_sample_portfolio()

    with col_u2:
        regions = list(dd_cfg["curves"].keys())
        default_idx = regions.index(dd_cfg["default_region"]) if dd_cfg["default_region"] in regions else 0
        sel_region = st.selectbox("JRC Depth-Damage Region", regions, index=default_idx)

        btype_mode = st.selectbox(
            "Building Type Curve Mode",
            ["Use CSV building_type column", "residential", "commercial", "industrial"],
        )
        btype_override = None if btype_mode.startswith("Use CSV") else btype_mode

        sc_keys = list(sc_cfg["scenarios"].keys())
        sel_sc_key = st.selectbox(
            "Climate Scenario",
            sc_keys,
            format_func=lambda k: sc_cfg["scenarios"][k]["label"],
        )

        c_rp, c_mult = st.columns(2)
        with c_rp:
            rp_years = st.selectbox("Return Period (years)", [100, 10], index=0)
        with c_mult:
            default_mult = float(sc_cfg["scenarios"][sel_sc_key]["hazard_depth_multiplier"])
            mult = st.slider(
                "Hazard Depth Multiplier (ASSUMPTION)",
                min_value=0.8,
                max_value=2.0,
                value=default_mult,
                step=0.05,
            )

    scored = score_portfolio(
        portfolio_df=portfolio_df,
        region=sel_region,
        scenario_key=sel_sc_key,
        return_period_years=rp_years,
        custom_multiplier=mult,
        building_type_override=btype_override,
    )
    summary = scored["summary"]
    assets_df = scored["assets"]

    if summary["is_synthetic_hazard"]:
        st.warning(
            f"**SYNTHETIC DEMO HAZARD RASTER IN USE** (`{summary['hazard_raster']}`). "
            "No real GeoTIFF was found in `./data/hazard/`. Place a free WRI Aqueduct or JRC Global Flood Hazard `.tif` "
            "in `./data/hazard/` for real geographic flood depths."
        )
    else:
        st.success(f"Using local GeoTIFF hazard raster: `{summary['hazard_raster']}`")

    # Portfolio KPIs
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Assets", f"{summary['num_assets']}")
    k2.metric("Avg Resilience Score", f"{summary['avg_resilience_score']:.1f} / 100")
    k3.metric("Flooded Assets (>1 cm)", f"{summary['flooded_assets_count']}")
    k4.metric("Portfolio Value", f"${summary['total_portfolio_value_usd'] / 1e6:,.1f}M")
    k5.metric(
        "Expected Flood Loss",
        f"${summary['total_expected_loss_usd'] / 1e6:,.2f}M",
        f"{summary['portfolio_loss_pct']:.2f}% of value",
    )

    col_map, col_hist = st.columns([1.4, 1.0])
    with col_map:
        center_lat = float(assets_df["lat"].mean())
        center_lon = float(assets_df["lon"].mean())
        m = folium.Map(location=[center_lat, center_lon], zoom_start=11, tiles="OpenStreetMap")
        if len(assets_df) > 0:
            lat_min, lat_max = float(assets_df["lat"].min()), float(assets_df["lat"].max())
            lon_min, lon_max = float(assets_df["lon"].min()), float(assets_df["lon"].max())
            lat_pad = max((lat_max - lat_min) * 0.08, 0.002)
            lon_pad = max((lon_max - lon_min) * 0.08, 0.002)
            bounds = [[lat_min - lat_pad, lon_min - lon_pad], [lat_max + lat_pad, lon_max + lon_pad]]
            m.fit_bounds(bounds, padding=(20, 20))
        for _, r in assets_df.iterrows():
            score = float(r["resilience_score"])
            color = "#2ecc71" if score >= 80 else ("#f39c12" if score >= 50 else "#e74c3c")
            popup_html = (
                f"<b>{r['id']}</b> ({r['building_type']})<br>"
                f"Score: {score:.1f}/100<br>"
                f"Flood Depth: {r['effective_depth_m']:.2f} m<br>"
                f"Damage Ratio: {r['damage_ratio'] * 100:.1f}%<br>"
                f"Downtime: {r['downtime_median_days']:.0f}d "
                f"(p10–p90: {r['downtime_p10_days']:.0f}–{r['downtime_p90_days']:.0f}d)"
            )
            folium.CircleMarker(
                location=[r["lat"], r["lon"]],
                radius=5,
                color=color,
                fill=True,
                fill_opacity=0.8,
                popup=folium.Popup(popup_html, max_width=240),
                tooltip=(
                    f"{r['id']} | Score {score:.1f}/100 | Depth {r['effective_depth_m']:.2f} m | "
                    f"Downtime {r['downtime_median_days']:.0f}d "
                    f"({r['downtime_p10_days']:.0f}–{r['downtime_p90_days']:.0f}d)"
                ),
            ).add_to(m)
        st_folium(m, width=None, height=400, returned_objects=[])

    with col_hist:
        fig, ax = plt.subplots(figsize=(5.5, 4.0))
        ax.hist(assets_df["resilience_score"], bins=20, range=(0, 100), color="#2b8cbe", edgecolor="white")
        ax.set_xlabel("Asset Resilience Score (0–100)")
        ax.set_ylabel("Asset Count")
        ax.set_title(f"Portfolio Score Distribution ({sel_region})")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("### Worst 10 Assets (Lowest Resilience Score)")
    display_cols = [
        "id",
        "building_type",
        "value",
        "effective_depth_m",
        "damage_ratio",
        "expected_loss_usd",
        "downtime_median_days",
        "downtime_p10_days",
        "downtime_p90_days",
        "resilience_score",
        "jrc_curve_status",
    ]
    st.dataframe(scored["worst_10"][display_cols], use_container_width=True, hide_index=True)

    st.download_button(
        "Download Full Scored Portfolio CSV",
        data=assets_df.to_csv(index=False).encode("utf-8"),
        file_name=f"resilience_scores_{sel_region.lower().replace(' ', '_')}_{sel_sc_key}.csv",
        mime="text/csv",
    )


def render_assumptions_and_provenance() -> None:
    """Always-accessible summary distinguishing SOURCED data from ASSUMPTIONS."""
    with st.expander("Assumptions, Limitations & Sourced Provenance", expanded=False):
        rec_cfg = load_config("recovery")
        dd_cfg = load_config("depth_damage")

        st.markdown(
            """
### Sourced vs. Assumption Breakdown
- **SOURCED — FEMA Hazus 6.1 Flood Model Technical Manual (`fema_hazus-flood-model-technical-manual-6-1.pdf`):**
  - *Tables 6-4 through 6-15 (PDF pp. 54–57):* Deterministic **Maximum Days for Restoration** by flood depth (ft) and occupancy (`RES1`, `COM1`, `IND1`, etc.). Used in Tab 2 flood recovery.
- **SOURCED — Huizinga et al. (2017), JRC Global Flood Depth-Damage Functions (`global_flood_depth-damage_functions__10042017.pdf`):**
  - *Tables 3-1 through 3-13 (PDF pp. 16–34):* Flood depth-damage curves (0–6 m) for **North America** (Tables 3-4, 3-8, 3-12), **Asia** (Tables 3-2, 3-6, 3-11), **South America** (Tables 3-5, 3-9, 3-13), **Africa** residential/industrial (Tables 3-1, 3-10), and **Oceania** residential/commercial (Tables 3-3, 3-7).
  - *Important scope note:* JRC curves are **flood-only**, whereas the Tab 1 satellite damage model covers multi-hazard disasters (tornado, hurricane, tsunami, flood, wildfire).

### Explicit Assumptions (`ASSUMPTION`) & Simplified Components
1. **xBD-to-HAZUS Damage Mapping & Lognormal Recovery Parameters (`ASSUMPTION`):** The Hazus Flood manual does not provide Earthquake/Hurricane discrete damage-state lognormal `(median, beta)` curves. Therefore, `xbd_to_hazus_mapping` and `recovery_distributions` in `configs/recovery.yaml` are labeled `ASSUMPTION`, and xBD has no ground-truth recovery data.
2. **Missing JRC Continent/Sector Tables (`ASSUMPTION`):** In the JRC PDF, Africa has no commerce table, Oceania has no industry table, and Europe (Appendix F, pp. 104–106) contains figures only without numeric tables; proxy curves are used and marked `ASSUMPTION`.
3. **Climate Scenario Multiplier (`ASSUMPTION`):** "Future climate (RCP 4.5 / SSP2-4.5 equivalent)" uses an adjustable flood-depth multiplier (`1.25×` default) as a transparent simplification, NOT a downscaled climate projection.
4. **Synthetic Flood Hazard Raster (`ASSUMPTION` if no `.tif` supplied):** When `./data/hazard/` contains no WRI Aqueduct / JRC GeoTIFF, a synthetic 2-band demo raster is generated so the app runs offline.
5. **Lightweight Model & Cloud Approximations:**
   - 6-channel pre/post concatenation is a lightweight approximation of ChangeFormer (Bandara & Patel, 2022), and the auxiliary building head is a simplified version of the xView2 two-stage approach, trained on a CPU-friendly subset of 1,600 crops.
   - Cloud occlusion uses procedural multi-octave noise (unless offline CloudSEN12 masks are provided), and spatial imputation is a simplified hot-deck approximation of Abuoliem et al. (Scientific Reports, 2026), NOT an exact reproduction.
"""
        )

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Loaded Recovery Distribution Status (`configs/recovery.yaml`)**")
            rec_rows = [
                {
                    "xBD Class": v["name"],
                    "Median (d)": v["median_days"],
                    "Beta": v["beta"],
                    "Status": v["status"],
                }
                for v in rec_cfg["recovery_distributions"].values()
            ]
            st.dataframe(pd.DataFrame(rec_rows), use_container_width=True, hide_index=True)
        with col_b:
            st.markdown("**Loaded JRC Curve Status (`configs/depth_damage.yaml`)**")
            jrc_rows = []
            for reg, sectors in dd_cfg["curves"].items():
                for sec, info in sectors.items():
                    jrc_rows.append(
                        {
                            "Region": reg,
                            "Type": sec,
                            "Status": info["status"],
                            "PDF Page": info.get("pdf_page") or "-",
                        }
                    )
            st.dataframe(pd.DataFrame(jrc_rows), use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(page_title="Resilience Lens", layout="wide")
    st.title("Resilience Lens")
    st.caption(
        "100% Free & Open-Source CPU Prototype — Post-Disaster Damage, Cloud Imputation, "
        "Recovery Uncertainty & Climate Flood Resilience Scoring"
    )

    tab1, tab2 = st.tabs(["1. Damage & Recovery", "2. Resilience Score"])
    with tab1:
        render_tab1_damage_recovery()
    with tab2:
        render_tab2_resilience_score()

    st.divider()
    render_assumptions_and_provenance()

    st.caption("Tab 1 uses ASSUMPTION-based lognormal recovery distributions because xBD has no recovery labels. Tab 2 is flood-only and uses sourced JRC/Hazus tables; it is a different recovery model, not the same calibration.")


if __name__ == "__main__":
    main()
