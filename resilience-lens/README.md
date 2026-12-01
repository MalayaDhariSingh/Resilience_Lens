# Resilience Lens

A free, open-source, CPU-only Streamlit prototype for post-disaster building damage and flood portfolio resilience.

## Tabs and setup

- Tab 1: 6-channel pre/post xBD segmentation, synthetic cloud/smoke, simplified imputation, Monte Carlo recovery, model metrics, and cloud robustness.
- Tab 2: portfolio CSV, JRC flood curves, FEMA HAZUS 6.1 restoration values, climate multipliers, and OpenStreetMap.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
streamlit run app/streamlit_app.py
```

## Training and evaluation

```powershell
python -m src.data.preprocess_xbd --force
python -m src.models.train --model unet --quick --epochs 3
python -m src.models.train --model unet --epochs 8
python -m src.models.train --model segformer --quick --epochs 3
python -m src.models.compare
python -m src.models.evaluate --quick
python -m src.cloud.evaluate_cloud --quick --n-crops 35
```

Quick mode uses 130/35/35 train/val/test crops and 3 epochs; full mode uses 1,600/400/400 crops and 8 epochs.

## Verified model results

| Metric | Quick U-Net (35 crops) | Full U-Net (400 crops) | Full SegFormer (400 crops) |
|---|---:|---:|---:|
| Overall accuracy | 0.9200 | 0.8841 | 0.8593 |
| Macro IoU | 0.3360 | 0.3280 | 0.3241 |
| Macro F1 | 0.4256 | 0.4172 | 0.4223 |
| Damage macro F1 | 0.2890 | 0.2815 | 0.2913 |

Quick held-out U-Net F1: background 0.9720, no-damage 0.4514, minor-damage 0.0244, major-damage 0.1873, destroyed 0.4930. Minor-damage is weak. Joplin major-damage F1 is 0.0074, and Sunda-Tsunami has sparse/absent minor/destroyed support.

True/predicted quick-test pixels: background 2,097,066/2,094,184; no-damage 96,173/102,710; minor 41,116/2,931; major 31,472/50,849; destroyed 21,769/36,922. This shows majority/background behavior and severe minor-damage underprediction.

### Cloud robustness

| Coverage | No handling accuracy | Imputed accuracy | No handling damage mF1 | Imputed damage mF1 |
|---:|---:|---:|---:|---:|
| 0% | 0.9200 | 0.9200 | 0.2890 | 0.2890 |
| 10% | 0.8976 | 0.9096 | 0.2380 | 0.2511 |
| 20% | 0.8681 | 0.8991 | 0.2066 | 0.2293 |
| 30% | 0.8378 | 0.8935 | 0.1874 | 0.2384 |
| 40% | 0.7933 | 0.8841 | 0.1712 | 0.2045 |
| 50% | 0.7507 | 0.8782 | 0.1534 | 0.1896 |
| 60% | 0.7067 | 0.8729 | 0.1316 | 0.1579 |

The chart is `outputs/cloud_robustness_curve.png`. Imputation improved accuracy and damage mF1 at every nonzero level in this quick evaluation, but this is not evidence for real-cloud generalization.

## Event-disjoint split

| Split | Events | Full / quick crops |
|---|---|---:|
| Train | hurricane-harvey, hurricane-matthew, hurricane-florence, nepal-flooding, moore-tornado, santa-rosa-wildfire, socal-fire, mexico-earthquake, guatemala-volcano | 1600 / 130 |
| Validation | palu-tsunami, midwest-flooding | 400 / 35 |
| Held-out test | hurricane-michael, joplin-tornado, sunda-tsunami | 400 / 35 |

Automated tests fail if an event appears in multiple splits or both configured train/test lists.

## Why the two recovery models differ

Tab 1 uses assumed lognormal repair distributions for xBD damage classes because xBD has no recovery, outage, or claims labels. Tab 2 is flood-only and uses sourced JRC depth-damage curves plus FEMA HAZUS restoration lookup values, so it follows a different recovery logic and calibration source.

## Limitations

- Tab 1 recovery distributions are ASSUMPTION-based because xBD has no recovery labels.
- Tab 2 combines sourced HAZUS restoration bounds with ASSUMPTION uncertainty and median scaling.
- Procedural clouds and hot-deck imputation are simplified approximations.
- The per-building table uses connected components, not xBD polygon localization.
- JRC gaps for Africa commerce, Oceania industry, and Europe use proxy/ASSUMPTION values.
- Climate multipliers are not downscaled projections.
- CPU-scale training does not establish production quality.

## Real flood raster

Place a free WRI Aqueduct or JRC `.tif` in `data/hazard/`; see `data/hazard/README.md`. The app validates CRS and switches to real-raster mode automatically. Do not commit copyrighted PDFs or proprietary downloads.

## Tab connection and client data

Tab 1 is multi-hazard satellite damage with assumed recovery distributions. Tab 2 is flood-only and uses sourced JRC/HAZUS values. Cross-tab import is skipped to avoid an unsupported cross-hazard mapping. Claims/outage data could calibrate Tab 1 recovery times; observed local portfolios and hazard data could calibrate JRC/HAZUS curves.

## Screenshots

Record demo screenshots after running `streamlit run app/streamlit_app.py`; no invented screenshots are included.
