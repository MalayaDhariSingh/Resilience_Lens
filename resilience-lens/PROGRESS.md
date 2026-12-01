# Resilience Lens — Progress Log

## Phase 1: Project Setup
- Created directory layout (`src/data`, `src/models`, `src/recovery`, `src/resilience`, `src/cloud`, `app`, `configs`, `tests`, `data`, `outputs`) inside `resilience-lens`.
- Set up Python 3.12 virtual environment (`.venv`) with CPU-only PyTorch (`2.15.0+cpu`), `segmentation-models-pytorch`, `transformers`, `rasterio`, `pymupdf`, `pdfplumber`, `streamlit`, `folium`, `pydeck`, and `pytest`.
- Added YAML configs in `configs/` (`data.yaml`, `model.yaml`, `cloud.yaml`, `recovery.yaml`, `depth_damage.yaml`, `scenarios.yaml`) with explicit `ASSUMPTION` tags on unverified placeholders.
- Added `.gitignore` excluding `data/`, raw archives, PDFs/Excels, `.venv/`, and large checkpoints.
- Added unit tests for every module (`9 passed in 0.19s`) and verified `python -m src.data.check_data`.

## Phase 1 Task 1: Held-Out Model Quality Outputs
- Added `src/models/evaluate.py` (`--quick`) to evaluate the trained model across `hurricane-michael`, `joplin-tornado`, and `sunda-tsunami`, writing `outputs/metrics.json` and `outputs/confusion_matrix.png`.
- Baseline quick U-Net result: overall accuracy `0.9200`, macro IoU `0.3360`, macro F1 `0.4256`, and damage macro F1 `0.2890`; minor-damage F1 is only `0.0244` and remains weak. `sunda-tsunami` minor/destroyed support is zero or absent, so that event's per-class zeros are reported rather than treated as strong evidence.
- Existing cloud table and chart are retained; it measures 0/15/30/45/60% coverage for clean, unhandled, and simplified hot-deck imputation.

## Extraction & Preprocessing
- Extracted xBD `train` (2,799 pairs), `test` (933 pairs), `hold` (933 pairs), and a 4-disaster `tier3` subset (`joplin-tornado`, `moore-tornado`, `nepal-flooding`, `sunda-tsunami`: 1,143 pairs) into `data/xbd/`. Verified all splits include post-disaster label JSONs.
- Built `src/data/preprocess_xbd.py` to rasterize building polygons into classes `0–4` (`255` ignore for `un-classified`) and cache 256×256 class-balanced crops in `data/processed/` using an **event-disjoint** split:
  - Train (9 events, 1,600 crops): `hurricane-harvey`, `hurricane-matthew`, `hurricane-florence`, `nepal-flooding`, `moore-tornado`, `santa-rosa-wildfire`, `socal-fire`, `mexico-earthquake`, `guatemala-volcano`.
  - Val (2 unseen events, 400 crops): `palu-tsunami`, `midwest-flooding`.
  - Test (3 unseen events, 400 crops): `joplin-tornado`, `hurricane-michael`, `sunda-tsunami`.
  - `--quick` subset: 200 crops (`130 / 35 / 35`).

## Phase 2: Tab 1 Building Damage Models
- Implemented 6-channel pre+post early fusion (lightweight approximation of ChangeFormer, Bandara & Patel 2022), Focal Loss (Lin et al., 2017) + Soft Dice Loss + auxiliary building localization head (simplified xView2 2-stage idea).
- Trained and evaluated on held-out unseen disaster events (`test` = 400 crops, 8 epochs, CPU):
  - **Model A (`unet`, ResNet18 ImageNet, 4347s):** Overall Acc `0.8841`, Macro IoU `0.3280`, Macro F1 `0.4172`, Damage Macro F1 `0.2815` (`background` F1 `0.9601`, `no-damage` `0.4765`, `minor-damage` `0.0288`, `major-damage` `0.1471`, `destroyed` `0.4736`).
  - **Model B (`segformer`, `nvidia/mit-b0`, 2295s):** Overall Acc `0.8593`, Macro IoU `0.3241`, Macro F1 `0.4223`, Damage Macro F1 `0.2913` (`background` F1 `0.9466`, `no-damage` `0.4025`, `minor-damage` `0.1824`, `major-damage` `0.0963`, `destroyed` `0.4838`).
- Verified `src/models/predict.py`, `src/models/compare.py`, and saved checkpoints/metrics/chart in `outputs/`.

## Phase 3: Cloud Robustness
- Implemented procedural multi-octave fractal cloud/smoke simulation (`src/cloud/simulate.py`, 0–60% coverage, optional offline CloudSEN12 support).
- Implemented occlusion detection (local brightness + Shannon entropy) and hot-deck spatial damage imputation (`src/cloud/impute.py`, labeled as a simplified approximation of Abuoliem et al., Scientific Reports 2026) using cloud-free `(pre, pre)` building localization (`pre_building_prob`) to avoid ground-truth leakage and suppress cloud false positives.
- Evaluated on 80 unseen test crops across 0%–60% coverage (`outputs/cloud_eval_table.csv`, `outputs/cloud_robustness_curve.png`):
  - At 30% cloud: Acc `0.7339 -> 0.8230`, mIoU `0.2331 -> 0.2661`, Damage mF1 `0.1655 -> 0.1940`.
  - At 60% cloud: Acc `0.5519 -> 0.7992`, mIoU `0.1615 -> 0.2288`, Damage mF1 `0.1013 -> 0.1311`.

## Phase 4: Downtime and Recovery Layer
- Inspected `fema_hazus-flood-model-technical-manual-6-1.pdf` (FEMA Hazus 6.1 **Flood** Model Technical Manual).
- Built `src/recovery/extract_hazus.py` and extracted all 12 GBS restoration-time tables (`Table 6-4` through `Table 6-15`, PDF pages 54–57) into `configs/recovery.yaml` labeled `SOURCED` with exact page/table references.
- Documented honestly that the Flood manual gives depth-binned deterministic `Maximum Days for Restoration` rather than discrete damage-state lognormal `(median, beta)` curves (which live in Earthquake/Hurricane manuals); therefore `xbd_to_hazus_mapping` and `recovery_distributions` remain explicitly labeled `ASSUMPTION`.
- Built `src/recovery/recovery_model.py` implementing Monte Carlo (500 draws) Cimellaro trigonometric recovery curves `Q(t)` with median + 10th–90th percentile uncertainty bands, Bruneau resilience triangle (`loss_of_resilience`), Cimellaro resilience index, and sourced Hazus flood depth restoration lookups (`tests/test_recovery.py`: 4/4 passed).

## Phase 5: Tab 2 Resilience Score
- Inspected `global_flood_depth-damage_functions__10042017.pdf` (Huizinga et al., 2017 JRC report) and built `src/resilience/extract_jrc.py` to extract Tables 3-1 through 3-13 (13 regional building curves across North America, Asia, South America, Africa, Oceania) into `configs/depth_damage.yaml` labeled `SOURCED` with exact page/table references; missing cells (Africa commerce, Oceania industry, Europe numeric tables) remain `ASSUMPTION`.
- Built `src/resilience/hazard.py` (rasterio GeoTIFF sampling, clearly-labeled SYNTHETIC 2-band demo flood raster generator, 200-asset demo CSV portfolio + upload validator) and `src/resilience/scorer.py` (IPCC risk framework + JRC depth-damage + RCP 4.5 / SSP2-4.5 adjustable multiplier + Phase 4 flood recovery).
- Verified `tests/test_resilience.py` (3/3 passed) and 200-asset portfolio scoring (`current` avg score `78.71`, expected loss `25.9%`; `future_rcp45_ssp245` avg score `76.09`, expected loss `28.81%`).

## Task 1–8 Progress Update
- Added held-out `src/models/evaluate.py`, `outputs/metrics.json`, and `outputs/confusion_matrix.png` with per-event/per-class IoU, F1, precision, recall, and distributions.
- Re-ran cloud robustness at 0/10/20/30/40/50/60%; imputation improved the quick U-Net in all nonzero levels tested.
- Added recovery threshold tiles, connected-component per-building proxy table, default high-damage scene ordering, and chart bounds/title cleanup.
- Added event-disjointness testing and JRC spot-check tests; 23 tests pass in the repository `.venv`.
- Added map bounds fitting and marker tooltips, CRS-aware real TIFF sampling, hazard README, JRC references, and expanded README/documentation.
- No retraining before/after improvement was claimed because a fast audit did not prove a class-collapse fix and full CPU retraining was not run in this pass.

## Requested Fix Pass — Thresholds, Map, Hazard, Metrics, and Split Integrity
- Corrected recovery thresholds to first-day `Q(t) >= threshold` semantics with `never_recovered` handling and a synthetic unit test.
- Switched Model Quality metrics with the U-Net/SegFormer dropdown; Damage Macro F1 is headline and background-inflated accuracy is noted.
- Added connected-component identical-value recovery explanation.
- Added continuous red-to-green portfolio markers, tooltip fields, padded asset-bounds fitting, and OpenStreetMap tiles.
- Made the synthetic hazard smooth with dry and positive-depth zones; verified 51 zero-depth demo assets and maximum 4.0958 m in a 200-asset check.
- Confirmed real raster auto-selection and CRS validation; real rasters hide the synthetic banner.
- Strengthened held-out event tests for configured and processed manifest splits; documented the train/val/test event table and Tab 1 versus Tab 2 recovery rationale.
- Final verification: 27 unit tests pass and the updated Streamlit app is running on port 8501.



