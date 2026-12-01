# References

- Gupta et al., 2019, xBD: A Dataset for Assessing Building Damage from Satellite Imagery. Used for pre/post image pairs, building polygons, and four damage classes.
- Ronneberger, Fischer & Brox, 2015, U-Net: Convolutional Networks for Biomedical Image Segmentation. Used as the CPU-friendly U-Net damage segmentation backbone in `src/models/damage_models.py`.
- Xie et al., 2021, SegFormer: Simple and Efficient Design for Semantic Segmentation. Used for the optional mit-b0 6-channel model variant.
- Bandara & Patel, 2022, A Transformer-Based Siamese Network for Change Detection (ChangeFormer). Used only as the conceptual early-fusion inspiration in `src/models/damage_models.py`; the implementation is a simplified 6-channel approximation.
- Lin et al., 2017, Focal Loss for Dense Object Detection. Used in `src/models/losses.py` to reduce majority/background dominance.
- Abuoliem et al., 2026, Scientific Reports paper on cloud-occluded damage imputation; verify exact title and bibliographic detail. Used only as the conceptual source for simplified spatial hot-deck imputation in `src/cloud/impute.py`.
- Aybar et al., 2022, CloudSEN12. Referenced for optional offline cloud-mask provenance; `src/cloud/simulate.py` primarily uses procedural clouds.
- He et al., 2022, Masked Autoencoders Are Scalable Vision Learners. Referenced in project documentation as a possible improvement; not currently used in model training.
- FEMA, 2020? Hazus 6.1 Flood Model Technical Manual; verify edition/year before citation. Used for Tables 6-4 through 6-15 in `src/recovery/extract_hazus.py` and `configs/recovery.yaml`.
- Bruneau et al., 2003, A Framework to Quantitatively Assess and Enhance Seismic Resilience of Communities. Used for loss-of-resilience integration in `src/recovery/recovery_model.py`.
- Cimellaro, Reinhorn & Bruneau, 2010, Framework for Analytical Quantification of Disaster Resilience. Verify exact paper title/details. Used for trigonometric recovery curves and resilience index.
- van Vuuren et al., 2011, The Representative Concentration Pathways: An Overview. Verify exact use/details. Referenced only for scenario naming; implementation uses transparent multipliers, not a climate projection.
- Huizinga, De Moel & Szewczyk, 2017, Global Flood Depth-Damage Functions, JRC EUR 28552 EN. Used for sourced depth-damage tables in `configs/depth_damage.yaml` and `src/resilience/scorer.py`.
- World Resources Institute, Aqueduct Floods methodology and hazard maps. Used as a recommended external real-GeoTIFF source in `data/hazard/README.md`; verify current methodology URL/document.
- Joint Research Centre, Global Flood Hazard Maps. Used as a recommended external flood hazard source and JRC depth-damage source; verify current download portal.
