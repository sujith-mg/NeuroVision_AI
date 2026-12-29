# NeuroVision AI 2.0 — Phase 1: Baseline Architecture Audit

**Date:** 2026-12-29  
**Baseline Release:** `v1.0` (`02d9e316ea785b284ae61331d16be8fb78d5d95d`)  
**Repository:** `https://github.com/sujith-mg/NeuroVision_AI`  
**Audit Scope:** Read-only code and artifact inspection of existing v1.0 architecture before V2 development.

---

## 1. Existing v1.0 Architecture Summary

| Component | File | Current Implementation | Verified Input / Output |
|-----------|------|------------------------|-------------------------|
| Preprocessing | `src/preprocessing.py` | CLAHE (LAB L-channel, clip=2.0, grid=8×8) + dual tensor builder | `classifier_tensor`: `[1,3,224,224]` ImageNet-norm **CLAHE**; `segmenter_tensor`: `[1,1,256,256]` `[0,1]` **non-CLAHE** grayscale |
| Classifier | `src/models/classifier.py` | EfficientNet-B0 (`Dropout(0.3) → Linear(1280,4)`), `weights_only=True` | Returns `{class, class_index, confidence, probabilities}` (raw softmax; logits discarded) |
| Segmenter | `src/models/segmenter.py` | 2D U-Net (`1→64→128→256→512→1024→…→1`, sigmoid), `weights_only=True` | Returns `binary_mask` (`uint8` `0/255`) and `prob_map` (`float32` `[0,1]`, `[256,256]`) |
| Explainability | `src/models/gradcam.py` | `pytorch-grad-cam` targeting `model.features[-1]` | Returns `(heatmap_rgb, overlay_rgb)` only (raw float CAM discarded) |
| UI & Security | `src/ui_components.py`, `app.py`, `pages/1..3` | 4-page Streamlit app; 10 MB / PIL format / 4096×4096 caps; `html.escape()`; MD5 `usedforsecurity=False` | Session state key `st.session_state["nv_study"]` |
| Tests | `src/tests/` | `test_models.py`, `test_preprocessing.py` | **35/35 passed** in 19.49s (`pytest 9.1.1`, `Python 3.14.4`) |
| Evaluation Artifacts | `project_results/` | `evaluate_segmenter.py`, `unet_test_metrics.csv`, `unet_test_comparison.png` | 860 BRISC 2025 pairs; mean Dice `0.8306`, mean IoU `0.7583` |

### Verified Model Checkpoints (Preserved, Excluded From Git)
- `models/classifier_efficientnet.pth` — `15.59 MB` — SHA-256 `c1f5425e8f9004d6cbd41531d941ab23d47ef3a9bb88bc2c40e9df573d1cfeed`
- `models/segmenter_unet_10epoch_best.pth` — `118.48 MB` — SHA-256 `96914acf0f9e19f4a5135fc6ae0f25ff2009b68f69adacf02da609274f893067`

---

## 2. Recorded Baseline Metrics vs. Reproducibility Gaps

| Task | Recorded Metric | Artifact Present in Repo? | Reproducibility Note |
|------|----------------|---------------------------|----------------------|
| Classification | 96.31% acc (1,541/1,600), loss 0.1777 | Hardcoded in `pages/2_📊_Model_Info.py` | **Gap:** No CSV/JSON confusion matrix or per-class P/R/F1 artifact stored in `project_results/` |
| Segmentation | Mean Dice `0.8306`, mean IoU `0.7583` (860 rows) | Yes (`project_results/unet_test_metrics.csv`) | Reproducible directly from CSV |
| Robustness / Stress | None | No | Not measured in v1.0 |
| Calibration / Abstention | None | No | Raw softmax only |
| OOD Detection | None | No | Not implemented in v1.0 |
| Explanation Reliability | None | No | Qualitative visual inspection only |

---

## 3. Identified Technical Limitations (Grounded in Code Inspection)

1. **Raw softmax confidence only (`src/models/classifier.py`):**
   - `predict()` drops raw logits and does not compute temperature-scaled confidence, predictive entropy, or top-1/top-2 margin.
   - No way to abstain on uncertain or out-of-distribution inputs.
2. **No raw Grad-CAM map returned (`src/models/gradcam.py`):**
   - `GradCAMGenerator.generate()` discards the continuous `[H, W]` float CAM after converting it to a jet RGB image, preventing quantitative stability metrics (Spearman/Pearson correlation, cosine similarity, mask overlap IoU).
   - `pages/1_🔬_Analysis.py` reloads `classifier_efficientnet.pth` from disk on every Grad-CAM button click instead of reusing a cached model instance.
3. **Subtle preprocessing-vs-display mismatch (`src/preprocessing.py` & `pages/1_🔬_Analysis.py`):**
   - `segmenter_tensor` is built from the **raw** (non-CLAHE) grayscale image, whereas the Segmentation tab overlays the mask onto `display_clahe` grayscale. Visually subtle, but should be documented clearly in V2.
4. **Independent models with zero cross-task auditing:**
   - EfficientNet-B0 (Brain Tumor MRI Dataset) and U-Net (BRISC 2025) never compare outputs. A "Healthy Brain" classification with a large predicted tumor mask (or a tumor classification with an empty mask) raises no warning.
5. **No stress testing or perturbation robustness evaluation:**
   - Sensitivity to Gaussian noise, blur, brightness/contrast shifts, mild rotation, and JPEG degradation is unknown.
6. **No failure analysis, OOD detection, or structured reporting:**
   - No automated error/low-confidence gallery, confusion matrix export, or downloadable PDF research report.
   - No model registry / SHA-256 checkpoint integrity verification at runtime.
7. **Deployment config warning (`.streamlit/config.toml`):**
   - `enableCORS = false` triggers a Streamlit security warning on startup; review during V2 hardening (`enableCORS = true` + `corsAllowedOrigins`).
8. **Missing physical spacing metadata:**
   - 2D PNG/JPEG/BMP uploads carry no voxel/pixel spacing (mm/px), so physical tumor area/volume **cannot** be computed accurately without DICOM/NIfTI metadata. V2 must report pixel area & slice percentage only unless valid spacing is supplied.

---

## 4. Research Opportunities (Version 2.0)

1. **Self-Auditing Pipeline:** Wrap existing EfficientNet-B0 + U-Net + Grad-CAM inference in a unified, non-invasive audit engine that evaluates prediction stability, cross-task consistency, explanation reliability, and abstention decisions without retraining or modifying v1.0 weights.
2. **Calibrated Selective Prediction:** Fit post-hoc temperature scaling on a held-out validation split and evaluate **coverage vs. selective risk** curves rather than relying on uncalibrated softmax thresholds.
3. **Quantitative Explanation Reliability:** Expose continuous Grad-CAM maps, compare under controlled perturbations, compare against occlusion sensitivity, and measure overlap with BRISC ground-truth masks (noting Grad-CAM does not prove clinical correctness).
4. **Real Failure Analysis:** Generate actual confusion matrices, per-class P/R/F1, and Dice/IoU histograms directly from stored test evaluations and CSV artifacts.

---

## 5. Readiness Verdict for V2

- v1.0 is cleanly released and tagged on GitHub (`v1.0` -> `02d9e31`), with both model assets published and SHA-256 verified.
- V2 can be added **incrementally and backward-compatibly** as new packages (`src/self_audit/`, `src/evaluation/`, `src/reporting/`, `src/mlops/`) while preserving all existing v1.0 models, weights, preprocessing, and tests.
