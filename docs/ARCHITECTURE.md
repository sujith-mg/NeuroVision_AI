# NeuroVision AI 2.1 — Architecture

- **Frontend:** Multi-page Streamlit app (`app.py`, `pages/1..10`) styled via centralized light healthcare design tokens (`assets/styles.css`, `.streamlit/config.toml`).
- **Models (`src/models/`):**
  - `BrainTumorClassifier` — EfficientNet-B0 (`224×224` CLAHE-enhanced RGB, 4 classes: `Glioma`, `Meningioma`, `Pituitary Tumor`, `Healthy Brain`), SHA-256 verified checkpoint `models/classifier_efficientnet.pth`.
  - `BrainTumorSegmenter` — 2D U-Net (`256×256` raw grayscale, sigmoid mask), SHA-256 verified checkpoint `models/segmenter_unet_10epoch_best.pth`.
  - `GradCAMGenerator` — Targets `model.features[-1]`, exposes both RGB visualizations and continuous float CAM maps (`generate_with_raw()`).
- **Self-Audit Engine (`src/self_audit/`):**
  - `stress_simulator.py` — 8 deterministic, non-destructive perturbations (`gaussian_noise`, `gaussian_blur`, `motion_blur`, `brightness`, `contrast`, `rotation`, `jpeg_degradation`, `resolution_degradation`).
  - `consistency_engine.py` — Explicit heuristic cross-task checks (`is_heuristic=True`).
  - `explanation_tester.py` — Continuous CAM similarity (cosine, Pearson, Spearman, MAE), mask overlap (distinct from segmentation accuracy), occlusion sensitivity.
  - `ood_detector.py` — Experimental image-stats + optional feature-distance anomaly checks (`is_experimental=True`).
  - `abstention_engine.py` — 5-state selective decision fusion with optional validation-fitted temperature scaling.
  - `failure_analyzer.py` — Loads real CSV/JSON evaluation artifacts only.
- **Evaluation (`src/evaluation/`):** `classification_metrics.py` (CM, P/R/F1, sensitivity/specificity, ECE, Brier, selective risk-coverage), `calibration.py` (NLL, temperature scaling with `test`-split refusal guard), `segmentation_metrics.py`, `robustness_metrics.py`.
- **MLOps & Reporting (`src/mlops/`, `src/reporting/`):** SHA-256 model registry, append-only non-PII JSONL tracker, optional ReportLab PDF exporter.
- **CI (`.github/workflows/ci.yml`):** Automated imports, `pytest`, and `bandit` checks (no model retraining).
