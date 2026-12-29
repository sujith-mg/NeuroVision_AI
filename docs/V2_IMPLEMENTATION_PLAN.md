# NeuroVision AI 2.0 — Architecture & Implementation Plan

**Date:** 2026-12-29  
**Base Branch:** `main` (`0acb2d5`, containing verified `v1.0` release `02d9e31` + tag `v1.0`)  
**Development Branch:** `v2-dev`  
**Approved Configuration:**
- **PDF export:** `reportlab` as an **optional** dependency (graceful fallback if not installed).
- **MLOps tracking:** Lightweight local JSON/JSONL experiment tracker (no heavy MLflow server/DB).
- **Principle:** Additive, modular, backward-compatible upgrade. Do **not** modify model architectures, retrain models, overwrite checkpoints, or break v1.0 functionality/tests.

---

## 1. Proposed Architecture

```mermaid
flowchart TD
    UI["Streamlit UI (v1.0 pages 1-3 + V2 pages 4-9)"] --> Intake["Validated Upload Intake (10 MB, PIL format, 4096x4096)"]
    Intake --> Prep["v1.0 Preprocessing (src/preprocessing.py)"]
    Prep --> Clf["EfficientNet-B0 Classifier (+ predict_with_logits, extract_features)"]
    Prep --> Seg["U-Net 2D Segmenter (unchanged)"]
    Clf --> CAM["Grad-CAM (+ generate_with_raw)"]

    subgraph SelfAudit["src/self_audit/ (NEW)"]
        Stress["stress_simulator.py"]
        Consist["consistency_engine.py"]
        Expl["explanation_tester.py"]
        OOD["ood_detector.py (experimental)"]
        Abstain["abstention_engine.py"]
        Fail["failure_analyzer.py"]
    end

    Prep --> Stress
    Stress --> Clf
    Stress --> Seg
    Stress --> Expl

    Clf --> Consist
    Seg --> Consist
    CAM --> Expl
    Clf --> OOD
    Prep --> OOD

    Stress --> Abstain
    Consist --> Abstain
    Expl --> Abstain
    OOD --> Abstain
    Clf --> Abstain

    subgraph Eval["src/evaluation/ (NEW)"]
        CM["classification_metrics.py"]
        SM["segmentation_metrics.py"]
        RM["robustness_metrics.py"]
    end

    subgraph Ops["src/mlops/ & src/reporting/ (NEW)"]
        Reg["model_registry.py (SHA-256 verify)"]
        Track["experiment_tracker.py (JSON/JSONL)"]
        PDF["pdf_generator.py (optional reportlab)"]
    end

    SelfAudit --> Eval
    SelfAudit --> PDF
    Eval --> Fail
    Reg --> Clf
    Reg --> Seg
    Eval --> Track
    Abstain --> UI
    Fail --> UI
    PDF --> UI
```

---

## 2. Data Flow

```mermaid
sequenceDiagram
    participant U as User
    participant I as Upload Validator
    participant P as preprocess_mri()
    participant M as Classifier + U-Net + Grad-CAM
    participant A as Self-Audit Engine
    participant D as Abstention Engine
    participant R as Report / JSONL Log

    U->>I: Upload 2D MRI (PNG/JPEG/BMP)
    I->>P: Validated copy (original never mutated)
    P->>M: classifier_tensor (CLAHE 224x224) + segmenter_tensor (raw 256x256)
    M-->>A: logits, probs, mask, prob_map, raw_cam
    A->>A: Perturb copies (noise, blur, brightness, contrast, rotation, JPEG)
    A->>A: Cross-task heuristic consistency + CAM similarity
    A->>D: calibrated_conf, entropy, flip_rate, consistency_flags, ood_flag
    D-->>U: Decision state + clear reasons (never auto-"Healthy" on low conf)
    A->>R: Optional PDF export (no PII) + local JSONL run record
```

---

## 3. Module Responsibilities

| Package / Module | Responsibility | Key Inputs -> Outputs |
|------------------|----------------|-----------------------|
| `src/self_audit/stress_simulator.py` | Controlled non-destructive perturbations: Gaussian noise, Gaussian blur, brightness, contrast, mild rotation, JPEG degradation | `PIL.Image` / `np.ndarray`, preset -> list of perturbed images + stability deltas |
| `src/self_audit/consistency_engine.py` | Heuristic cross-task checks between classifier probabilities and U-Net mask area (flags empty masks on tumor predictions, unexpected masks on Healthy predictions, low-margin conflicts) | `clf_result`, `mask`, `prob_map` -> `ConsistencyReport` dataclass |
| `src/self_audit/explanation_tester.py` | Quantitative Grad-CAM stability under perturbations (cosine, Pearson, Spearman, Dice/IoU vs. GT mask when provided) + optional occlusion sensitivity comparison | `raw_cam_orig`, `raw_cam_pert`, optional `gt_mask` -> `ExplanationAudit` |
| `src/self_audit/ood_detector.py` | Experimental anomaly flagging using image intensity/aspect/histogram stats and optional EfficientNet embedding distance | image + features -> `OODReport` (`in_distribution` / `flagged` / `reason`) |
| `src/self_audit/abstention_engine.py` | Calibrated confidence (temperature scaling when fitted), entropy/margin, and rule fusion into 5 explicit states: `RESULT ACCEPTED FOR REVIEW`, `LOW CONFIDENCE`, `NEEDS EXPERT REVIEW`, `OUT-OF-DISTRIBUTION INPUT`, `MODEL CONSISTENCY WARNING` | audit signals + `configs/self_audit_defaults.json` -> `AbstentionDecision` |
| `src/self_audit/failure_analyzer.py` | Loads real evaluation artifacts (`project_results/*.csv`, test runs) and categorizes misclassification, low-confidence, low-Dice, and unstable cases | CSV/JSONL artifacts -> filtered DataFrames & summary counts |
| `src/evaluation/classification_metrics.py` | Confusion matrix, per-class precision/recall/F1, ECE, selective risk vs. coverage curves | `y_true`, `y_pred`, `probs` -> structured dict |
| `src/evaluation/segmentation_metrics.py` | Dice, IoU, pixel area, coverage %, connected-component count, contour extraction (physical area only if valid spacing metadata supplied) | `pred_mask`, optional `gt_mask`, optional `spacing_mm` -> metrics dict |
| `src/evaluation/robustness_metrics.py` | Prediction flip rate, mean confidence drop, Dice/IoU degradation across perturbation severity | baseline vs. perturbed outputs -> robustness summary |
| `src/reporting/pdf_generator.py` | Generates downloadable non-PII research PDF report via optional `reportlab`; raises clear install hint if absent | study + audit dicts -> PDF `bytes` |
| `src/mlops/model_registry.py` | Stores version metadata, expected paths, and verifies SHA-256 checkpoint integrity before loading | checkpoint path -> `ModelMetadata` + verification status |
| `src/mlops/experiment_tracker.py` | Appends reproducible evaluation runs (config, seed, timestamp, metrics, model SHA-256) to local JSONL file | run dict -> JSONL record |
| `configs/self_audit_defaults.json` | Single source of truth for configurable thresholds and perturbation presets | JSON config |

### Planned Minimal Changes to Existing v1.0 Files
| File | Additive Change | Impact on v1.0 |
|------|-----------------|----------------|
| `src/models/classifier.py` | Add `predict_with_logits()` and `extract_features()` | None (`predict()` unchanged) |
| `src/models/gradcam.py` | Add `generate_with_raw()` returning `(heatmap_rgb, overlay_rgb, raw_cam)` | None (`generate()` unchanged) |
| `src/ui_components.py` | Add sidebar navigation entries for V2 pages | Low |
| `app.py` | Add links/overview section for Self-Audit modules | Low |

**Unchanged v1.0 Files:** `src/preprocessing.py`, `src/models/segmenter.py`, `train_classifier.py`, `train_segmenter.py`, `models/*.pth`, `src/tests/test_models.py`, `src/tests/test_preprocessing.py`.

---

## 4. Planned Streamlit Pages (Additive)

| Page | Purpose |
|------|---------|
| `pages/1_🔬_Analysis.py` | Existing v1.0 workspace (kept intact) |
| `pages/2_📊_Model_Info.py` | Existing v1.0 specifications (kept intact) |
| `pages/3_ℹ️_About.py` | Existing v1.0 project info (kept intact) |
| `pages/4_Self_Audit_Center.py` | Unified self-audit run, reliability state, reasons & PDF export |
| `pages/5_Stress_Simulator.py` | Interactive perturbation controls & stability comparison charts |
| `pages/6_Consistency_Engine.py` | Classifier vs. U-Net consistency report & flags |
| `pages/7_Explanation_Reliability.py` | Original vs. perturbed Grad-CAM, optional occlusion & mask overlap |
| `pages/8_Failure_Analysis.py` | Real confusion matrix, per-class P/R/F1, Dice/IoU distributions & failure table |
| `pages/9_MRI_Comparison.py` | Side-by-side 2D MRI mask comparison with alignment caveat (no growth/shrinkage claims) |

---

## 5. Evaluation Metrics

- **Classification:** Accuracy, macro & per-class Precision/Recall/F1, Confusion Matrix, Cross-Entropy Loss, Expected Calibration Error (ECE), Brier Score.
- **Selective Prediction / Abstention:** Coverage (`accepted / total`), Selective Risk (`errors_among_accepted / accepted`), Risk-Coverage curve across thresholds.
- **Segmentation:** Dice $= \frac{2|P \cap G|}{|P| + |G|}$, IoU $= \frac{|P \cap G|}{|P \cup G|}$, predicted pixel area, slice coverage %.
- **Robustness:** Prediction Flip Rate (`changed / N`), mean confidence drop ($\Delta c = c_0 - c_p$), Dice/IoU drop under each perturbation intensity.
- **Explanation Reliability:** Pearson & Spearman rank correlation between raw CAM maps, cosine similarity, and top-k overlap / IoU with ground-truth tumor mask when available.
- **OOD (experimental):** AUROC / FPR@95%TPR evaluated only when an explicit OOD benchmark set is provided.

---

## 6. Testing Strategy

- **Preserve baseline:** All 35 existing tests in `src/tests/test_models.py` and `src/tests/test_preprocessing.py` must keep passing unmodified.
- **New unit tests (`src/tests/`):**
  - `test_stress_simulator.py`: verifies original array immutability, deterministic seeded outputs, shape/dtype bounds across all 6 transforms.
  - `test_consistency_engine.py`: tests all heuristic branches (empty mask + tumor class, large mask + Healthy, borderline confidence).
  - `test_explanation_tester.py`: verifies identical CAMs give correlation `1.0`, orthogonal/inverted CAMs behave properly, mask overlap handles empty masks safely.
  - `test_abstention_engine.py`: tests all 5 output states, configurable thresholds, and enforces the rule that low confidence/empty mask never auto-declares "Healthy".
  - `test_evaluation_metrics.py`: verifies Dice/IoU/ECE/selective risk formulas against known analytical cases.
  - `test_model_registry.py`: verifies SHA-256 pass/mismatch detection and missing-checkpoint handling.
  - `test_pdf_generator.py`: verifies PDF bytes header (`%PDF-`) when `reportlab` is installed and clean error message when unavailable.
- **Security & QA:** `bandit -r app.py src pages -f txt -ll`, `pip-audit`, and Streamlit startup health check.

---

## 7. Dependency Analysis

| Package | Role | Status |
|---------|------|--------|
| `torch`, `torchvision`, `numpy`, `scipy`, `opencv-python-headless`, `Pillow>=13.0.0`, `scikit-learn`, `pandas`, `plotly`, `matplotlib`, `streamlit`, `grad-cam`, `pytest` | Core stack | **Already installed** (no changes needed) |
| `reportlab` | Optional PDF report generation | **Optional** (`extras` / guarded `try: import reportlab`); run `pip-audit` before pinning |
| MLflow | Experiment tracking | **Not added** (approved: lightweight local JSON/JSONL tracker avoids heavy server/DB deps on Python 3.14) |

---

## 8. Risk & Limitation Analysis

| Risk / Limitation | Mitigation |
|-------------------|------------|
| Classifier & U-Net trained on different datasets | Label cross-task checks explicitly as **heuristic consistency signals**, never ground-truth contradictions. |
| Raw softmax is overconfident | Implement temperature scaling when validation logits are available; never claim calibration without a fitted validation split. |
| No physical voxel spacing in PNG/JPEG/BMP | Report pixel area and slice % only unless explicit `mm/px` metadata is supplied. |
| 2D slice comparison is not volumetric longitudinal tracking | Explicitly warn users on MRI Comparison page not to infer tumor growth/shrinkage from unrelated 2D images. |
| CPU latency during multi-level stress testing / occlusion | Use user-selectable presets, `st.session_state` caching, and progress feedback. |
| Experimental OOD detection false rejections | Clearly mark `ood_detector.py` as **experimental** and report actual test rates before claiming reliability. |
| `v1.0` regression risk | Develop exclusively on `v2-dev`; run full v1.0 + V2 pytest suite after every phase. |
| No clinical/regulatory compliance | Retain academic research disclaimer on every page and inside generated PDF reports. |

---

## 9. Phased Delivery Roadmap (Phase 3 Awaits Explicit Approval)

| Phase | Scope | Gate |
|-------|-------|------|
| **Phase 3** | Core Self-Audit Engine (`stress_simulator`, `consistency_engine`, `explanation_tester`) + additive helpers + unit tests | **Awaiting user approval** |
| **Phase 4** | Reliability Engine (`abstention_engine`, `ood_detector`, `evaluation/*`, `configs/self_audit_defaults.json`) + unit tests | After Phase 3 |
| **Phase 5** | New Streamlit pages (4–9) & sidebar integration | After Phase 4 |
| **Phase 6** | Optional `reportlab` PDF reporting + `model_registry` + JSON/JSONL `experiment_tracker` | After Phase 5 |
| **Phase 7** | Full pytest, Bandit, `pip-audit`, Streamlit smoke test | After Phase 6 |
| **Phase 8** | `docs/V2_RESEARCH_METHODOLOGY.md` & `README.md` update | After Phase 7 |
