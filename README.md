# NeuroVision AI 2.0 — Self-Auditing Brain MRI Intelligence Framework

> **Academic Research Prototype** — Velalar College of Engineering and Technology (Autonomous), Erode  
> **NOT for medical diagnosis, treatment planning, or clinical decision-making.**

---

## 1. Project Overview

**NeuroVision AI 2.0** upgrades the stable `v1.0` brain MRI application into a **self-auditing, robustness-aware, and explainable research platform**. Instead of outputting a single unverified label, it wraps existing `EfficientNet-B0`, `2D U-Net`, and `Grad-CAM` models inside a non-invasive reliability layer that tests prediction stability, flags heuristic cross-task mismatches, quantifies explanation drift, and tracks reproducible evaluations.

**Tagline:** *Intelligent Brain Imaging. Explainable AI. Better Insights.*

---

## 2. V1 vs. V2 Comparison

| Capability | v1.0 (`main` / tag `v1.0`) | v2.0 (`v2-dev`) |
|------------|----------------------------|-----------------|
| 4-Class Classification (`EfficientNet-B0`) | Yes | Preserved + `predict_with_logits()` & `extract_features()` |
| 2D Tumor Segmentation (`U-Net`) | Yes | Preserved (`256×256` raw grayscale) |
| Explainability (`Grad-CAM`) | Visual heatmap only | Preserved + continuous raw CAM stability metrics |
| Stress & Robustness Testing | None | 6 deterministic perturbations + multi-level presets |
| Cross-Task Consistency | None | Heuristic classifier vs. U-Net checks |
| Adaptive Abstention | None | 5 explicit states + entropy + top-2 margin + optional temperature scaling |
| Input Anomaly / OOD Check | None | Experimental image-stats + optional feature-distance detector |
| Failure Analysis | Static aggregate text | Real confusion matrix, P/R/F1, ECE, Brier, risk-coverage, U-Net CSV |
| Reporting & MLOps | JSON/PNG export | Optional ReportLab PDF, SHA-256 registry, local JSONL tracker |
| Automated Tests | 35 passed | **92 passed, 1 skipped** |

---

## 3. System Architecture

```mermaid
flowchart TD
    IN["MRI Upload (PNG/JPEG/BMP)"] --> VAL["Security Validation (10 MB, PIL Format, 4096x4096)"]
    VAL --> PREP["Dual Preprocessing (src/preprocessing.py)"]
    PREP --> CLF["EfficientNet-B0 (224x224 CLAHE RGB)"]
    PREP --> SEG["U-Net 2D (256x256 Raw Grayscale)"]
    CLF --> CAM["Grad-CAM (features[-1] raw map)"]

    PREP --> STRESS["Stress Simulator (6 deterministic transforms)"]
    STRESS --> CLF
    STRESS --> SEG
    STRESS --> XAI["Explanation Reliability Tester"]
    CAM --> XAI

    CLF --> CON["Heuristic Consistency Engine"]
    SEG --> CON
    PREP --> OOD["Experimental OOD Detector"]
    CLF --> OOD

    CLF --> ABS["5-State Adaptive Abstention Engine"]
    STRESS --> ABS
    CON --> ABS
    XAI --> ABS
    OOD --> ABS

    REG["SHA-256 Model Registry"] --> CLF
    REG --> SEG
    ABS --> UI["Streamlit App (11 Pages, Light Healthcare UI)"]
    ABS --> PDF["Optional ReportLab PDF (non-PII)"]
    ABS --> LOG["Local JSONL Experiment Tracker"]
```

---

## 4. Verified Model Performance (Reproduced From Repository Artifacts)

### EfficientNet-B0 Classification (`project_results/classifier_eval_summary.json`)
Reproduced directly on **1,600 held-out test images** (`dataset/Testing/`, 400/class) via `evaluate_classifier.py`:

| Metric | Value |
|--------|-------|
| Overall Accuracy | **96.31%** (`1,541 / 1,600`) |
| Macro Precision / Recall / F1 | **`0.9642` / `0.9631` / `0.9629`** |
| ECE (10 bins, raw uncalibrated) | **`0.0871`** |
| Multi-Class Brier Score | **`0.0668`** |

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| Glioma | 0.9438 | 0.9650 | 0.9543 | 400 |
| Meningioma | 0.9945 | 0.9050 | 0.9476 | 400 |
| Pituitary Tumor | 0.9728 | 0.9825 | 0.9776 | 400 |
| Healthy Brain | 0.9456 | 1.0000 | 0.9721 | 400 |

**Selective Risk vs. Coverage (Raw Uncalibrated Softmax):**

| Threshold | Coverage | Accepted | Errors in Accepted | Selective Risk | Selective Accuracy |
|-----------|----------|----------|--------------------|----------------|--------------------|
| 0.50 | 97.56% | 1,561 | 43 | 2.75% | 97.25% |
| 0.70 | 91.50% | 1,464 | 17 | 1.16% | 98.84% |
| 0.80 | 85.00% | 1,360 | 8 | 0.59% | 99.41% |
| 0.90 | 63.50% | 1,016 | 3 | 0.30% | 99.70% |

> **Safety observation:** Even at 96.31% overall accuracy, the confusion matrix shows **23 false-negative tumor cases** predicted as `Healthy Brain` (12 Glioma, 9 Meningioma, 2 Pituitary) — reinforcing why human review and reliability checks are mandatory.

### U-Net 2D Segmentation (`project_results/unet_test_metrics.csv`)
Evaluated on **860 BRISC 2025 test pairs**:

| Metric | Mean Score |
|--------|------------|
| Dice Coefficient | **`0.8306`** |
| IoU (Jaccard Index) | **`0.7583`** |

---

## 5. Model Checkpoints (GitHub Release Assets)

Checkpoints are excluded from Git tracking and published on **`v1.0` GitHub Releases**:

| Filename | Size | Target Path | SHA-256 |
|----------|------|-------------|---------|
| `classifier_efficientnet.pth` | 15.59 MB | `models/classifier_efficientnet.pth` | `c1f5425e8f9004d6cbd41531d941ab23d47ef3a9bb88bc2c40e9df573d1cfeed` |
| `segmenter_unet_10epoch_best.pth` | 118.48 MB | `models/segmenter_unet_10epoch_best.pth` | `96914acf0f9e19f4a5135fc6ae0f25ff2009b68f69adacf02da609274f893067` |

---

## 6. Installation & Execution

```powershell
git clone https://github.com/sujith-mg/NeuroVision_AI.git
cd NeuroVision_AI
git checkout v2-dev

py -3 -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
# Optional PDF export:
# pip install reportlab
```

Download both `.pth` files into `models/`, then run:

```powershell
# Launch Streamlit app
.venv\Scripts\streamlit.exe run app.py --server.port 8502

# Reproduce held-out classifier evaluation
.venv\Scripts\python.exe evaluate_classifier.py

# Run test suite
.venv\Scripts\python.exe -m pytest src/tests/ -v
```

---

## 7. Project Directory Structure

```text
NeuroVision_AI/
├── app.py                              # Overview / Home
├── evaluate_classifier.py              # Reproducible held-out classifier eval
├── evaluate_segmenter.py               # U-Net BRISC 2025 eval
├── configs/self_audit_defaults.json    # Configurable reliability thresholds
├── assets/styles.css                   # Centralized light healthcare design system
├── pages/
│   ├── 1_🔬_Analysis.py                # v1.0 multi-tab MRI analysis
│   ├── 2_📊_Model_Info.py              # Architecture & model specs
│   ├── 3_ℹ️_About.py                   # Team & academic info
│   ├── 4_Self_Audit_Center.py          # Unified audit, PDF export & JSONL log
│   ├── 5_Stress_Simulator.py           # Single + preset stress suites
│   ├── 6_Consistency_Engine.py         # Heuristic cross-task checks
│   ├── 7_Explanation_Reliability.py    # Grad-CAM stability metrics
│   ├── 8_Failure_Analysis.py           # Real confusion matrix & Dice/IoU lab
│   ├── 9_MRI_Comparison.py             # Side-by-side 2D comparison
│   └── 10_Full_Analysis.py             # Single-screen interactive cockpit
├── src/
│   ├── models/                         # EfficientNet-B0, U-Net, Grad-CAM
│   ├── self_audit/                     # Stress, consistency, XAI, abstention, OOD, failure
│   ├── evaluation/                     # Classification, segmentation, robustness metrics
│   ├── reporting/                      # Optional ReportLab PDF generator
│   ├── mlops/                          # SHA-256 registry & JSONL tracker
│   ├── dashboard.py                    # Full Analysis cockpit renderer
│   ├── ui_components.py                # Shared sidebar, headers, upload validation
│   └── tests/                          # Unit & syntax tests
├── project_results/                    # Verified CSV & JSON evaluation artifacts
└── docs/                               # Audit reports & research methodology docs
```

---

## 8. Limitations & Known Risks

- **2D slices only:** No DICOM/NIfTI voxel spacing metadata; cannot measure physical volume or longitudinal tumor growth.
- **Separate datasets:** Classifier and segmenter were trained on separate benchmarks; cross-task consistency is heuristic only.
- **Raw uncalibrated confidence by default:** Temperature scaling (`apply_temperature_scaling`) is implemented, but no validation-fitted `T` is currently stored (never fit on test data).
- **Experimental OOD detector:** Not yet benchmarked on an independent OOD dataset.
- **Upstream dependency watch:** `pillow 13.0.0` has 1 unresolved CVE (`CVE-2026-137940`, no PyPI fix yet); `filelock` was upgraded to `4.3.0` resolving 30 CVEs.

---

## 9. Team & Disclaimer

**Team:** Santhosh S · Sujith M · Thilak VR · Meiyarasan S  
**Institution:** Velalar College of Engineering and Technology (Autonomous), Erode — B.E. CSE (2024–25)

> **Medical Disclaimer:** NeuroVision AI 2.0 is strictly an academic research prototype and has not received regulatory clearance (CDSCO, FDA, or CE). It must not be used for medical diagnosis, treatment planning, or clinical decision-making.
