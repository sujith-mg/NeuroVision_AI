# Results and Discussion

Only verified results grounded in repository artifacts are reported. Missing evidence is explicitly labeled **Not available** or **Not evaluated**.

## 1. Verified Experimental Results

### A. U-Net 2D Segmentation (BRISC 2025 Test Split)
- **Source file:** `project_results/unet_test_metrics.csv` (`860` paired test rows)
- **Mean Dice Coefficient:** **`0.8306`** (`0.830649`)
- **Mean IoU (Jaccard Index):** **`0.7583`** (`0.758292`)
- **Visual artifact:** `project_results/unet_test_comparison.png`

### B. EfficientNet-B0 Classification (Recorded Aggregate Metrics)
- **Source:** Hardcoded aggregate record in `pages/2_📊_Model_Info.py` *(not re-run during V2 Phase 1–8; no per-sample CSV artifact stored)*
- **Overall Held-Out Accuracy:** **`96.31%`** (`1,541 / 1,600`)
- **Cross-Entropy Loss:** **`0.1777`**
- **Recorded Per-Class Accuracy:** Glioma `96.50%`, Meningioma `90.50%`, Pituitary Tumor `98.25%`, Healthy Brain `100.00%` (`400 / 400`)

## 2. Software Quality & Security Verification (Phase 7)

| Check | Result |
|-------|--------|
| Automated test suite (`pytest src/tests/`) | **`92 passed, 1 skipped`** in `10.81s` *(optional `reportlab` test skipped)* |
| Static security scan (`bandit -ll`) | **`0 Medium, 0 High`** (`5,684` lines scanned) |
| Dependency check (`pip check`) | **`No broken requirements found.`** |
| Dependency audit (`pip-audit`) | `filelock` fixed (`4.2.10 → 4.3.0`, 30 CVEs resolved); **1 unresolved CVE** in `pillow 13.0.0` (`CVE-2026-137940`) |
| Streamlit health check (`/_stcore/health`) | **`HTTP 200 ok`** (automated smoke test; manual browser click-through not performed) |
| Checkpoint SHA-256 verification | Both v1.0 `.pth` files **EXACT MATCH** |

## 3. Metrics Explicitly NOT Evaluated / Not Available

| Metric / Study | Status |
|----------------|--------|
| Per-sample classifier confusion matrix CSV | **Not available** |
| Classifier macro / per-class Precision, Recall, F1 | **Not available** |
| Validation-fitted temperature scaling (`T`) & ECE improvement | **Not evaluated** |
| Coverage vs. selective risk curve on held-out split | **Not evaluated** |
| Dataset-wide stress-test flip rate / robustness curve | **Not evaluated** |
| Dataset-wide Grad-CAM stability vs. perturbation severity | **Not evaluated** |
| OOD detection AUROC / FPR@95%TPR | **Not evaluated** (no independent OOD benchmark) |
| External multi-center clinical validation | **Not evaluated** |
| Physical tumor area/volume (`mm²` / `cm³`) | **Not available** (no DICOM/NIfTI spacing metadata) |

## 4. Discussion

The verified engineering outcome of NeuroVision AI 2.0 is a **tested, modular self-auditing infrastructure** wrapped non-invasively around verified v1.0 checkpoints. Quantitative claims regarding improved calibration, selective risk reduction, or OOD AUROC are intentionally withheld until dedicated held-out validation and external OOD benchmark evaluations are executed.
