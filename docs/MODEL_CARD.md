# Model Card — NeuroVision AI (v1.0 Checkpoints Audited in v2.1)

> **Research Prototype Only:** Not cleared by CDSCO, FDA, or CE. Not intended for clinical diagnosis, treatment planning, or patient triage.

## EfficientNet-B0 Classifier
- **File:** `models/classifier_efficientnet.pth` (`16,350,159` bytes)
- **SHA-256:** `c1f5425e8f9004d6cbd41531d941ab23d47ef3a9bb88bc2c40e9df573d1cfeed`
- **Input:** `224×224×3` RGB (CLAHE enhanced, ImageNet normalized)
- **Classes:** `Glioma`, `Meningioma`, `Pituitary Tumor`, `Healthy Brain`
- **Dataset:** Brain Tumor MRI Dataset (`dataset/Training`, `dataset/Testing`)
- **Verified Held-Out Test Performance (1,600 scans, 400/class):**
  - Accuracy: **`96.31%`** (`1,541 / 1,600`)
  - Macro Precision / Recall / F1: **`0.9642` / `0.9631` / `0.9629`**
  - ECE (10 bins, raw uncalibrated): **`0.0871`** | Brier Score: **`0.0668`**
  - Tumor → Healthy Brain false negatives: **`23`** (`12` Glioma, `9` Meningioma, `2` Pituitary Tumor)

## U-Net 2D Segmenter
- **File:** `models/segmenter_unet_10epoch_best.pth` (`124,234,871` bytes)
- **SHA-256:** `96914acf0f9e19f4a5135fc6ae0f25ff2009b68f69adacf02da609274f893067`
- **Input:** `256×256×1` raw (non-CLAHE) grayscale, `[0, 1]`
- **Dataset:** BRISC 2025 (`segmentation_dataset/`)
- **Verified Test Performance (860 pairs, `project_results/unet_test_metrics.csv`):**
  - Mean Dice: **`0.8306`** | Mean IoU: **`0.7583`**
  - Missed empty predictions (`actual > 0, pred = 0`): **`35`**

## Known Limitations
- 2D slice-only models without DICOM/NIfTI physical spacing metadata.
- Trained on separate benchmarks; cross-task consistency is heuristic only.
- Uncalibrated raw softmax by default; temperature scaling must be fitted on a dedicated validation split.
- Patient-level split de-duplication has not been independently audited.
