# Evaluation Summary — NeuroVision AI 2.1

All figures below are reproduced directly from repository artifacts. Missing studies are explicitly marked **Not evaluated**.

## 1. Classification (`project_results/classifier_eval_summary.json`)
- **Command:** `.venv\Scripts\python.exe evaluate_classifier.py`
- **Test set:** `dataset/Testing` (`1,600` images, `400` per class; raw uncalibrated softmax)
- **Confusion Matrix (`rows=true, cols=pred`, order: Glioma, Meningioma, Pituitary Tumor, Healthy Brain):**
  - Glioma: `[386, 2, 0, 12]`
  - Meningioma: `[18, 362, 11, 9]`
  - Pituitary Tumor: `[5, 0, 393, 2]`
  - Healthy Brain: `[0, 0, 0, 400]`
- **Accuracy:** `96.3125%` | **Macro F1:** `0.9629` | **ECE (10 bins):** `0.0871` | **Brier:** `0.0668`
- **Selective Risk (threshold `0.70`):** Coverage `91.50%` (`1,464 / 1,600`), selective risk `1.16%` (`17` errors)

## 2. Segmentation (`project_results/unet_test_metrics.csv`)
- **Test set:** `860` BRISC 2025 pairs
- **Mean Dice:** `0.8306` | **Mean IoU:** `0.7583` | **Missed empty pred:** `35`

## 3. Not Yet Evaluated
- Validation-fitted temperature scaling (`T` must never be fitted on `dataset/Testing`).
- Independent OOD benchmark (`AUROC`, `AUPR`, `FPR@95%TPR`).
- Multi-architecture benchmark (`ResNet50`, `DenseNet121`, `MobileNetV3`).
- External multi-center clinical validation.
