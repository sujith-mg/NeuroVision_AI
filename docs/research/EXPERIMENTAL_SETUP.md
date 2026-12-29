# Experimental Setup

Only verified configuration values present in the repository are reported here. Unrecorded details are explicitly marked **Not documented**.

## 1. Datasets

| Task | Dataset | Structure & Recorded Split | Missing / Unverified Details |
|------|---------|----------------------------|------------------------------|
| 4-Class Classification | Brain Tumor MRI Dataset (`dataset/`) | `Training/` and `Testing/` folders (`glioma`, `meningioma`, `pituitary`, `notumor`); `pages/2_📊_Model_Info.py` records 1,600 held-out test scans (400/class) | Patient-level de-duplication across `Training/` vs `Testing/` **not verified** |
| 2D Tumor Segmentation | BRISC 2025 (`segmentation_dataset/`) | Filename prefix split (`_train_` / `_test_`); `project_results/unet_test_metrics.csv` contains **860** test pairs | Exact scanner/field-strength metadata & physical pixel spacing (mm/px) **not available** |

## 2. Model Configurations (From Repository Source Code)

### EfficientNet-B0 Classifier (`train_classifier.py`, `src/models/classifier.py`)
- **Architecture:** `torchvision.models.efficientnet_b0`, head replaced with `Dropout(p=0.3) -> Linear(1280, 4)`
- **Input:** `224×224×3` RGB, **CLAHE-enhanced** (`clip_limit=2.0`, `tile_grid=(8, 8)`), ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`
- **Default script hyperparameters:** `epochs=30`, `batch_size=32`, `lr=1e-4`, `weight_decay=1e-5`
- **Train augmentations:** `Resize(256,256)`, `RandomCrop(224,224)`, `RandomHorizontalFlip`, `RandomVerticalFlip`, `RandomRotation(15)`, `ColorJitter(brightness=0.2, contrast=0.2)`
- **Exact run-time CLI args used to produce `classifier_efficientnet.pth`:** **Not documented** in a saved config log
- **Checkpoint SHA-256:** `c1f5425e8f9004d6cbd41531d941ab23d47ef3a9bb88bc2c40e9df573d1cfeed` (`16,350,159` bytes)

### U-Net 2D Segmenter (`train_segmenter.py`, `src/models/segmenter.py`)
- **Architecture:** 4-stage encoder (`1→64→128→256→512`), bottleneck (`512→1024`), 4-stage transposed-conv decoder, `Conv1×1 → Sigmoid`
- **Input:** `256×256×1` **raw (non-CLAHE)** grayscale normalized to `[0, 1]`
- **Default script hyperparameters:** `epochs=50`, `batch_size=8`, `lr=1e-4`, `VAL_SPLIT=0.2`
- **Inference checkpoint:** `models/segmenter_unet_10epoch_best.pth` (`124,234,871` bytes, SHA-256 `96914acf0f9e19f4a5135fc6ae0f25ff2009b68f69adacf02da609274f893067`)
- **Exact training seed / early-stopping log:** **Not documented**

## 3. Software Environment

- **OS / Hardware:** Windows, CPU (`torch 2.14.0+cpu`, `torchvision 0.29.0+cpu`)
- **Python:** `3.14.4`
- **Key libraries:** `Pillow 13.0.0`, `filelock 4.3.0` (upgraded in Phase 7), `streamlit>=1.61.0`, `opencv-python-headless>=5.0.0`, `grad-cam>=1.5.7`, `pytest 9.1.1`
- **Optional:** `reportlab` (not installed in current `.venv`)

## 4. Self-Audit Configuration (`configs/self_audit_defaults.json`)

- Abstention defaults: `min_confidence=0.70`, `review_confidence=0.85`, `max_entropy_normalized=0.65`, `min_margin=0.15`, `max_flip_rate=0.20`, `min_cam_correlation=0.50`
- Consistency defaults: `min_tumor_area_pct=0.25`, `unexpected_mask_area_pct=0.50`, `high_conf_threshold=0.70`, `low_conf_threshold=0.55`
- Evaluation defaults: `ece_num_bins=10`, `selective_thresholds=[0.50, 0.60, 0.70, 0.80, 0.90, 0.95]`
