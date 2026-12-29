# NeuroVision AI — Brain Tumor Detection, Segmentation & Classification (v1.0)

> **Academic Research Prototype** — Velalar College of Engineering and Technology (Autonomous), Erode  
> ⚠️ **NOT for medical diagnosis, treatment planning, or clinical use.**

---

## Overview

NeuroVision AI is an end-to-end deep learning research application for brain MRI analysis, combining:

- **EfficientNet-B0** (transfer learning) for 4-class brain MRI classification
- **U-Net** (2D encoder-decoder with skip connections) for pixel-level tumor segmentation
- **Grad-CAM** for visual explainability of classification predictions
- **Streamlit** interactive multi-page web interface with security-hardened image upload validation

### Supported Classes

| Class | Description |
|-------|-------------|
| Glioma | Malignant brain tumor arising from glial cells |
| Meningioma | Tumor arising from the meninges |
| Pituitary Tumor | Tumor of the pituitary gland |
| Healthy Brain | No tumor present |

---

## Screenshots

<!-- Replace placeholders below with actual screenshots after release -->
- *Dashboard (`app.py`):* `[Placeholder: docs/screenshots/dashboard.png]`
- *MRI Analysis — Classification:* `[Placeholder: docs/screenshots/classification.png]`
- *MRI Analysis — U-Net Segmentation:* `[Placeholder: docs/screenshots/segmentation.png]`
- *MRI Analysis — Grad-CAM Explainability:* `[Placeholder: docs/screenshots/gradcam.png]`

---

## Model Weights (GitHub Release Assets)

Trained `.pth` checkpoints are **excluded from regular Git history** because `segmenter_unet_10epoch_best.pth` (`118.48 MB`) exceeds GitHub's 100 MB file limit. Download them from the **`v1.0` GitHub Release** and place them in `models/`:

| Filename | Size | Expected Path | SHA-256 |
|----------|------|---------------|---------|
| `classifier_efficientnet.pth` | 15.59 MB | `models/classifier_efficientnet.pth` | `C1F5425E8F9004D6CBD41531D941AB23D47EF3A9BB88BC2C40E9DF573D1CFEED` |
| `segmenter_unet_10epoch_best.pth` | 118.48 MB | `models/segmenter_unet_10epoch_best.pth` | `96914ACF0F9E19F4A5135FC6AE0F25FF2009B68F69ADACF02DA609274F893067` |

Verify checksums on Windows (PowerShell):

```powershell
Get-FileHash models\classifier_efficientnet.pth -Algorithm SHA256
Get-FileHash models\segmenter_unet_10epoch_best.pth -Algorithm SHA256
```

---

## Installation & Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/sujith-mg/NeuroVision_AI.git
cd NeuroVision_AI
```

### 2. Create a Virtual Environment & Install Dependencies

Verified on Python `3.14.4` (Windows CPU):

```powershell
py -3 -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

For CUDA GPUs, install the matching PyTorch wheel from [pytorch.org](https://pytorch.org/get-started/locally/).

### 3. Add Model Checkpoints

Download both `.pth` files from the `v1.0` GitHub Release into `models/` (see table above), or train them from scratch using the commands below.

### 4. Run the Application

```powershell
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## Recorded Evaluation Metrics

> The figures below reflect previously recorded evaluation outputs stored in this repository (`pages/2_📊_Model_Info.py` and `project_results/unet_test_metrics.csv`). They were not re-trained during the v1.0 release preparation.

### EfficientNet-B0 Classification (1,600 Held-Out Test Images — 400 per Class)

| Metric | Recorded Value |
|--------|----------------|
| Overall Test Accuracy | **96.31%** (1,541 / 1,600) |
| Cross-Entropy Loss | **0.1777** |
| Glioma Accuracy | 96.50% |
| Meningioma Accuracy | 90.50% |
| Pituitary Tumor Accuracy | 98.25% |
| Healthy Brain Accuracy | 100.00% (400 / 400) |

### U-Net 2D Segmentation (860 BRISC 2025 Test Pairs)

Mean per-image scores computed directly from `project_results/unet_test_metrics.csv`:

| Metric | Recorded Mean (860 Test Images) |
|--------|--------------------------------|
| Dice Coefficient | **0.8306** |
| IoU (Jaccard Index) | **0.7583** |

Visual comparison chart: `project_results/unet_test_comparison.png`.

---

## Training & Evaluation Commands

### Classifier (EfficientNet-B0)

Expected dataset structure:

```text
dataset/
├── Training/{glioma, meningioma, pituitary, notumor}/
└── Testing/{glioma, meningioma, pituitary, notumor}/
```

```powershell
py -3 train_classifier.py --epochs 30 --batch-size 32 --lr 0.0001
py -3 train_classifier.py --evaluate
```

Weights saved to: `models/classifier_efficientnet.pth`

### Segmenter (U-Net 2D)

Expected dataset structure:

```text
segmentation_dataset/
├── images/
└── masks/
```

```powershell
py -3 train_segmenter.py --epochs 50 --batch-size 8 --lr 0.0001
py -3 evaluate_segmenter.py
```

Default inference checkpoint path: `models/segmenter_unet_10epoch_best.pth`

---

## Project Architecture

```text
NeuroVision_AI/
├── app.py                              # Main dashboard (Streamlit entry point)
├── requirements.txt                    # Python dependencies (Pillow>=13.0.0)
├── .streamlit/config.toml              # Server & security configuration
├── .env.example                        # Safe environment variable template
├── train_classifier.py                 # EfficientNet-B0 training script
├── train_segmenter.py                  # U-Net training script
├── evaluate_segmenter.py               # U-Net official test evaluation
├── verify_browser.py                   # Browser verification utility
├── pages/
│   ├── 1_🔬_Analysis.py                # Classification, Segmentation, Grad-CAM & Export
│   ├── 2_📊_Model_Info.py              # Architecture & recorded metrics
│   └── 3_ℹ️_About.py                   # Team, academic affiliation & disclaimer
├── src/
│   ├── preprocessing.py                # CLAHE + tensor preprocessing pipeline
│   ├── ui_components.py                # Shared sidebar, UI & upload validation
│   ├── utils.py                        # Path helpers, CSS loader, model status
│   ├── visualization.py                # Plotly charts & segmentation overlays
│   ├── models/
│   │   ├── classifier.py               # BrainTumorClassifier (EfficientNet-B0)
│   │   ├── segmenter.py                # BrainTumorSegmenter (U-Net)
│   │   └── gradcam.py                  # GradCAMGenerator
│   └── tests/
│       ├── test_models.py              # Model architecture & inference tests
│       └── test_preprocessing.py       # CLAHE & preprocessing tests
├── assets/
│   ├── styles.css                      # Application theme stylesheet
│   └── sample_mri/                     # Built-in sample MRI asset
├── project_results/                    # Official U-Net test metrics CSV & chart
└── models/                             # Place downloaded .pth weights here
    └── .gitkeep
```

---

## Testing

```powershell
.venv\Scripts\python.exe -m pytest src/tests/ -v
```

Baseline v1.0 verification: **35 passed** (`pytest 9.1.1`, `Python 3.14.4`).

---

## Security Controls (v1.0)

- Upload size capped at **10 MB**, format verified via Pillow (`PNG`, `JPEG`, `BMP` only), dimensions capped at **`4096×4096`**.
- `html.escape()` applied to interpolated strings inside `unsafe_allow_html` blocks.
- `hashlib.md5(..., usedforsecurity=False)` used strictly for cache deduplication.
- `torch.load(..., weights_only=True)` used when loading checkpoints.
- `Pillow>=13.0.0` pinned; Streamlit telemetry disabled and XSRF protection enabled in `.streamlit/config.toml`.

---

## Technology Stack

| Component | Technology |
|-----------|-----------|
| Deep Learning | PyTorch 2.14, torchvision 0.29 |
| Classification | EfficientNet-B0 |
| Segmentation | 2D U-Net (encoder-decoder) |
| Explainability | Grad-CAM (`grad-cam`) |
| Image Processing | OpenCV, Pillow, CLAHE |
| Web Interface | Streamlit |
| Visualization | Plotly, Matplotlib |
| Testing | pytest |
| Language | Python 3.14 |

---

## Limitations

- Operates on **2D slices only**, not volumetric 3D DICOM/NIfTI scans.
- Does not calibrate model confidence or automatically abstain on uncertain or out-of-distribution inputs (planned for v2.0).
- Classification and segmentation models are trained on separate datasets (Brain Tumor MRI Dataset vs. BRISC 2025) and run independently.
- Grad-CAM heatmaps reflect convolutional gradient response only and do not constitute clinical proof of pathology.
- Trained `.pth` checkpoints must be downloaded separately from GitHub Releases due to file size.

---

## Team

| Name | Role |
|------|------|
| Santhosh S | Lead Architect & Model Integration |
| Sujith M | Deep Learning & Model Training |
| Thilak VR | Data Engineering & Preprocessing |
| Meiyarasan S | Frontend UX & Validation Engineering |

**Institution:** Velalar College of Engineering and Technology (Autonomous), Erode, Tamil Nadu  
**Programme:** B.E. Computer Science & Engineering · Academic Year 2024–25

---

## Medical Disclaimer

> **This system is an academic research prototype and is NOT intended for medical diagnosis, treatment planning, or clinical decision-making.** It has not received regulatory clearance (CDSCO, FDA, or CE). Always consult licensed medical professionals and certified radiologists for any health concerns.

---

## References

1. Cheng, J. (2017). *Brain tumor dataset*. Figshare. doi:10.6084/m9.figshare.1512427
2. Tan, M., & Le, Q. V. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML 2019.
3. Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI 2015.
4. Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*. ICCV 2017.
5. Zuiderveld, K. (1994). *Contrast Limited Adaptive Histogram Equalization*. Graphics Gems IV.
