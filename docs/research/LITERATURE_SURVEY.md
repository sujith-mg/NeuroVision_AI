# Literature Survey

All references listed below are genuine, established publications verified from official repositories (`arXiv`, `PMLR`, `NeurIPS`, `ICLR`, `MICCAI`, `ICML`, `ICCV`, `Figshare`).

## 1. Comparison Table

| Area | Publication | Venue & Year | Methodology | Contribution | Limitation Relevant to NeuroVision AI 2.0 |
|------|-------------|--------------|-------------|--------------|-------------------------------------------|
| Dataset | Cheng (2017) | Figshare, 2017 | Public 2D brain tumor MRI dataset | Standardized classification benchmark for glioma, meningioma, pituitary tumors | 2D slices only; lacks volumetric DICOM spacing and paired segmentation labels |
| Preprocessing | Zuiderveld (1994) | *Graphics Gems IV*, 1994 | CLAHE local histogram equalization | Enhances subtle contrast without severe noise amplification | Can amplify noise if clip limits are too high; must stay consistent between train/inference |
| Classification | Tan & Le (2019) | ICML 2019 (PMLR 97) | Compound scaling of depth/width/resolution (`EfficientNet`) | Strong accuracy-to-parameter efficiency via MBConv + SE blocks | Standard training yields uncalibrated softmax probabilities |
| Segmentation | Ronneberger et al. (2015) | MICCAI 2015 | Encoder-decoder CNN with skip connections (`U-Net`) | Precise biomedical 2D segmentation from limited annotated data | 2D slice model cannot capture 3D inter-slice context |
| Explainability | Selvaraju et al. (2017) | ICCV 2017 | Gradient-weighted Class Activation Mapping (`Grad-CAM`) | Class-discriminative localization using final conv gradients | Coarse spatial resolution; reflects gradient sensitivity, not clinical proof |
| XAI Sanity | Adebayo et al. (2018) | NeurIPS 2018 (`arXiv:1810.03292`) | Model parameter & data randomization tests | Showed visual appeal alone is invalid; Guided Backprop/Guided Grad-CAM can act like edge detectors | Motivates quantitative stability checks instead of subjective visual inspection |
| Calibration | Guo et al. (2017) | ICML 2017 (PMLR 70, `arXiv:1706.04599`) | ECE evaluation & post-hoc temperature scaling | Simple scalar temperature reduces modern CNN miscalibration on held-out validation logits | Requires a held-out validation split; never fit on test data |
| Selective Prediction | Geifman & El-Yaniv (2017) | NeurIPS 2017 (`arXiv:1705.08500`) | Reject option with risk-coverage guarantees | Formalizes trade-off between coverage and selective risk | Assumes in-distribution validation data for threshold guarantees |
| OOD Baseline | Hendrycks & Gimpel (2017) | ICLR 2017 (`arXiv:1610.02136`) | Maximum Softmax Probability (MSP) baseline | Shows misclassified & OOD samples often exhibit lower MSP | Raw MSP alone can remain overconfident on severe shifts; motivates multi-signal checks |
| Robustness | Hendrycks & Dietterich (2019) | ICLR 2019 (`arXiv:1903.12261`) | `ImageNet-C` & `ImageNet-P` corruption/perturbation suites | Benchmarks degradation under noise, blur, weather, digital corruptions & flip rate | Natural-image corruptions are proxies, not full MRI physics artifacts |

## 2. Identified Research Gap

Most student and open-source brain MRI applications combine a classification model (`EfficientNet`), a segmentation model (`U-Net`), and visual attribution (`Grad-CAM`) solely to display predictions. However, insights from Guo et al. (2017), Geifman & El-Yaniv (2017), Hendrycks & Gimpel (2017), Adebayo et al. (2018), and Hendrycks & Dietterich (2019) highlight that **accuracy alone is insufficient for trustworthy research deployment**.

NeuroVision AI 2.0 addresses this integration gap within a reproducible, CPU-friendly academic platform by uniting deterministic perturbation testing, heuristic cross-task checking, quantitative `Grad-CAM` stability measurement, explicit five-state abstention, and SHA-256 checkpoint governance—while transparently separating measured results from unvalidated experimental heuristics.
