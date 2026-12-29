# Introduction

## 1. Research Problem

Modern deep learning classifiers and segmentation networks achieve strong benchmark accuracy on brain MRI datasets. However, standard inference pipelines output a prediction unconditionally—even when images suffer noise, blur, brightness/contrast shifts, rotation, JPEG compression, or fall outside the training distribution. In medical imaging informatics, silent overconfident errors undermine research trust and make it difficult to identify cases requiring expert human review.

## 2. Motivation

NeuroVision AI v1.0 delivered an interactive Streamlit application combining three established components: `EfficientNet-B0` (4-class tumor classification), a 2D `U-Net` (tumor mask segmentation), and `Grad-CAM` (visual attribution). While functional, v1.0 exposed five concrete reliability gaps identified in `docs/V2_BASELINE_AUDIT.md`:

1. Raw softmax confidence is displayed directly with no calibration, entropy, margin, or abstention mechanism.
2. `Grad-CAM` discards continuous activation arrays, preventing quantitative stability evaluation.
3. Classification and segmentation run independently with no cross-task sanity checks.
4. No perturbation/stress testing measures prediction or mask stability.
5. No runtime checkpoint integrity verification, structured failure analysis, or local experiment tracking exists.

## 3. Aim and Objectives

**Aim:** Upgrade NeuroVision AI v1.0 into a self-auditing, reproducible research framework (`v2.0`) that evaluates the stability, consistency, and reliability of its own outputs without altering or retraining verified v1.0 model weights.

**Objectives:**
1. Implement deterministic, non-destructive MRI stress testing across six controlled transformations.
2. Build an explicitly heuristic cross-task consistency engine between `EfficientNet-B0` and `U-Net` outputs.
3. Expose continuous `Grad-CAM` maps and compute quantitative explanation stability metrics.
4. Design a five-state adaptive abstention engine supporting optional validation-fitted temperature scaling.
5. Provide an experimental input-anomaly (OOD) detector clearly labeled as unvalidated.
6. Integrate interactive Streamlit workspaces, real-artifact failure analysis, SHA-256 model integrity verification, local JSONL experiment tracking, and optional non-PII PDF reporting.

## 4. Research Questions

- **RQ1:** How can an existing dual-model (classification + segmentation) MRI pipeline be wrapped in a non-invasive self-audit layer without modifying base architectures or checkpoints?
- **RQ2:** Which quantitative signals (entropy, top-2 margin, perturbation flip rate, CAM correlation, heuristic cross-task flags, and input statistics) best distinguish reliable predictions from cases requiring expert review?
- **RQ3:** How can research software transparently separate *measured* evaluation metrics from *heuristic* checks and *unvalidated experimental* signals?

## 5. Novel Contributions vs. Established Techniques

- **Established techniques reused (NOT claimed as novel):** `EfficientNet-B0`, 2D `U-Net`, `Grad-CAM`, `CLAHE`, temperature scaling, ECE/Brier score, selective risk/coverage, and common image-corruption testing.
- **Framework-level contributions of NeuroVision AI 2.0:**
  1. Unified integration of perturbation stress testing, heuristic cross-task auditing, quantitative CAM stability, experimental anomaly checks, and five-state abstention into one modular Streamlit research platform.
  2. Strict architectural guardrails: empty masks never independently declare a Healthy Brain, low confidence triggers abstention rather than a default label, missing metrics are never fabricated, and checkpoints are SHA-256 verified before audit.
  3. Zero-PII local MLOps workflow (append-only JSONL tracker + optional ReportLab PDF summary) compatible with CPU-only Python environments.

## 6. Scope and Academic Disclaimer

This project evaluates 2D brain MRI slices strictly for academic research and educational methodology demonstration. **This project is an academic research prototype and is not intended to replace professional medical diagnosis or clinical decision-making.**
