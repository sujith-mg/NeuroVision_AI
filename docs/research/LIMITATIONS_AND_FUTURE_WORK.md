# Limitations, Ethical Considerations & Future Work

## 1. Key Limitations

1. **Dataset representativeness & separate training domains:** `EfficientNet-B0` and 2D `U-Net` were trained on separate datasets (Brain Tumor MRI Dataset vs. BRISC 2025). Cross-task consistency checks are therefore strictly **heuristic**.
2. **Unverified patient-level leakage:** While folder-level (`Training/` vs. `Testing/`) and filename-prefix (`_train_` vs. `_test_`) splits are used, patient-level de-duplication across splits has not been independently audited.
3. **2D slice-only modeling & missing voxel spacing:** Uploaded PNG/JPEG/BMP images lack physical spacing metadata (`mm/px`), preventing clinical area or 3D volumetric measurements and longitudinal tumor growth claims.
4. **Experimental OOD detection:** `src/self_audit/ood_detector.py` relies on basic image statistics and optional feature distance. Without an independent OOD benchmark, false-rejection and detection rates remain unknown.
5. **Grad-CAM interpretation limits:** As shown by Adebayo et al. (2018), saliency maps reflect model sensitivity only and can mislead if judged visually. High overlap or stability does not prove medical correctness.
6. **Uncalibrated default confidence:** Temperature scaling (`apply_temperature_scaling`) is implemented, but no validation-fitted temperature `T` is currently stored.
7. **Software & QA notes:**
   - One unresolved upstream vulnerability exists in `pillow 13.0.0` (`CVE-2026-137940`, no PyPI fix available yet).
   - `torch 2.14.0+cpu` and `torchvision 0.29.0+cpu` are skipped by PyPI-based `pip-audit`.
   - Phase 7 performed automated `pytest`, `bandit`, `ast.parse()`, and HTTP health checks; **live browser click-through QA across all 10 pages was not performed**.
   - Optional `reportlab` is not installed in the current `.venv`.

## 2. Ethical & Privacy Considerations

- **Academic disclaimer:** *This project is an academic research prototype and is not intended to replace professional medical diagnosis or clinical decision-making.*
- **No PII persistence:** Experiment logs (`logs/experiments.jsonl`) explicitly reject keys such as `patient_name`, `mrn`, `dob`, `email`, `phone`, `image_bytes`, and `raw_image`. PDF exports strip absolute local filesystem paths.
- **No automatic "Healthy" assumption:** Low confidence or empty segmentation masks never independently declare a scan as Healthy Brain.
- **CORS configuration:** `.streamlit/config.toml` currently uses `server.enableCORS = false` (logs a startup warning). Restrict via `enableCORS = true` and `corsAllowedOrigins` before any shared/networked deployment.

## 3. Future Work

1. Export per-sample classifier logits/predictions on a held-out split to generate verified confusion matrices, P/R/F1, ECE, Brier score, and risk-coverage curves.
2. Fit post-hoc temperature scaling strictly on a dedicated validation partition (never test data).
3. Benchmark `ood_detector.py` on an independent OOD dataset (AUROC, FPR@95%TPR).
4. Evaluate dataset-wide perturbation curves across `mild`/`moderate`/`severe` presets.
5. Extend preprocessing/inference to volumetric DICOM/NIfTI data with valid spacing metadata.
6. Re-run `pip-audit` and upgrade `Pillow` once an official fix for `CVE-2026-137940` is released.
