# NeuroVision AI 2.0 — Manual Browser QA Report

**Date:** 2026-12-29  
**Branch:** `v2-dev`  
**URL Tested:** `http://localhost:8507`  
**Browser:** Built-in interactive browser (Antigravity `browser` subagent, `1280×900` viewport)  
**Host-Verified Origin:** `http://localhost:8507` (no blocked origins)  
**Screenshot Evidence:** `C:\Users\welcome\.gemini\antigravity\brain\e5274a13-48e4-45c4-a26c-cf26c3ceedf0\browser_evidence\33f36d97-cf7d-43b8-a6e6-f91d7af6233c\final_step_39.png`  
**Final Manual QA Status:** **FUNCTIONALLY PASSED (6/6 pages loaded with 0 runtime errors) — Minor UI/Theme Fixes Recommended**

---

## 1. Environment Details

- **OS:** Windows (`Python 3.14.4`, `torch 2.14.0+cpu`, `filelock 4.3.0`, `Pillow 13.0.0`)
- **Streamlit Server:** Started from `D:\pr\NeuroVision_AI\app.py` on port `8507` (stopped cleanly after QA)
- **Optional Dependency:** `reportlab` not installed in `.venv`

---

## 2. Per-Page Test Results

| # | Page | Status | Runtime Errors | Key Verified Outputs |
|---|------|--------|----------------|----------------------|
| 1 | **Self-Audit Center** (`/Self_Audit_Center`) | **PASSED** | None | Empty state shown; Sample MRI loaded; `RESULT ACCEPTED FOR REVIEW`; `Meningioma` (`85.23%`, uncalibrated raw softmax); Entropy `0.419`; Top-2 margin `0.797`; Consistency `CONSISTENT_HEURISTIC` (`1,703 px`, `2.60%`); OOD: no anomalies flagged; Both checkpoints `OK` with SHA-256; `reportlab` install notice shown; saved `manual_qa_test_001` and confirmed it appeared in Local Experiment History. |
| 2 | **Stress Simulator** (`/Stress_Simulator`) | **PASSED** | None | Original vs. `gaussian_noise (intensity=15.0, seed=42)` displayed; **Flip: YES** (`Meningioma 85.2% → Glioma 30.8%`, drop `+54.47 pp`); Plotly grouped bar chart rendered; Seg stability: Dice `0.9873`, IoU `0.9750`, Area Delta `-13 px` (`base: 1,703 px`). |
| 3 | **Consistency Engine** (`/Consistency_Engine`) | **PASSED** | None | Heuristic disclaimer banner shown; `CONSISTENT_HEURISTIC` (`is_heuristic=True`); `Meningioma 85.2%`; Tumor Prob Sum `95.7%`; Mask Area `2.60%` (`1,703 px`); no warning flags; Plotly chart & mask rendered. |
| 4 | **Explanation Reliability** (`/Explanation_Reliability`) | **PASSED** | None | Ran `Target Class: Glioma`, `gaussian_noise (10.0, seed=42)`; Cosine `0.3044`, Pearson `r = -0.1831`, Spearman `ρ = -0.0278`, MAE `0.2572`; all 4 heatmaps/overlays rendered; non-accuracy disclaimers shown. |
| 5 | **Failure Analysis Lab** (`/Failure_Analysis`) | **PASSED** | None | `860` pairs, Mean Dice `0.8306` (`Median: 0.9207`), Mean IoU `0.7583`, Missed Empty Pred `35`; Dice histogram, Failure Category bar chart, Top-25 worst dataframe, CSV export button, and explicit missing classifier confusion-matrix notice all rendered. |
| 6 | **MRI Comparison** (`/MRI_Comparison`) | **PASSED (empty state)** | None | Non-longitudinal 2D warning displayed; Scan A & Scan B uploaders (`10MB per file • PNG, JPG, BMP`) and empty-state prompt rendered cleanly. |

---

## 3. Notable Scientific Observation

On the built-in sample MRI, mild `gaussian_noise (intensity=15.0, seed=42)` caused `EfficientNet-B0` to flip its prediction from `Meningioma (85.2%)` to `Glioma (30.8%)` (`+54.47 pp` confidence drop), while `U-Net` segmentation remained stable (`Dice = 0.9873`, `IoU = 0.9750`). Similarly, `Grad-CAM` correlation dropped sharply (`Cosine = 0.3044`, `Pearson r = -0.1831`). This demonstrates the practical value of the V2 Self-Audit Engine without retraining v1.0 models.

---

## 4. UI / Theme Bugs Discovered (Non-Blocking)

1. **Dark-theme contrast issues:**
   - Sidebar navigation links render in dark text on a dark sidebar background.
   - File uploader `"Upload"` buttons render light text on a white button background (low legibility); uploader helper text is dark-on-dark.
   - `Deterministic Seed` / `Seed` labels and Stress Simulator Plotly legend (`Original`, `Perturbed`) have low dark-on-dark contrast.
   - `Lowest-Dice Cases` dataframe renders with a white table background in dark mode.
2. **Duplicate sidebar navigation & broken custom `Home` link:**
   - Both Streamlit's built-in 10-page sidebar navigation and the custom `NAVIGATION` section appear simultaneously.
   - The custom `Home` link renders `href=""`, navigating to the current page rather than `/`.
3. **Text wrapping / truncation at `1280×900`:**
   - Metric card values/labels wrap mid-word (`Meni-ngio-ma`, `Glio-ma`, `PREDICTIO-N FLIP?`, `CONFIDENC-E DROP`, `CONSISTENT_HEURISTI-C`).
   - `"Save Audit to Local Experiment Log"` truncates to `"Save Audit to Local Experiment ..."`, and `"gaussian_noise"` clips slightly in narrow selectboxes.

---

## 5. Recommended Fixes (Not Yet Applied)

1. Hide Streamlit's default sidebar nav (`showSidebarNavigation = false` in `.streamlit/config.toml`) **or** remove the duplicate custom `NAVIGATION` loop, and fix the `Home` link target.
2. Add CSS rules in `assets/styles.css` for sidebar link contrast, file uploader button/helper contrast, number-input labels, and `overflow-wrap: normal` / smaller font sizes on metric cards.
3. Explicitly set `font=dict(color="#F0F1EB")` / legend font color on Plotly grouped bar charts.
4. Set `max_width` / shorter button labels on Self-Audit Center and widen selectbox columns on Stress Simulator / Explanation Reliability.
5. Optionally remove the QA entry `manual_qa_test_001` from `logs/experiments.jsonl` before final commit/release if a clean log file is desired.

---

## 6. Scenarios Not Tested in This Walkthrough

- **File uploads (valid, invalid format, corrupted bytes, >10 MB, >4096×4096)** on pages 4–7 and **Scan A + Scan B upload** on MRI Comparison were not exercised in the browser because no test files were staged in `browser_sandbox/uploads/`. *(Upload validation logic is covered by earlier unit/security tests.)*
- **CSV download click** on Failure Analysis Lab and **non-default slider/threshold edits** were not exercised beyond default run verification.
- **Live PDF binary download** was not exercised because optional `reportlab` is not installed (fallback message verified).
