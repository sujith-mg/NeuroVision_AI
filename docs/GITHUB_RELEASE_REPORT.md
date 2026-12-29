# NeuroVision AI v1.0 — GitHub Release Report

**Date:** 2026-12-29  
**Repository URL:** `https://github.com/sujith-mg/NeuroVision_AI`  
**Release URL:** `https://github.com/sujith-mg/NeuroVision_AI/releases/tag/v1.0`  
**Branch:** `main` (up to date with `origin/main`)  
**Release Tag:** `v1.0` (annotated tag object `b26f1dbc1fbc79df1824c81fea99e9384a8f5dcc`)  
**Commit Hash:** `02d9e316ea785b284ae61331d16be8fb78d5d95d` (`02d9e31`)  
**Commit Message:** `Initial stable release of NeuroVision AI v1.0`  
**Tag Message:** `Stable release of NeuroVision AI`

---

## 1. Final Status Summary

| Step | Status |
|------|--------|
| `assets/styles.css` restored to `e2bcfeb` | **Done** |
| `.gitignore` updated (`*.bak`, `backups/`, `scratch/`, `outputs/`) | **Done** |
| Unneeded/duplicate files untracked (kept locally on disk) | **Done** |
| `README.md` updated for v1.0 (checksums, verified CSV metrics) | **Done** |
| Baseline pytest (`35/35 passed`) | **Done** |
| Commit `02d9e31` pushed to `origin/main` | **Verified** |
| Annotated tag `v1.0` pushed to `origin` | **Verified** |
| GitHub Release `NeuroVision AI v1.0` published | **Verified** |
| Both `.pth` model assets uploaded & SHA-256 matched | **Verified** |

---

## 2. Verified Remote Refs

- `refs/heads/main` -> `02d9e316ea785b284ae61331d16be8fb78d5d95d`
- `refs/tags/v1.0` -> `b26f1dbc1fbc79df1824c81fea99e9384a8f5dcc`

---

## 3. Verified GitHub Release Assets

| Asset | Size (Bytes) | State | GitHub SHA-256 Digest |
|-------|--------------|-------|----------------------|
| `classifier_efficientnet.pth` | 16,350,159 (15.59 MB) | `uploaded` | `sha256:c1f5425e8f9004d6cbd41531d941ab23d47ef3a9bb88bc2c40e9df573d1cfeed` |
| `segmenter_unet_10epoch_best.pth` | 124,234,871 (118.48 MB) | `uploaded` | `sha256:96914acf0f9e19f4a5135fc6ae0f25ff2009b68f69adacf02da609274f893067` |

Both digests match the local SHA-256 hashes computed prior to upload.

---

## 4. Files Included in Commit `02d9e31`

- Modified: `.gitignore`, `README.md`
- Added: `docs/GITHUB_RELEASE_AUDIT.md`
- Untracked (removed from Git index only; files kept locally on disk):
  - `models/classifier_efficientnet.pth.bak`
  - `backups/` (6 files)
  - `outputs/unet_test_comparison.png`, `outputs/unet_test_metrics.csv` (SHA-256 identical to `project_results/`)
  - `scratch/test_app_pages.py`

## 5. Files Excluded / Remaining Untracked Locally

- `Main.java` (unrelated file, untracked)
- `docs/GITHUB_RELEASE_REPORT.md` (untracked; ready to commit separately if desired)
- `models/classifier_efficientnet.pth`, `models/segmenter_unet_10epoch_best.pth` (ignored by `*.pth`; published via GitHub Releases)
- `dataset/`, `segmentation_dataset/`, `segmentation_dataset.zip`, `src.zip.zip`, `.venv/`, `*.log`, `*.bak`, `backups/`, `scratch/`, `outputs/`

## 6. Remaining Optional Follow-Ups

- Commit `docs/GITHUB_RELEASE_REPORT.md` as a separate documentation commit (if approved).
- Replace screenshot placeholders in `README.md` with actual app screenshots.
- Begin **NeuroVision AI 2.0** Phase 1 (`docs/V2_BASELINE_AUDIT.md` and `docs/V2_IMPLEMENTATION_PLAN.md`).
