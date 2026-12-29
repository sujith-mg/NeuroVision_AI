# NeuroVision AI 2.0 — Phase 7 Report: QA, Security Remediation & Final Verification

**Date:** 2026-12-29  
**Branch:** `v2-dev` (base: `main` at `0acb2d5`)  
**Status:** **Verification Complete — Ready for Review (No commit, no push, Phase 8 not started)**

---

## 1. Executive Summary

Phase 7 remediated **30 of 31** reported dependency vulnerabilities by upgrading `filelock` from `4.2.10` to `4.3.0` (verified compatible via `pip check`). All **92 automated tests pass** (`1 skipped` because optional `reportlab` is not installed), Bandit reports **0 Medium / 0 High** issues, Streamlit starts cleanly (`HTTP 200`), and both original v1.0 model checkpoints match their baseline SHA-256 digests byte-for-byte. One upstream vulnerability (`pillow 13.0.0`, `CVE-2026-137940`) remains unresolved because no patched release exists on PyPI yet.

---

## 2. Branch & Working-Tree Status

- **Active branch:** `v2-dev` (`main` untouched)
- **Uncommitted changes present:** Yes (all V2 Phase 3–7 work remains uncommitted on `v2-dev` per strict boundary rules)
- **Tracked files modified (3):** `src/models/classifier.py`, `src/models/gradcam.py`, `src/ui_components.py`
- **No commits or pushes made.**

---

## 3. Dependency Vulnerabilities Found (Before Remediation)

From Phase 6 `pip-audit`:
- `filelock 4.2.10` — **30 CVEs** (`CVE-2026-144333`–`CVE-2026-144405`); fixed in `4.3.0` (and `4.2.12` for `CVE-2026-144405`).
- `pillow 13.0.0` — **1 CVE** (`CVE-2026-137940`); no fixed version published on PyPI.
- `torch 2.14.0+cpu`, `torchvision 0.29.0+cpu` — skipped (custom PyTorch CPU wheel index, not on PyPI).

---

## 4. Changes Made & Compatibility Checks

- Checked PyPI index versions:
  - `filelock`: installed `4.2.10`, latest `4.7.0`. Applied minimal targeted upgrade: `pip install "filelock==4.3.0"`.
  - `pillow`: installed `13.0.0`, **latest available on PyPI is `13.0.0`** — no upgrade possible; no invented fix.
- `torch` (`2.14.0+cpu`) and `torchvision` (`0.29.0+cpu`) were **not modified**.
- `pip check` result: **`No broken requirements found.`**
- `requirements.txt` was **not** modified because `filelock` is a transitive dependency of `torch`.

---

## 5. Full `pytest` Results

Command:
```powershell
D:\pr\NeuroVision_AI\.venv\Scripts\python.exe -m pytest D:\pr\NeuroVision_AI\src\tests\ -q
```
Output:
```text
92 passed, 1 skipped in 10.81s
```
- Original v1.0 tests (`test_models.py`, `test_preprocessing.py`): **35/35 passed** (unchanged)
- Phase 3 tests: **26/26 passed**
- Phase 4 tests: **19/19 passed**
- Phase 5 tests: **3/3 passed** (includes existence + AST syntax verification for all 10 registered pages)
- Phase 6 tests: **9 passed, 1 skipped** (`test_pdf_generator_valid_header_and_missing_fields` skipped cleanly because optional `reportlab` is not installed)

---

## 6. Bandit Results

Command:
```powershell
D:\pr\NeuroVision_AI\.venv\Scripts\python.exe -m bandit -r D:\pr\NeuroVision_AI\app.py D:\pr\NeuroVision_AI\src D:\pr\NeuroVision_AI\pages -f txt -ll
```
- **Lines scanned:** `5,684` (`0` skipped, `0` `#nosec`)
- **Undefined:** `0` | **Low:** `204` | **Medium:** `0` | **High:** `0`

---

## 7. `pip-audit` Results (After Remediation)

Command:
```powershell
D:\pr\NeuroVision_AI\.venv\Scripts\python.exe -m pip_audit
```
Output:
```text
Found 1 known vulnerability in 1 package
Name   Version ID              Fix Versions
------ ------- --------------- ------------
pillow 13.0.0  CVE-2026-137940

Name        Skip Reason
----------- -------------------------------------------------------------------------------
torch       Dependency not found on PyPI and could not be audited: torch (2.14.0+cpu)
torchvision Dependency not found on PyPI and could not be audited: torchvision (0.29.0+cpu)
```

---

## 8. Checkpoint SHA-256 Verification

| Checkpoint | Expected Baseline SHA-256 | Actual SHA-256 | Match? |
|------------|---------------------------|----------------|--------|
| `models/classifier_efficientnet.pth` | `C1F5425E8F9004D6CBD41531D941AB23D47EF3A9BB88BC2C40E9DF573D1CFEED` | `C1F5425E8F9004D6CBD41531D941AB23D47EF3A9BB88BC2C40E9DF573D1CFEED` | **EXACT MATCH** |
| `models/segmenter_unet_10epoch_best.pth` | `96914ACF0F9E19F4A5135FC6AE0F25FF2009B68F69ADACF02DA609274F893067` | `96914ACF0F9E19F4A5135FC6AE0F25FF2009B68F69ADACF02DA609274F893067` | **EXACT MATCH** |

Both files remain untouched on disk.

---

## 9. Streamlit QA Results (Automated vs. Manual)

- **Automated checks performed:**
  - Startup smoke test on `http://localhost:8506/_stcore/health`: **`HEALTH_STATUS=200 BODY=ok`** (process stopped cleanly afterward).
  - All 10 registered pages (`app.py`, pages 1–3, pages 4–9) verified present and syntax-valid via `ast.parse()` in `test_all_registered_pages_exist_and_parse`.
  - Automated unit coverage verified invalid/NaN inputs, empty masks, constant CAMs, missing/mismatched checkpoints, forbidden PII keys, malformed JSONL lines, and optional `reportlab` fallback.
- **Manual browser UI testing NOT performed in this phase:** Interactive click-through across all 10 pages in a live browser remains a recommended manual check before final release.

---

## 10. Known Limitations & Unresolved Risks

1. **`pillow 13.0.0` (`CVE-2026-137940`):** No patched version exists on PyPI yet. Mitigated partially by existing 10 MB upload cap, PIL format allowlist (`PNG`/`JPEG`/`BMP`), and `4096×4096` dimension cap. Re-run `pip-audit` once Pillow releases a fix.
2. **PyTorch CPU wheel index:** `torch 2.14.0+cpu` and `torchvision 0.29.0+cpu` cannot be audited automatically by PyPI-based `pip-audit`.
3. **`.streamlit/config.toml` CORS warning:** `server.enableCORS=false` still emits a Streamlit startup warning. Review setting `enableCORS = true` + `corsAllowedOrigins` before any non-local deployment.
4. **Optional `reportlab` not installed:** PDF generation code paths are verified via fallback test, but live PDF binary generation test is skipped until `reportlab` is optionally installed.
5. **Experimental OOD & uncalibrated default confidence:** No fitted validation temperature or independent OOD benchmark dataset exists yet.
6. **Missing classifier confusion matrix CSV:** Failure Analysis Lab displays real U-Net CSV data only and intentionally does not fabricate classifier error matrices.

---

## 11. Files Created / Modified During Phase 7

- **Environment change:** Upgraded `filelock` from `4.2.10` to `4.3.0` in `.venv`.
- **Report created:** `docs/V2_PHASE7_REPORT.md`.
- **No source files, checkpoints, datasets, or `requirements.txt` modified.**

---

## 12. Recommendation for Phase 8 Readiness

**READY for Phase 8 (Research Methodology & Documentation)** on `v2-dev`, carrying forward the documented `CVE-2026-137940` upstream watch item and CORS config note into the final documentation. Manual browser walkthrough of pages 4–9 is recommended before merging `v2-dev` into `main`.
