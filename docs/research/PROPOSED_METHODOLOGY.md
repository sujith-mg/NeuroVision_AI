# Proposed Methodology

## 1. Design Principle

NeuroVision AI 2.0 follows a **non-invasive wrapper methodology**: verified v1.0 model weights (`EfficientNet-B0` and 2D `U-Net`) and preprocessing remain untouched. Two strictly additive read-only helpers expose internal signals needed for auditing:
- `BrainTumorClassifier.predict_with_logits()` and `extract_features()` (`src/models/classifier.py`)
- `GradCAMGenerator.generate_with_raw()` (`src/models/gradcam.py`)

## 2. Conceptual Distinction Between Core Evaluation Properties

| Property | Question Answered | Module in NeuroVision AI 2.0 | Status |
|----------|-------------------|------------------------------|--------|
| **Prediction Accuracy** | How often does the model match ground-truth labels? | `src/evaluation/classification_metrics.py`, `segmentation_metrics.py` | U-Net measured (CSV); classifier aggregate recorded |
| **Robustness** | How stable are predictions/masks under controlled perturbations? | `src/self_audit/stress_simulator.py`, `robustness_metrics.py` | Implemented & unit-tested |
| **Explanation Stability** | How consistent are continuous `Grad-CAM` maps under perturbation? | `src/self_audit/explanation_tester.py` | Implemented & unit-tested (distinct from accuracy) |
| **Reliability / Abstention** | Should the output be accepted for human review or flagged/abstained? | `src/self_audit/abstention_engine.py` | Implemented (5 explicit states) |
| **OOD Detection** | Does the input deviate sharply from typical image/feature stats? | `src/self_audit/ood_detector.py` | **Experimental** (unbenchmarked) |
| **Heuristic Consistency** | Do independent classifier & segmenter outputs look plausible together? | `src/self_audit/consistency_engine.py` | **Heuristic** (`is_heuristic=True`) |

## 3. Core Audit Pipeline

1. **Input Validation (`src/ui_components.py`):** Enforces 10 MB cap, actual Pillow format allowlist (`PNG`, `JPEG`, `BMP`), and `4096×4096` dimension cap prior to preprocessing.
2. **Controlled Stress Testing (`stress_simulator.py`):** Applies six deterministic perturbations (`gaussian_noise`, `gaussian_blur`, `brightness`, `contrast`, `rotation`, `jpeg_degradation`) to copies of the input using explicit `seed` values. Computes prediction flip rate, confidence drop, and mask-to-baseline Dice/IoU.
3. **Heuristic Cross-Task Auditing (`consistency_engine.py`):** Compares summed tumor probability against predicted mask area %. Flags potential mismatches (`tumor_class_with_empty_mask`, `healthy_class_with_unexpected_mask`, `tumor_class_with_tiny_mask`). Explicitly documents that an empty mask never proves a Healthy Brain.
4. **Explanation Reliability (`explanation_tester.py`):** Measures cosine similarity, Pearson `r`, Spearman `ρ`, and MAE between continuous float CAM maps, safely returning `None` for constant/all-zero maps. Includes optional ground-truth overlap (kept distinct from segmentation accuracy) and model-agnostic occlusion sensitivity.
5. **Adaptive Abstention (`abstention_engine.py`):** Combines optional validation-fitted temperature scaling ($p = \mathrm{softmax}(z / T)$), normalized entropy, top-2 margin, stress flip rate, CAM correlation, consistency status, and experimental OOD flags into five priority-ordered states:
   1. `OUT-OF-DISTRIBUTION INPUT`
   2. `MODEL CONSISTENCY WARNING`
   3. `LOW CONFIDENCE`
   4. `NEEDS EXPERT REVIEW`
   5. `RESULT ACCEPTED FOR REVIEW`
6. **Governance & Reporting (`src/mlops/`, `src/reporting/`):** Verifies SHA-256 digests of `.pth` checkpoints before audit, logs non-PII JSONL experiment runs, and optionally exports PDF research summaries via `reportlab`.
