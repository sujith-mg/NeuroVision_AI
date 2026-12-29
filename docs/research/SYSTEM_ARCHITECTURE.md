# System Architecture

## 1. End-to-End Architecture Diagram

```mermaid
flowchart TD
    IN["1. MRI Upload (PNG/JPEG/BMP)"] --> VAL["2. Validation (10 MB, PIL Format, 4096x4096)"]
    VAL --> PREP["3. Preprocessing (src/preprocessing.py)"]
    PREP --> CLF["4. EfficientNet-B0 Classifier (224x224 CLAHE)"]
    PREP --> SEG["5. U-Net 2D Segmenter (256x256 Raw Grayscale)"]
    CLF --> CAM["6. Grad-CAM (features[-1], raw float map)"]

    PREP --> STRESS["7. Stress Simulator (6 deterministic transforms)"]
    STRESS --> CLF
    STRESS --> SEG
    STRESS --> XAI["8. Explanation Reliability Tester"]
    CAM --> XAI

    CLF --> CON["9. Heuristic Consistency Engine"]
    SEG --> CON

    PREP --> OOD["10. Experimental OOD Detector"]
    CLF --> OOD

    CLF --> ABS["11. 5-State Adaptive Abstention Engine"]
    STRESS --> ABS
    CON --> ABS
    XAI --> ABS
    OOD --> ABS

    ABS --> UI["Streamlit Pages (v1.0: 1-3, V2: 4-9)"]
    REG["SHA-256 Model Registry"] --> CLF
    REG --> SEG
    FAIL["Failure Analysis Lab (real CSV)"] --> UI
    ABS --> PDF["Optional ReportLab PDF (non-PII)"]
    ABS --> LOG["Local JSONL Experiment Tracker"]
```

## 2. Module Data Flow Summary

1. **Input & Validation:** Rejects oversized, unsupported-format, or extreme-dimension uploads before tensor creation.
2. **Dual Preprocessing:** Generates `classifier_tensor` (`[1,3,224,224]`, CLAHE + ImageNet norm) and `segmenter_tensor` (`[1,1,256,256]`, raw grayscale `[0,1]`).
3. **Model Inference:** `BrainTumorClassifier` and `BrainTumorSegmenter` load verified v1.0 `.pth` weights with `torch.load(..., weights_only=True)`.
4. **Audit Layer:** Copies of the input are perturbed deterministically; original arrays remain immutable.
5. **Decision Layer:** `evaluate_abstention()` emits one of five explicit states with human-readable reasons.
6. **Persistence & Export:** Non-PII JSONL records are appended to `logs/experiments.jsonl`; optional PDF bytes strip absolute filesystem paths and refuse patient identifiers.
