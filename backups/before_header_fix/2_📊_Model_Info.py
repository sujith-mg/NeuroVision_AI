"""
pages/2_📊_Model_Info.py
Model Architecture, Specifications, Training Strategy, and Verified Evaluation Metrics.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import torch
import plotly.graph_objects as go

from src.ui_components import (
    init_page,
    render_page_header,
    render_metric_card,
    render_medical_disclaimer,
)
from src.utils import classifier_model_status, segmenter_model_status
from src.models.classifier import CLASSES

init_page("Model Info — NeuroVision AI", "", "Model Info")

render_page_header(
    "Model Architecture & Performance",
    "Detailed technical specifications, training pipelines, and verified benchmark metrics",
    "Model Specifications",
)

# ── Live Engine Status ────────────────────────────────────────
clf_status = classifier_model_status()
seg_status = segmenter_model_status()

st.markdown('<div class="nv-card-header">Live Engine Telemetry</div>', unsafe_allow_html=True)

tc1, tc2, tc3, tc4 = st.columns(4)
with tc1:
    c_color = "var(--success)" if clf_status["exists"] else "var(--danger)"
    render_metric_card(
        "EfficientNet-B0",
        f"{clf_status['size_mb']} MB" if clf_status["exists"] else "Not Found",
        "Online" if clf_status["exists"] else "Offline",
        c_color, stagger=1
    )
with tc2:
    s_color = "var(--success)" if seg_status["exists"] else "var(--warning)"
    render_metric_card(
        "U-Net Segmenter",
        f"{seg_status['size_mb']} MB" if seg_status["exists"] else "Not Trained",
        "Online" if seg_status["exists"] else "Weights Missing",
        s_color, stagger=2
    )
with tc3:
    device_name = "CUDA (RTX 3050)" if torch.cuda.is_available() else "CPU Execution"
    render_metric_card("PyTorch Engine", device_name, f"v{torch.__version__}", "var(--primary)", stagger=3)
with tc4:
    render_metric_card("Target Classes", "4 Classes", "Balanced Benchmark", "var(--primary)", stagger=4)

st.markdown("<br>", unsafe_allow_html=True)

# ── Verified Classification Evaluation ────────────────────────
st.markdown('<div class="nv-card-header">Verified Classification Performance (Held-out 1,600 Image Test Set)</div>', unsafe_allow_html=True)

perf_col1, perf_col2, perf_col3 = st.columns([1, 1, 1])
with perf_col1:
    render_metric_card("Overall Test Accuracy", "96.31%", "1,541 / 1,600 correct test images", "var(--success)", stagger=1)
with perf_col2:
    render_metric_card("Healthy Brain Accuracy", "100.00%", "400 / 400 correct (zero false alarms)", "var(--success)", stagger=2)
with perf_col3:
    render_metric_card("Cross-Entropy Loss", "0.1777", "on held-out test partition", "var(--primary)", stagger=3)

# Breakdown Chart
class_accuracies = {
    "Glioma": 96.50,
    "Meningioma": 90.50,
    "Pituitary Tumor": 98.25,
    "Healthy Brain": 100.00,
}

fig = go.Figure()
fig.add_trace(go.Bar(
    x=list(class_accuracies.keys()),
    y=list(class_accuracies.values()),
    text=[f"{v:.1f}%" for v in class_accuracies.values()],
    textposition="auto",
    textfont=dict(color="white", size=13, family="-apple-system, BlinkMacSystemFont, 'SF Pro Display', sans-serif"),
    marker=dict(
        color=["#FF453A", "#FF9F0A", "#BF5AF2", "#30D158"],
        line=dict(color="rgba(255,255,255,0.15)", width=0),
        opacity=0.92,
    )
))
fig.update_layout(
    title=dict(
        text="Held-Out Test Set Accuracy per Class (400 Scans per Category)",
        font=dict(size=14, color="rgba(255,255,255,0.9)", family="-apple-system, BlinkMacSystemFont, 'SF Pro Display', sans-serif")
    ),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="rgba(255,255,255,0.9)", family="-apple-system, BlinkMacSystemFont, 'SF Pro Text', sans-serif"),
    yaxis=dict(
        range=[70, 105],
        title=dict(text="Accuracy (%)", font=dict(size=12, color="rgba(235,235,245,0.5)")),
        gridcolor="rgba(255,255,255,0.06)",
        tickfont=dict(color="rgba(235,235,245,0.6)", size=11),
    ),
    xaxis=dict(
        title=dict(text="Pathological Category", font=dict(size=12, color="rgba(235,235,245,0.5)")),
        gridcolor="rgba(255,255,255,0.06)",
        tickfont=dict(color="rgba(255,255,255,0.9)", size=12),
    ),
    margin=dict(l=40, r=40, t=50, b=40),
    height=340,
)
st.plotly_chart(fig, use_container_width=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Architecture Details ──────────────────────────────────────
st.markdown('<div class="nv-card-header">Model Architectures &amp; Pipelines</div>', unsafe_allow_html=True)

arch_c1, arch_c2 = st.columns(2)

with arch_c1:
    st.markdown("""
    <div class="nv-card" style="height:100%;">
        <div style="font-size:1.1rem; font-weight:600; color:var(--primary); margin-bottom:0.5rem;">
            🔬 EfficientNet-B0 Classifier
        </div>
        <div style="font-size:0.88rem; line-height:1.7; color:var(--text-secondary);">
            <b>Backbone:</b> EfficientNet-B0 (MBConv with Squeeze-and-Excitation)<br>
            <b>Pretrained Initialization:</b> ImageNet-1K V1 weights<br>
            <b>Classification Head:</b> <code>Dropout(0.3) → Linear(1280, 4)</code><br>
            <b>Input Resolution:</b> 224 × 224 × 3 RGB<br>
            <b>Contrast Enhancement:</b> CLAHE (Clip limit = 2.0, Grid = 8×8)<br>
            <b>Normalization:</b> ImageNet Mean [0.485, 0.456, 0.406], Std [0.229, 0.224, 0.225]<br>
            <b>Loss Function:</b> Label-Smoothed Cross-Entropy (α = 0.1)<br>
            <b>Optimizer:</b> AdamW (lr = 1e-4, weight_decay = 1e-5, Cosine Annealing)<br>
            <b>File Location:</b> <code>models/classifier_efficientnet.pth</code>
        </div>
    </div>
    """, unsafe_allow_html=True)

with arch_c2:
    st.markdown("""
    <div class="nv-card" style="height:100%;">
        <div style="font-size:1.1rem; font-weight:600; color:var(--primary); margin-bottom:0.5rem;">
            🧠 U-Net 2D MRI Segmenter
        </div>
        <div style="font-size:0.88rem; line-height:1.7; color:var(--text-secondary);">
            <b>Architecture:</b> 2D Encoder-Decoder with Skip Connections (not volumetric)<br>
            <b>Encoder Depth:</b> 4 Double-Conv blocks (1 → 64 → 128 → 256 → 512)<br>
            <b>Bottleneck:</b> Double-Conv block (512 → 1024)<br>
            <b>Decoder Depth:</b> 4 Transposed-Conv upsamplers (1024 → 512 → 256 → 128 → 64)<br>
            <b>Output Head:</b> Conv 1×1 → Sigmoid activation (0 to 1 continuous probability)<br>
            <b>Input Resolution:</b> 256 × 256 × 1 Grayscale MRI<br>
            <b>Target Output:</b> 256 × 256 × 1 Binary Tumor Mask<br>
            <b>Loss Function:</b> Binary Cross-Entropy (BCE)<br>
            <b>Dataset Partition:</b> BRISC 2025 (3,933 train / 860 test)<br>
            <b>File Location:</b> <code>models/segmenter_unet.pth</code>
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Dataset Details ───────────────────────────────────────────
st.markdown('<div class="nv-card-header">Dataset Specifications &amp; Partitions</div>', unsafe_allow_html=True)

st.markdown("""
<div class="nv-card">
    <table style="width:100%; border-collapse:collapse; font-size:0.88rem;">
        <thead>
            <tr style="border-bottom:1px solid var(--border); text-align:left; color:var(--primary);">
                <th style="padding:0.6rem;">Dataset</th>
                <th style="padding:0.6rem;">Task</th>
                <th style="padding:0.6rem;">Training Samples</th>
                <th style="padding:0.6rem;">Testing Samples</th>
                <th style="padding:0.6rem;">Separation Strategy</th>
            </tr>
        </thead>
        <tbody>
            <tr style="border-bottom:1px solid var(--border);">
                <td style="padding:0.6rem; font-weight:500;">Brain Tumor MRI Dataset</td>
                <td style="padding:0.6rem;">4-Class Classification</td>
                <td style="padding:0.6rem;">1,600 scans (400 per class)</td>
                <td style="padding:0.6rem;">1,600 scans (400 per class)</td>
                <td style="padding:0.6rem;">Independent Training/Testing folders</td>
            </tr>
            <tr>
                <td style="padding:0.6rem; font-weight:500;">BRISC 2025 Segmentation</td>
                <td style="padding:0.6rem;">2D Tumor Mask Delineation</td>
                <td style="padding:0.6rem;">3,933 image-mask pairs</td>
                <td style="padding:0.6rem;">860 image-mask pairs</td>
                <td style="padding:0.6rem;">Prefix-enforced benchmark split (<code>_train_</code> / <code>_test_</code>)</td>
            </tr>
        </tbody>
    </table>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Training & Verification Commands ──────────────────────────
with st.expander("🛠️ Reproducibility & CLI Execution Commands"):
    st.markdown("""
    **To evaluate the EfficientNet-B0 classifier on the held-out test set:**
    ```bash
    py -3 train_classifier.py --evaluate
    ```

    **To train or fine-tune the classifier:**
    ```bash
    py -3 train_classifier.py --epochs 30 --batch-size 32 --lr 0.0001
    ```

    **To train the U-Net 2D segmentation model on the BRISC dataset:**
    ```bash
    py -3 train_segmenter.py --epochs 50 --batch-size 8 --lr 0.0001
    ```

    **To evaluate the U-Net model on the 860 BRISC test images:**
    ```bash
    py -3 train_segmenter.py --evaluate
    ```

    **To execute all automated unit tests:**
    ```bash
    py -3 -m pytest src/tests/ -v
    ```
    """)

st.divider()
render_medical_disclaimer()
