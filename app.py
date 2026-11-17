"""
app.py — NeuroVision AI Dashboard
Entry point for the Streamlit multi-page application.
"""

import sys
import html as _html
from pathlib import Path

# Allow imports from project root
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import torch

from src.ui_components import (
    init_page,
    render_metric_card,
    render_study_uploader,
    render_medical_disclaimer,
    get_current_study,
)
from src.utils import classifier_model_status, segmenter_model_status

# ── Page Init ────────────────────────────────────────────────
init_page("NeuroVision AI", "", "Dashboard")


# ── Hero Section ─────────────────────────────────────────────
st.markdown("""
<div class="nv-hero">
    <div style="display:inline-flex; align-items:center; gap:0.55rem; background:rgba(255,255,255,0.06); border:1px solid rgba(255,255,255,0.12); padding:0.35rem 1.1rem; border-radius:980px; margin-bottom:1.35rem; backdrop-filter:blur(12px);">
        <span style="font-size:0.9rem;">🧠</span>
        <span style="font-size:0.76rem; font-weight:600; letter-spacing:0.06em; text-transform:uppercase; color:#64D2FF;">Medical AI Research Platform</span>
    </div>
    <h1 class="nv-hero-title">NeuroVision AI</h1>
    <p class="nv-hero-subtitle">
        Intelligent Brain Tumor Detection, 2D Segmentation &amp; Classification
    </p>
    <p class="nv-hero-desc">
        Integrated multi-task deep learning architecture powered by EfficientNet-B0 transfer learning,
        U-Net pixel-level boundary delineation, and Grad-CAM explainable visual attention.
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ── System Status Telemetry ───────────────────────────────────
clf_status = classifier_model_status()
seg_status = segmenter_model_status()
device_name = "CUDA" if torch.cuda.is_available() else "CPU"
study = get_current_study()
study_status = "Loaded" if study else "None"

c1, c2, c3, c4 = st.columns(4)
with c1:
    color = "var(--success)" if clf_status["exists"] else "var(--danger)"
    render_metric_card("Classifier Engine",
                       "Online" if clf_status["exists"] else "Offline",
                       "EfficientNet-B0", color, stagger=1)
with c2:
    color = "var(--success)" if seg_status["exists"] else "var(--warning)"
    render_metric_card("Segmentation Engine",
                       "Online" if seg_status["exists"] else "Not Trained",
                       "U-Net", color, stagger=2)
with c3:
    render_metric_card("Compute Device", device_name,
                       "PyTorch Backend", "var(--primary)", stagger=3)
with c4:
    color = "var(--success)" if study else "var(--text-muted)"
    render_metric_card("Active Study", study_status,
                       "Session Memory", color, stagger=4)


# ── Quick Start ───────────────────────────────────────────────
st.divider()
st.markdown("""
<div style="margin-bottom:1.1rem;">
    <div class="nv-sidebar-label">IMAGING INTAKE</div>
    <div style="font-size:1.3rem; font-weight:700; letter-spacing:-0.025em; color:#FFFFFF;">
        Load Brain MRI Study
    </div>
    <div style="font-size:0.88rem; color:var(--text-muted); margin-top:0.25rem;">
        Upload an axial brain scan or load the benchmark clinical sample. The study session synchronizes seamlessly across all analytical workspaces.
    </div>
</div>
""", unsafe_allow_html=True)

study = render_study_uploader("dashboard")

if study:
    # SEC-02: escape filename before injecting into HTML
    _fname = _html.escape(study.get('filename', 'MRI'))
    _w, _h = study['original_size']
    st.markdown(f"""
    <div style="display:inline-flex; align-items:center; gap:0.5rem; background:rgba(48,209,88,0.12); border:1px solid rgba(48,209,88,0.3); border-radius:980px; padding:0.4rem 1.1rem; margin-bottom:1rem;">
        <span style="font-size:0.85rem;">✓</span>
        <span style="font-size:0.85rem; font-weight:500; color:#30D158;">Active Study: <b>{_fname}</b> ({_w}×{_h} px)</span>
    </div>
    """, unsafe_allow_html=True)
    col1, col2, _ = st.columns([1, 1, 2])
    with col1:
        st.image(study["display_image"], caption="Original Patient MRI", use_container_width=True)
    with col2:
        st.image(study["display_clahe"], caption="CLAHE Contrast Enhanced", use_container_width=True)


# ── Analysis Modules ──────────────────────────────────────────
st.divider()
st.markdown("""
<div style="margin-bottom:1.15rem;">
    <div class="nv-sidebar-label">SYSTEM CAPABILITIES</div>
    <div style="font-size:1.3rem; font-weight:700; letter-spacing:-0.025em; color:#FFFFFF;">
        Core Analytical Workspaces
    </div>
</div>
""", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="nv-feature-card nv-stagger-1">
        <span class="nv-feature-icon">🔬</span>
        <div class="nv-feature-title">MRI Analysis Suite</div>
        <div class="nv-feature-desc">
            End-to-end multi-stage pipeline uniting EfficientNet-B0 transfer learning,
            2D U-Net tumor segmentation, and Grad-CAM explainable feature attributions.
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.page_link("pages/1_🔬_Analysis.py",
                 label="Launch Analysis Workspace", icon="🔬")

with col2:
    st.markdown("""
    <div class="nv-feature-card nv-stagger-2">
        <span class="nv-feature-icon">📊</span>
        <div class="nv-feature-title">Model Specifications</div>
        <div class="nv-feature-desc">
            Rigorous architectural benchmarks, parameter breakdown, BRISC dataset partitions,
            and verified 96.31% held-out test accuracy metrics.
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.page_link("pages/2_📊_Model_Info.py",
                 label="View Model Information", icon="📊")

with col3:
    st.markdown("""
    <div class="nv-feature-card nv-stagger-3">
        <span class="nv-feature-icon">ℹ️</span>
        <div class="nv-feature-title">Academic &amp; Project Info</div>
        <div class="nv-feature-desc">
            Velalar College of Engineering &amp; Technology project overview,
            undergraduate engineering team, literature citations, and regulatory notice.
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.page_link("pages/3_ℹ️_About.py",
                 label="Read About Project", icon="ℹ️")


# ── System Architecture ───────────────────────────────────────
st.divider()
st.markdown("""
<div style="margin-bottom:1rem;">
    <div class="nv-sidebar-label">DATA PIPELINES</div>
    <div style="font-size:1.3rem; font-weight:700; letter-spacing:-0.025em; color:#FFFFFF;">
        Neural Network Architectures
    </div>
</div>
""", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["Classification Pipeline", "Segmentation Pipeline"])

def _flow(*nodes):
    parts = []
    for i, node in enumerate(nodes):
        # SEC-02: nodes are hardcoded constants; escape defensively for future-proofing
        _node = _html.escape(str(node))
        parts.append(f'<div class="nv-flow-node">{_node}</div>')
        if i < len(nodes) - 1:
            parts.append('<div class="nv-flow-arrow">→</div>')
    return (
        '<div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap; padding:1rem 0;">'
        + "".join(parts)
        + "</div>"
    )

with tab1:
    st.markdown(_flow(
        "Input MRI", "CLAHE Enhancement", "Resize 224×224",
        "EfficientNet-B0", "Softmax", "4-Class Prediction"
    ), unsafe_allow_html=True)

with tab2:
    st.markdown(_flow(
        "Input MRI", "CLAHE Enhancement", "Grayscale 256×256",
        "U-Net Encoder-Decoder", "Sigmoid", "Binary Tumor Mask"
    ), unsafe_allow_html=True)


# ── Technology Stack ──────────────────────────────────────────
st.markdown("""
<div style="font-size:1.15rem; font-weight:600; color:var(--text-primary); margin:1.5rem 0 1rem;">
    Technology Stack
</div>
""", unsafe_allow_html=True)

tc1, tc2, tc3, tc4 = st.columns(4)
_stack = [
    ("PyTorch", "Deep Learning Framework"),
    ("EfficientNet-B0", "Transfer Learning Classifier"),
    ("U-Net", "2D MRI Segmentation"),
    ("Streamlit", "Interactive Web Interface"),
]
for col, (name, desc) in zip([tc1, tc2, tc3, tc4], _stack):
    with col:
        # SEC-02: name/desc are hardcoded constants; escape defensively
        _name = _html.escape(name)
        _desc = _html.escape(desc)
        st.markdown(f"""
        <div class="nv-card" style="text-align:center; padding:1rem;">
            <div style="font-weight:600; color:var(--primary); margin-bottom:0.25rem;">{_name}</div>
            <div style="font-size:0.8rem; color:var(--text-muted);">{_desc}</div>
        </div>
        """, unsafe_allow_html=True)

st.divider()
render_medical_disclaimer()