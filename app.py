"""
app.py — NeuroVision AI 2.0 Mission Control Home
Entry point for the Streamlit multi-page application.
"""

import html as _html
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import torch

from src.ui_components import (
    get_current_study,
    init_page,
    render_medical_disclaimer,
    render_metric_card,
    render_section_break,
    render_state_banner,
)
from src.utils import classifier_model_status, segmenter_model_status

# ── Page Init ────────────────────────────────────────────────
init_page("NeuroVision AI 2.0", "", "Home")

# ── Hero Summary ─────────────────────────────────────────────
st.markdown(
    """
    <div class="nv-hero">
        <div class="nv-hero-pill">NeuroVision AI &middot; Brain MRI Platform</div>
        <h1 class="nv-hero-title">Advanced AI-Powered Brain MRI Analysis</h1>
        <p class="nv-hero-subtitle">
            Intelligent Brain Imaging. Explainable AI. Better Insights.
        </p>
        <p class="nv-hero-desc">
            Explore intelligent brain tumor classification, automated 2D segmentation,
            and explainable AI through an integrated medical imaging research platform.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

# Primary & secondary CTAs
cta1, cta2, _ = st.columns([1.2, 1.2, 2.2])
with cta1:
    if st.button("Start MRI Analysis", type="primary", use_container_width=True):
        st.switch_page("pages/10_Full_Analysis.py")
with cta2:
    if st.button("Explore AI Models", use_container_width=True):
        st.switch_page("pages/2_📊_Model_Info.py")

# ── Engine Status ────────────────────────────────────────────
render_section_break("ENGINE STATUS")
clf_status = classifier_model_status()
seg_status = segmenter_model_status()
device_name = "CUDA" if torch.cuda.is_available() else "CPU"
study = get_current_study()

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_metric_card(
        "Classifier",
        "Online" if clf_status["exists"] else "Offline",
        f"EfficientNet-B0 · {clf_status['size_mb']} MB" if clf_status["exists"] else "Weights missing",
        "var(--c-success)" if clf_status["exists"] else "var(--c-danger)",
    )
with c2:
    render_metric_card(
        "Segmenter",
        "Online" if seg_status["exists"] else "Not available",
        f"U-Net 2D · {seg_status['size_mb']} MB" if seg_status["exists"] else "Weights missing",
        "var(--c-success)" if seg_status["exists"] else "var(--c-warning)",
    )
with c3:
    render_metric_card("Compute Device", device_name, "PyTorch backend", "var(--c-cyan)")
with c4:
    render_metric_card(
        "Active Study",
        "Loaded" if study else "None",
        _html.escape(study.get("filename", "Session memory")) if study else "No scan loaded",
        "var(--c-teal)" if study else "var(--c-muted)",
    )

if not clf_status["exists"] or not seg_status["exists"]:
    render_state_banner(
        "missing_weights",
        "Missing Model Weights",
        "Download v1.0 checkpoints from GitHub Releases into models/ to enable all analysis tools.",
    )

# ── Workspaces ───────────────────────────────────────────────
render_section_break("WORKSPACES")
w1, w2, w3 = st.columns(3)
with w1:
    st.markdown(
        """
        <div class="nv-feature-card">
            <div class="nv-feature-title">Full Analysis Cockpit</div>
            <div class="nv-feature-desc">
                Single-screen MRI viewer with layer toggles, opacity, zoom/pan,
                class probabilities, score rings, reliability radar, and audit reasons.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/10_Full_Analysis.py", label="Open Full Analysis")

with w2:
    st.markdown(
        """
        <div class="nv-feature-card">
            <div class="nv-feature-title">Self-Audit Center</div>
            <div class="nv-feature-desc">
                Step-by-step audit workflow with configurable thresholds, SHA-256 checkpoint
                checks, optional PDF export, and local JSONL experiment history.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/4_Self_Audit_Center.py", label="Open Self-Audit Center")

with w3:
    st.markdown(
        """
        <div class="nv-feature-card">
            <div class="nv-feature-title">Failure Analysis Lab</div>
            <div class="nv-feature-desc">
                Actual U-Net BRISC 2025 evaluation metrics (860 test pairs), Dice distribution,
                failure breakdown, and worst-case inspection.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/8_Failure_Analysis.py", label="Open Failure Analysis")

# ── Actual Model Pipelines ───────────────────────────────────
render_section_break("DATA PIPELINES")
tab_clf, tab_seg = st.tabs(["Classification Pipeline", "Segmentation Pipeline"])


def _flow(*nodes):
    parts = []
    for i, node in enumerate(nodes):
        parts.append(f'<div class="nv-flow-node">{_html.escape(str(node))}</div>')
        if i < len(nodes) - 1:
            parts.append('<div class="nv-flow-arrow">&rarr;</div>')
    return (
        '<div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;padding:12px 0;">'
        + "".join(parts)
        + "</div>"
    )


with tab_clf:
    st.markdown(
        _flow(
            "Input MRI", "CLAHE Enhancement", "Resize 224x224 RGB",
            "EfficientNet-B0", "Softmax", "4-Class Prediction",
        ),
        unsafe_allow_html=True,
    )

with tab_seg:
    # Matches src/preprocessing.py: segmenter receives RAW (non-CLAHE) grayscale
    st.markdown(
        _flow(
            "Input MRI", "Raw Grayscale", "Resize 256x256",
            "U-Net Encoder-Decoder", "Sigmoid", "Binary Tumor Mask",
        ),
        unsafe_allow_html=True,
    )

st.divider()
render_medical_disclaimer()
