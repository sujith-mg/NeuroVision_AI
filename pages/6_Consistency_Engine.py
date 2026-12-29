"""
pages/6_Consistency_Engine.py
NeuroVision AI 2.1 — Heuristic Cross-Task Consistency Engine.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import streamlit as st

from src.models.classifier import BrainTumorClassifier
from src.models.segmenter import BrainTumorSegmenter
from src.self_audit.consistency_engine import (
    ConsistencyThresholds,
    evaluate_cross_task_consistency,
)
from src.ui_components import (
    init_page,
    render_medical_disclaimer,
    render_metric_card,
    render_page_header,
    render_section_break,
    render_study_uploader,
)
from src.utils import classifier_model_status, segmenter_model_status
from src.visualization import make_probability_chart, mask_to_rgb

init_page("Consistency Engine — NeuroVision AI 2.1", "", "Consistency Engine")

render_page_header(
    "Cross-Task Consistency Engine",
    "Heuristic comparison between EfficientNet-B0 classification probabilities and U-Net 2D segmentation area.",
)

st.info(
    "**Important:** These checks are **heuristic signals**, not proven medical contradictions. "
    "EfficientNet-B0 and U-Net were trained on separate datasets. An empty segmentation mask does **NOT** prove a Healthy Brain."
)

study = render_study_uploader("consistency_engine")
if not study:
    st.info("Upload a brain MRI scan or load the built-in sample MRI.")
    render_medical_disclaimer()
    st.stop()

if not classifier_model_status()["exists"] or not segmenter_model_status()["exists"]:
    st.warning("Both classifier and segmenter weights must be present in `models/` to run cross-task consistency.")
    render_medical_disclaimer()
    st.stop()

with st.expander("Heuristic Thresholds", expanded=False):
    tc1, tc2, tc3 = st.columns(3)
    with tc1:
        min_area = st.slider("Min Tumor Area (%)", 0.05, 5.0, 0.25, 0.05)
    with tc2:
        unexp_area = st.slider("Unexpected Healthy Mask Area (%)", 0.10, 10.0, 0.50, 0.10)
    with tc3:
        low_conf = st.slider("Low Confidence Flag Threshold", 0.30, 0.90, 0.55, 0.05)

with st.spinner("Computing classification and segmentation outputs…"):
    if study.get("classification") is None:
        study["classification"] = BrainTumorClassifier().predict(study["classifier_tensor"])
        st.session_state["nv_study"]["classification"] = study["classification"]
    if study.get("prob_map") is None or study.get("segmentation_mask") is None:
        m, pm = BrainTumorSegmenter().segment_with_probs(study["segmenter_tensor"])
        study["segmentation_mask"] = m
        study["prob_map"] = pm
        st.session_state["nv_study"]["segmentation_mask"] = m
        st.session_state["nv_study"]["prob_map"] = pm

report = evaluate_cross_task_consistency(
    study["classification"],
    study["segmentation_mask"],
    prob_map=study["prob_map"],
    thresholds=ConsistencyThresholds(
        min_tumor_area_pct=min_area,
        unexpected_mask_area_pct=unexp_area,
        low_conf_threshold=low_conf,
    ),
)

render_section_break("HEURISTIC CONSISTENCY REPORT")
m1, m2 = st.columns(2)
with m1:
    render_metric_card("Heuristic Status", report.status, "is_heuristic = True")
with m2:
    render_metric_card("Predicted Class", report.predicted_class, f"{report.predicted_confidence*100:.1f}%")
m3, m4 = st.columns(2)
with m3:
    render_metric_card("Tumor Prob Sum", f"{report.tumor_probability_sum*100:.1f}%", "Glioma+Men+Pit")
with m4:
    render_metric_card("Mask Area", f"{report.mask_area_pct:.2f}%", f"{report.mask_area_px:,} px")

col_c, col_m = st.columns([1.2, 1])
with col_c:
    st.plotly_chart(make_probability_chart(study["classification"]["probabilities"]), use_container_width=True)
with col_m:
    st.image(mask_to_rgb(study["segmentation_mask"]), caption="U-Net Predicted Mask (256×256)", use_container_width=True)

if report.flags:
    st.warning("Triggered heuristic flags: " + ", ".join(f"`{f}`" for f in report.flags))
else:
    st.success("No heuristic consistency warnings triggered for the active thresholds.")

for note in report.notes:
    st.markdown(f"- {note}")

st.divider()
render_medical_disclaimer()
