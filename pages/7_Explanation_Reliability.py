"""
pages/7_Explanation_Reliability.py
NeuroVision AI 2.1 — Grad-CAM Explanation Reliability Tester.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import streamlit as st
from PIL import Image

from src.models.classifier import BrainTumorClassifier, CLASSES
from src.models.gradcam import GradCAMGenerator, is_gradcam_available
from src.preprocessing import preprocess_mri
from src.self_audit.explanation_tester import compare_cam_maps
from src.self_audit.stress_simulator import SUPPORTED_TRANSFORMATIONS, apply_perturbation
from src.ui_components import (
    init_page,
    render_medical_disclaimer,
    render_metric_card,
    render_page_header,
    render_section_break,
    render_study_uploader,
)
from src.utils import classifier_model_status

init_page("Explanation Reliability — NeuroVision AI 2.1", "", "Explanation Reliability")

render_page_header(
    "Explanation Reliability Tester",
    "Quantify Grad-CAM stability under controlled perturbations. Similarity measures gradient stability only — NOT medical correctness.",
)

study = render_study_uploader("xai_reliability")
if not study:
    st.info("Upload a brain MRI scan or load the built-in sample MRI.")
    render_medical_disclaimer()
    st.stop()

if not classifier_model_status()["exists"]:
    st.warning("Classifier weights missing (`models/classifier_efficientnet.pth`).")
    render_medical_disclaimer()
    st.stop()
if not is_gradcam_available():
    st.error("`pytorch-grad-cam` is not installed.")
    st.stop()

c1, c2 = st.columns(2)
with c1:
    target_class = st.selectbox("Target Class", CLASSES, index=0)
with c2:
    transform = st.selectbox("Perturbation", list(SUPPORTED_TRANSFORMATIONS), index=0)
c3, c4 = st.columns(2)
with c3:
    intensity = st.slider("Intensity", 1.0, 30.0, 10.0, 1.0)
with c4:
    seed = int(st.number_input("Seed", min_value=0, max_value=999999, value=42, step=1))

if st.button("Compare Original vs. Perturbed Grad-CAM", type="primary", use_container_width=True):
    with st.spinner("Generating baseline and perturbed Grad-CAM maps…"):
        clf = BrainTumorClassifier()
        model = clf.get_model()
        gen = GradCAMGenerator(model, clf.device)
        t_idx = CLASSES.index(target_class)

        base_hm, base_ov, base_raw = gen.generate_with_raw(
            study["classifier_tensor"], study["display_clahe"], t_idx
        )

        pert = apply_perturbation(study["display_image"], transform, intensity, seed=seed)
        pert_prep = preprocess_mri(Image.fromarray(pert.image), apply_clahe_enhancement=True)
        pert_hm, pert_ov, pert_raw = gen.generate_with_raw(
            pert_prep.classifier_tensor, pert_prep.display_clahe, t_idx
        )

        audit = compare_cam_maps(base_raw, pert_raw)

    render_section_break("GRAD-CAM STABILITY METRICS (NOT SEGMENTATION ACCURACY)")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_metric_card("Cosine Similarity", f"{audit.cosine_similarity:.4f}" if audit.cosine_similarity is not None else "N/A", "[-1, 1]")
    with m2:
        render_metric_card("Pearson r", f"{audit.pearson_correlation:.4f}" if audit.pearson_correlation is not None else "N/A", "linear")
    with m3:
        render_metric_card("Spearman ρ", f"{audit.spearman_correlation:.4f}" if audit.spearman_correlation is not None else "N/A", "rank")
    with m4:
        render_metric_card("Mean Abs Diff", f"{audit.mean_abs_diff:.4f}" if audit.mean_abs_diff is not None else "N/A", "lower = closer")

    if audit.cam_is_constant:
        st.warning("At least one CAM map is constant; correlation metrics are safely reported as N/A.")
    for note in audit.notes:
        st.caption(note)

    col_a, col_b = st.columns(2)
    with col_a:
        st.image(base_ov, caption=f"Original Grad-CAM Overlay ({target_class})", use_container_width=True)
        st.image(base_hm, caption="Original Heatmap", use_container_width=True)
    with col_b:
        st.image(pert_ov, caption=f"Perturbed Overlay ({transform}, intensity={pert.intensity})", use_container_width=True)
        st.image(pert_hm, caption="Perturbed Heatmap", use_container_width=True)

    st.caption(audit.disclaimer)

st.divider()
render_medical_disclaimer()
