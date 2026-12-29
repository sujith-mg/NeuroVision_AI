"""
pages/5_Stress_Simulator.py
NeuroVision AI 2.0 — Controlled MRI Stress Simulator.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from src.models.classifier import BrainTumorClassifier
from src.models.segmenter import BrainTumorSegmenter
from src.preprocessing import preprocess_mri
from src.self_audit.stress_simulator import (
    STRESS_PRESETS,
    SUPPORTED_TRANSFORMATIONS,
    apply_perturbation,
    generate_stress_suite,
    summarize_classification_stability,
    summarize_segmentation_stability,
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

init_page("Stress Simulator — NeuroVision AI 2.0", "", "Stress Simulator")

render_page_header(
    "MRI Stress Simulator",
    "Test prediction stability under deterministic, non-destructive perturbations. The original uploaded image is never modified.",
)

study = render_study_uploader("stress_sim")
if not study:
    st.info("Upload a brain MRI scan or load the built-in sample MRI to run stress testing.")
    render_medical_disclaimer()
    st.stop()

clf_status = classifier_model_status()
seg_status = segmenter_model_status()

c1, c2, c3 = st.columns([1.35, 1.0, 0.85])
with c1:
    transform = st.selectbox("Transformation", list(SUPPORTED_TRANSFORMATIONS), index=0)
with c2:
    default_map = {
        "gaussian_noise": (0.0, 40.0, 15.0, 1.0),
        "gaussian_blur": (1.0, 11.0, 5.0, 2.0),
        "motion_blur": (1.0, 15.0, 5.0, 2.0),
        "brightness": (-60.0, 60.0, 25.0, 5.0),
        "contrast": (0.5, 1.6, 1.25, 0.05),
        "rotation": (-20.0, 20.0, 10.0, 1.0),
        "jpeg_degradation": (10.0, 95.0, 35.0, 5.0),
        "resolution_degradation": (0.2, 1.0, 0.5, 0.05),
    }
    lo, hi, val, step = default_map[transform]
    intensity = st.slider("Intensity / Parameter", lo, hi, val, step)
with c3:
    seed = int(st.number_input("Deterministic Seed", min_value=0, max_value=999999, value=42, step=1))

pert = apply_perturbation(study["display_image"], transform, intensity, seed=seed)

col_orig, col_pert = st.columns(2)
with col_orig:
    st.image(study["display_image"], caption="Original MRI (Unmodified)", use_container_width=True)
with col_pert:
    st.image(
        pert.image,
        caption=f"Perturbed ({transform}, intensity={pert.intensity}, seed={pert.seed})",
        use_container_width=True,
    )

if st.button("Evaluate Robustness on Perturbed MRI", type="primary", use_container_width=True):
    if not clf_status["exists"]:
        st.warning("Classifier weights missing; cannot run classification stability test.")
        st.stop()

    with st.spinner("Running original vs. perturbed inference…"):
        pert_prep = preprocess_mri(Image.fromarray(pert.image), apply_clahe_enhancement=True)
        clf = BrainTumorClassifier()
        base_clf = clf.predict(study["classifier_tensor"])
        pert_clf = clf.predict(pert_prep.classifier_tensor)
        clf_stab = summarize_classification_stability(base_clf, [pert_clf])

        seg_stab = None
        base_mask = None
        pert_mask = None
        if seg_status["exists"]:
            seg = BrainTumorSegmenter()
            base_mask = seg.segment(study["segmenter_tensor"])
            pert_mask = seg.segment(pert_prep.segmenter_tensor)
            seg_stab = summarize_segmentation_stability(base_mask, [pert_mask])

    render_section_break("MEASURED STABILITY RESULTS")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_metric_card("Original Class", base_clf["class"], f"{base_clf['confidence']*100:.1f}%")
    with m2:
        render_metric_card("Perturbed Class", pert_clf["class"], f"{pert_clf['confidence']*100:.1f}%")
    with m3:
        render_metric_card("Prediction Flip?", "YES" if clf_stab["flips"] > 0 else "No", f"Flip rate: {clf_stab['flip_rate']:.2f}")
    with m4:
        render_metric_card("Confidence Drop", f"{clf_stab['mean_confidence_drop']*100:+.2f} pp", "orig − perturbed")

    classes = list(base_clf["probabilities"].keys())
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Original", x=classes, y=[base_clf["probabilities"][c] * 100 for c in classes]))
    fig.add_trace(go.Bar(name="Perturbed", x=classes, y=[pert_clf["probabilities"][c] * 100 for c in classes]))
    fig.update_layout(
        barmode="group",
        yaxis_title="Probability (%)",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#172B3A"),
        legend=dict(font=dict(color="#172B3A", size=12), bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(tickfont=dict(color="#172B3A")),
        yaxis=dict(tickfont=dict(color="#64748B"), title=dict(font=dict(color="#64748B")), gridcolor="#E5ECEB"),
        colorway=["#087F8C", "#142C3E"],
        height=300,
    )
    st.plotly_chart(fig, use_container_width=True)

    if seg_stab is not None:
        st.markdown("**Segmentation Stability (Mask-to-Baseline, NOT Ground-Truth Accuracy)**")
        s1, s2, s3 = st.columns(3)
        with s1:
            d_txt = f"{seg_stab['mean_stability_dice']:.4f}" if seg_stab["mean_stability_dice"] is not None else "N/A (both empty)"
            render_metric_card("Stability Dice", d_txt, "orig vs perturbed")
        with s2:
            i_txt = f"{seg_stab['mean_stability_iou']:.4f}" if seg_stab["mean_stability_iou"] is not None else "N/A (both empty)"
            render_metric_card("Stability IoU", i_txt, "orig vs perturbed")
        with s3:
            render_metric_card("Area Delta", f"{seg_stab['area_delta_px_per_test'][0]:+,} px", f"base: {seg_stab['baseline_area_px']:,} px")

        sm1, sm2 = st.columns(2)
        with sm1:
            st.image((base_mask > 0).astype(np.uint8) * 255, caption="Original Mask", use_container_width=True)
        with sm2:
            st.image((pert_mask > 0).astype(np.uint8) * 255, caption="Perturbed Mask", use_container_width=True)

render_section_break("FULL PRESET STRESS SUITE (MULTI-LEVEL)")
p_col1, p_col2 = st.columns([1.2, 1])
with p_col1:
    preset_name = st.selectbox("Suite Preset", list(STRESS_PRESETS.keys()), index=0, key="stress_preset_sel")
with p_col2:
    suite_seed = int(st.number_input("Suite Seed", min_value=0, max_value=999999, value=42, step=1, key="stress_suite_seed"))

if st.button("Run Full Preset Stress Suite", use_container_width=True):
    if not clf_status["exists"]:
        st.warning("Classifier weights missing.")
        st.stop()
    with st.spinner(f"Running '{preset_name}' stress suite across all 6 transformations…"):
        suite = generate_stress_suite(study["display_image"], preset=preset_name, seed=suite_seed)
        clf = BrainTumorClassifier()
        base_clf = clf.predict(study["classifier_tensor"])
        seg = BrainTumorSegmenter() if seg_status["exists"] else None
        base_mask = seg.segment(study["segmenter_tensor"]) if seg else None

        pert_clfs = []
        pert_masks = []
        rows = []
        for item in suite:
            pp = preprocess_mri(Image.fromarray(item.image), apply_clahe_enhancement=True)
            pc = clf.predict(pp.classifier_tensor)
            pert_clfs.append(pc)
            sd_val = None
            si_val = None
            if seg is not None and base_mask is not None:
                pm = seg.segment(pp.segmenter_tensor)
                pert_masks.append(pm)
                ss = summarize_segmentation_stability(base_mask, [pm])
                sd_val = ss["mean_stability_dice"]
                si_val = ss["mean_stability_iou"]
            rows.append({
                "Transformation": item.transformation,
                "Intensity": item.intensity,
                "Seed": item.seed,
                "Predicted Class": pc["class"],
                "Confidence (%)": round(pc["confidence"] * 100, 2),
                "Flip": pc["class"] != base_clf["class"],
                "Seg Stability Dice": round(sd_val, 4) if sd_val is not None else None,
                "Seg Stability IoU": round(si_val, 4) if si_val is not None else None,
            })

        c_sum = summarize_classification_stability(base_clf, pert_clfs)
        st.caption("Stability measures consistency against the baseline prediction — NOT ground-truth accuracy.")
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_metric_card("Agreement Rate", f"{c_sum['agreement_rate']*100:.1f}%", f"{c_sum['num_tests']} tests")
        with k2:
            render_metric_card("Flip Rate", f"{c_sum['flip_rate']*100:.1f}%", f"{c_sum['flips']} flips")
        with k3:
            render_metric_card("Mean Conf Drop", f"{c_sum['mean_confidence_drop']*100:+.2f} pp", "orig - pert")
        with k4:
            render_metric_card("Max Conf Drop", f"{c_sum['max_confidence_drop']*100:+.2f} pp", "worst case")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

st.divider()
render_medical_disclaimer()
