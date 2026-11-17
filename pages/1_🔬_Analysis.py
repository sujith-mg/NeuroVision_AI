"""
pages/1_🔬_Analysis.py
Comprehensive MRI Analysis Workspace for NeuroVision AI:
- Preprocessing & CLAHE Comparison
- EfficientNet-B0 4-Class Classification
- U-Net 2D Pixel-Level Segmentation
- Grad-CAM Explainability
- Complete Study Report & Data Export
"""

import sys
import html as _html
from pathlib import Path
import json

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import numpy as np
import cv2
import torch
from io import BytesIO
from PIL import Image

from src.ui_components import (
    init_page,
    render_page_header,
    render_study_uploader,
    render_not_trained_panel,
    render_medical_disclaimer,
    render_metric_card,
    render_animated_confidence_bar,
    get_current_study,
)
from src.utils import (
    classifier_model_status,
    segmenter_model_status,
    get_class_color,
    get_class_emoji,
)
from src.models.classifier import (
    BrainTumorClassifier,
    CLASSES,
    DEFAULT_WEIGHTS_PATH as CLF_WEIGHTS_PATH,
    build_efficientnet_b0,
)
from src.models.segmenter import (
    BrainTumorSegmenter,
    DEFAULT_WEIGHTS_PATH as SEG_WEIGHTS_PATH,
)
from src.models.gradcam import is_gradcam_available, GradCAMGenerator
from src.visualization import (
    make_probability_chart,
    mask_to_rgb,
    overlay_mask_on_image,
)

init_page("Analysis — NeuroVision AI", "", "Analysis")

render_page_header(
    "MRI Analysis Suite",
    "Multimodal Research Pipeline | AI-assisted multi-stage evaluation: Classification, 2D Segmentation & Grad-CAM Explainability",
)

# ── Step 1: Study Intake ──────────────────────────────────────
study = render_study_uploader("analysis_ws")

if not study:
    st.markdown("""
    <div class="nv-upload-zone">
        <div style="font-size:2.8rem; margin-bottom:0.75rem; filter:drop-shadow(0 4px 16px rgba(10,132,255,0.35));">🔬</div>
        <div style="font-size:1.3rem; font-weight:700; letter-spacing:-0.025em; color:#FFFFFF; margin-bottom:0.35rem;">
            No Active Brain MRI Study Loaded
        </div>
        <div style="font-size:0.92rem; color:var(--text-secondary); max-width:500px; margin:0 auto 1.25rem; line-height:1.55;">
            Upload an axial brain scan or click below to load the built-in clinical benchmark scan.
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()
    render_medical_disclaimer()
    st.stop()

# ── Preprocessing & Intake Comparison ─────────────────────────
with st.expander("🖼️ Input MRI & Preprocessing Review", expanded=True):
    col_orig, col_clahe, col_meta = st.columns([1, 1, 1])
    with col_orig:
        st.markdown('<div class="nv-image-panel">', unsafe_allow_html=True)
        st.image(study["display_image"], use_container_width=True)
        st.markdown('<div class="nv-img-caption">Original Patient MRI</div></div>', unsafe_allow_html=True)

    with col_clahe:
        st.markdown('<div class="nv-image-panel">', unsafe_allow_html=True)
        st.image(study["display_clahe"], use_container_width=True)
        st.markdown('<div class="nv-img-caption">CLAHE Enhanced (Local Contrast)</div></div>', unsafe_allow_html=True)

    with col_meta:
        st.markdown("""
        <div class="nv-card" style="height:100%;">
            <div class="nv-card-header">Scan Metadata</div>
            <div style="font-size:0.86rem; line-height:1.9; color:var(--text-secondary);">
                <b>Scan Source:</b> <code style="padding:2px 6px;">{}</code><br>
                <b>Spatial Resolution:</b> {}×{} px<br>
                <b>Classifier Input:</b> 224×224×3 (ImageNet norm)<br>
                <b>Segmenter Input:</b> 256×256×1 (Normalized [0,1])<br>
                <b>Session Hash:</b> <code>{}...</code>
            </div>
        </div>
        """.format(
            study.get("filename", "Unknown"),
            study["original_size"][0], study["original_size"][1],
            study.get("hash", "")[:12]
        ), unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Pipeline Workspaces ───────────────────────────────────────
tab_clf, tab_seg, tab_xai, tab_rep = st.tabs([
    "🔬 Classification",
    "🧠 Segmentation",
    "✨ Explainability (Grad-CAM)",
    "📊 Summary & Export"
])

# ══════════════════════════════════════════════════════════════
# TAB 1: CLASSIFICATION
# ══════════════════════════════════════════════════════════════
with tab_clf:
    st.markdown('<div class="nv-card-header">EfficientNet-B0 Transfer Learning Classification</div>', unsafe_allow_html=True)
    clf_status = classifier_model_status()

    if not clf_status["exists"]:
        render_not_trained_panel(
            "EfficientNet-B0 Classifier",
            "models/classifier_efficientnet.pth",
            "py -3 train_classifier.py --epochs 30",
            "dataset/Training/{glioma, meningioma, pituitary, notumor}"
        )
    else:
        # Run inference if not cached
        if study.get("classification") is None:
            with st.spinner("Executing EfficientNet-B0 inference…"):
                try:
                    clf = BrainTumorClassifier()
                    clf_res = clf.predict(study["classifier_tensor"])
                    study["classification"] = clf_res
                    st.session_state["nv_study"]["classification"] = clf_res
                except Exception as exc:
                    st.error(f"Classification inference error: {exc}")
                    clf_res = None
        else:
            clf_res = study["classification"]

        if clf_res:
            pred_class = clf_res["class"]
            confidence = clf_res["confidence"]
            probs      = clf_res["probabilities"]
            color      = get_class_color(pred_class)
            emoji      = get_class_emoji(pred_class)

            col_pred, col_chart = st.columns([1, 1.2])

            with col_pred:
                st.markdown(f"""
                <div class="nv-result-card" style="border-left-color:{color};">
                    <div style="font-size:0.75rem; text-transform:uppercase; letter-spacing:0.08em; color:var(--text-muted);">
                        Primary Model Inference
                    </div>
                    <div class="nv-result-class" style="color:{color}; margin-top:0.25rem;">
                        {emoji} {pred_class}
                    </div>
                    <div style="font-size:0.88rem; color:var(--text-secondary); margin-bottom:1rem;">
                        Predicted with transfer learning weights trained on 4 balanced classes.
                    </div>
                    <div style="font-size:0.75rem; text-transform:uppercase; letter-spacing:0.08em; color:var(--text-muted); margin-bottom:0.2rem;">
                        Model Confidence
                    </div>
                </div>
                """, unsafe_allow_html=True)

                render_animated_confidence_bar(confidence, color)

                with st.expander("Detailed Probability Distribution"):
                    for c_name, c_prob in probs.items():
                        st.markdown(f"**{c_name}:** `{c_prob*100:.2f}%`")

            with col_chart:
                st.plotly_chart(make_probability_chart(probs), use_container_width=True)


# ══════════════════════════════════════════════════════════════
# TAB 2: SEGMENTATION
# ══════════════════════════════════════════════════════════════
with tab_seg:
    st.markdown('<div class="nv-card-header">U-Net 2D Pixel-Level Tumor Boundary Segmentation</div>', unsafe_allow_html=True)
    seg_status = segmenter_model_status()

    if not seg_status["exists"]:
        render_not_trained_panel(
            "U-Net 2D Segmenter",
            "models/segmenter_unet_10epoch_best.pth",
            "py -3 train_segmenter.py --epochs 50 --batch-size 8",
            "segmentation_dataset/{images, masks} (BRISC benchmark: 3,933 train / 860 test)"
        )
    else:
        if study.get("prob_map") is None:
            with st.spinner("Generating 2D pixel probability map with U-Net…"):
                try:
                    segmenter = BrainTumorSegmenter()
                    _, prob_map = segmenter.segment_with_probs(study["segmenter_tensor"])
                    study["prob_map"] = prob_map
                    st.session_state["nv_study"]["prob_map"] = prob_map
                except Exception as exc:
                    st.error(f"Segmentation inference error: {exc}")
                    prob_map = None
        else:
            prob_map = study["prob_map"]

        if prob_map is not None:
            ctrl1, ctrl2 = st.columns(2)
            with ctrl1:
                threshold = st.slider(
                    "Cutoff Threshold", 0.10, 0.90, 0.50, 0.05,
                    key="seg_thresh_slider",
                    help="Sigmoid probability threshold for binary mask classification",
                )
            with ctrl2:
                opacity = st.slider(
                    "Overlay Alpha", 0.10, 1.00, 0.45, 0.05,
                    key="seg_alpha_slider",
                    help="Blending opacity for tumor delineation mask on MRI",
                )

            mask = (prob_map >= threshold).astype(np.uint8) * 255
            study["segmentation_mask"] = mask
            st.session_state["nv_study"]["segmentation_mask"] = mask

            # 256x256 grayscale base
            gray_256 = cv2.resize(cv2.cvtColor(study["display_clahe"], cv2.COLOR_RGB2GRAY), (256, 256))
            base_rgb = cv2.cvtColor(gray_256, cv2.COLOR_GRAY2RGB)
            mask_rgb = mask_to_rgb(mask)
            overlay  = overlay_mask_on_image(base_rgb, mask, alpha=opacity)

            sc1, sc2, sc3 = st.columns(3)
            with sc1:
                st.markdown('<div class="nv-image-panel">', unsafe_allow_html=True)
                st.image(base_rgb, use_container_width=True)
                st.markdown('<div class="nv-img-caption">Grayscale Input (256×256)</div></div>', unsafe_allow_html=True)
            with sc2:
                st.markdown('<div class="nv-image-panel">', unsafe_allow_html=True)
                st.image(mask_rgb, use_container_width=True)
                st.markdown('<div class="nv-img-caption">Binary Tumor Mask</div></div>', unsafe_allow_html=True)
            with sc3:
                st.markdown('<div class="nv-image-panel">', unsafe_allow_html=True)
                st.image(overlay, use_container_width=True)
                st.markdown('<div class="nv-img-caption">MRI + Mask Overlay</div></div>', unsafe_allow_html=True)

            tumor_px = int(np.sum(mask > 0))
            coverage = (tumor_px / (256 * 256)) * 100

            st.markdown("<br>", unsafe_allow_html=True)
            sm1, sm2, sm3, sm4 = st.columns(4)
            with sm1:
                render_metric_card("Tumor Pixels", f"{tumor_px:,}", "positive pixels", "var(--primary)", stagger=1)
            with sm2:
                render_metric_card("Slice Coverage", f"{coverage:.2f}%", "of 2D MRI slice", "var(--primary)", stagger=2)
            with sm3:
                render_metric_card("Slice Resolution", "256 × 256", "2D pixel grid", "var(--text-muted)", stagger=3)
            with sm4:
                render_metric_card("Active Cutoff", f"{threshold:.2f}", "probability boundary", "var(--text-muted)", stagger=4)


# ══════════════════════════════════════════════════════════════
# TAB 3: EXPLAINABILITY (GRAD-CAM)
# ══════════════════════════════════════════════════════════════
with tab_xai:
    st.markdown('<div class="nv-card-header">Gradient-Weighted Class Activation Mapping (Grad-CAM)</div>', unsafe_allow_html=True)
    clf_status = classifier_model_status()

    if not clf_status["exists"]:
        st.warning("Classifier weights must be present to compute feature activation maps.")
    elif not is_gradcam_available():
        st.error("The `pytorch-grad-cam` package is not available. Please install it with `pip install grad-cam`.")
    else:
        if study.get("classification") is None:
            with st.spinner("Computing initial classification…"):
                clf = BrainTumorClassifier()
                study["classification"] = clf.predict(study["classifier_tensor"])
                st.session_state["nv_study"]["classification"] = study["classification"]

        pred_class = study["classification"]["class"]

        xc1, xc2 = st.columns([2, 1])
        with xc1:
            target_class = st.selectbox(
                "Target Class for Attention Analysis",
                CLASSES,
                index=CLASSES.index(pred_class),
                key="cam_target_class_select",
                help="Select which class the visual explanation should target."
            )
        with xc2:
            st.markdown("<br>", unsafe_allow_html=True)
            run_cam = st.button("⚡ Generate Heatmap", type="primary", use_container_width=True, key="btn_run_cam")

        if run_cam or study.get("gradcam_heatmap") is not None:
            if run_cam:
                with st.spinner("Computing gradients from EfficientNet-B0 features[-1]…"):
                    try:
                        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                        cam_model = build_efficientnet_b0(len(CLASSES))
                        st_dict = torch.load(CLF_WEIGHTS_PATH, map_location=device, weights_only=True)
                        if isinstance(st_dict, dict) and "model_state_dict" in st_dict:
                            st_dict = st_dict["model_state_dict"]
                        cam_model.load_state_dict(st_dict)
                        cam_model.eval()
                        cam_model.to(device)

                        gen = GradCAMGenerator(cam_model, device)
                        t_idx = CLASSES.index(target_class)
                        hm, ov = gen.generate(study["classifier_tensor"], study["display_clahe"], t_idx)

                        study["gradcam_heatmap"] = hm
                        study["gradcam_overlay"] = ov
                        study["gradcam_target"] = target_class
                        st.session_state["nv_study"]["gradcam_heatmap"] = hm
                        st.session_state["nv_study"]["gradcam_overlay"] = ov
                        st.session_state["nv_study"]["gradcam_target"] = target_class
                    except Exception as exc:
                        st.error(f"Grad-CAM generation error: {exc}")

            if study.get("gradcam_heatmap") is not None:
                gc1, gc2, gc3 = st.columns(3)
                with gc1:
                    st.markdown('<div class="nv-image-panel">', unsafe_allow_html=True)
                    st.image(study["display_clahe"], use_container_width=True)
                    st.markdown('<div class="nv-img-caption">Preprocessed Input</div></div>', unsafe_allow_html=True)
                with gc2:
                    st.markdown('<div class="nv-image-panel">', unsafe_allow_html=True)
                    st.image(study["gradcam_heatmap"], use_container_width=True)
                    # SEC-02: gradcam_target is a model class name — escape defensively
                    _gc_target = _html.escape(str(study.get("gradcam_target", target_class)))
                    st.markdown(f'<div class="nv-img-caption">Grad-CAM Heatmap ({_gc_target})</div></div>', unsafe_allow_html=True)
                with gc3:
                    st.markdown('<div class="nv-image-panel">', unsafe_allow_html=True)
                    st.image(study["gradcam_overlay"], use_container_width=True)
                    st.markdown('<div class="nv-img-caption">Blended Attention Overlay</div></div>', unsafe_allow_html=True)

                st.markdown("""
                <div class="nv-disclaimer" style="margin-top:1rem;">
                    <b>Radiological Interpretation Note:</b>
                    Warm spectrum regions (red/yellow) indicate maximum convolutional gradient response for the selected class. Cool spectrum regions (deep blue) reflect negligible contribution to the prediction.
                </div>
                """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# TAB 4: SUMMARY & EXPORT
# ══════════════════════════════════════════════════════════════
with tab_rep:
    st.markdown('<div class="nv-card-header">Clinical Study Summary &amp; Report Generation</div>', unsafe_allow_html=True)

    summary_data = {
        "study_metadata": {
            "filename": study.get("filename", "Unknown"),
            "dimensions": f"{study['original_size'][0]}x{study['original_size'][1]}",
            "study_hash": study.get("hash", "")[:16],
            "application": "NeuroVision AI Academic Research Prototype",
        },
        "classification": study.get("classification"),
        "segmentation_status": "Weights available" if segmenter_model_status()["exists"] else "Weights not trained (models/segmenter_unet_10epoch_best.pth missing)",
        "gradcam_status": "Generated" if study.get("gradcam_heatmap") is not None else "Not run",
        "regulatory_disclaimer": "FOR RESEARCH AND EDUCATIONAL EVALUATION ONLY. NOT FOR MEDICAL DIAGNOSIS."
    }

    st.json(summary_data)

    st.markdown("<br>", unsafe_allow_html=True)
    rep_c1, rep_c2 = st.columns(2)

    with rep_c1:
        json_str = json.dumps(summary_data, indent=2, default=float)
        st.download_button(
            "📥 Download Study Summary JSON",
            data=json_str,
            file_name=f"neurovision_report_{study.get('hash', 'study')[:8]}.json",
            mime="application/json",
            use_container_width=True,
        )

    with rep_c2:
        buf = BytesIO()
        Image.fromarray(study["display_clahe"]).save(buf, format="PNG")
        st.download_button(
            "📥 Download Enhanced MRI (PNG)",
            data=buf.getvalue(),
            file_name=f"clahe_{study.get('filename', 'mri.png')}",
            mime="image/png",
            use_container_width=True,
        )

st.divider()
render_medical_disclaimer()
