"""
pages/10_Full_Analysis.py
One-screen dashboard of the classifier, segmenter and reliability checks.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from src.dashboard import build_dashboard
from src.models.classifier import BrainTumorClassifier
from src.models.segmenter import BrainTumorSegmenter
from src.self_audit.abstention_engine import (
    STATE_ACCEPTED,
    STATE_CONSISTENCY_WARN,
    STATE_LOW_CONF,
    STATE_OOD,
    evaluate_abstention,
    load_abstention_thresholds,
)
from src.self_audit.consistency_engine import evaluate_cross_task_consistency
from src.self_audit.ood_detector import detect_ood_input
from src.ui_components import (
    init_page,
    render_medical_disclaimer,
    render_state_banner,
    render_study_uploader,
)
from src.utils import classifier_model_status, segmenter_model_status

VERDICTS = {
    STATE_ACCEPTED: ("#16865D", "Passed automated checks"),
    STATE_LOW_CONF: ("#D69A32", "Low confidence"),
    STATE_OOD: ("#D9534F", "Unusual input"),
    STATE_CONSISTENCY_WARN: ("#D9534F", "Model outputs disagree"),
}


@st.cache_resource(show_spinner=False)
def get_classifier():
    return BrainTumorClassifier()


@st.cache_resource(show_spinner=False)
def get_segmenter():
    return BrainTumorSegmenter()


def run_audit(study):
    clf = get_classifier()
    clf_res = clf.predict_with_logits(study["classifier_tensor"])
    feats = clf.extract_features(study["classifier_tensor"]).numpy()
    study["classification"] = clf_res

    mask, prob_map = study.get("segmentation_mask"), study.get("prob_map")
    if segmenter_model_status()["exists"] and (mask is None or prob_map is None):
        try:
            mask, prob_map = get_segmenter().segment_with_probs(study["segmenter_tensor"])
            study["segmentation_mask"], study["prob_map"] = mask, prob_map
        except Exception as exc:
            st.warning(f"Segmentation skipped due to error: {exc}")
            mask, prob_map = None, None

    ood = detect_ood_input(study["display_image"], feature_vector=feats)
    con = (evaluate_cross_task_consistency(clf_res, mask, prob_map=prob_map)
           if mask is not None else None)
    cfg = load_abstention_thresholds()
    dec = evaluate_abstention(
        probabilities=[clf_res["probabilities"][k] for k in clf.classes],
        logits=clf_res.get("logits"),
        validation_temperature=None,
        consistency_status=con.status if con else None,
        ood_flagged=ood.is_ood_flagged,
        mask_is_empty=(not np.any(mask > 0)) if mask is not None else None,
        thresholds=cfg,
    )
    return {"hash": study["hash"], "cfg": cfg, "clf_res": clf_res,
            "ood": ood, "consistency": con, "decision": dec}


init_page("Full Analysis — NeuroVision AI 2.1", "", "Full Analysis")

study = render_study_uploader("full_analysis")
if not study:
    render_state_banner(
        "no_scan",
        "No Scan Loaded",
        "Upload a valid brain MRI scan (PNG, JPEG, BMP — max 10 MB, 4096×4096 px) or load the built-in sample MRI.",
    )
    render_medical_disclaimer()
    st.stop()

if not classifier_model_status()["exists"]:
    render_state_banner(
        "missing_weights",
        "Classifier Weights Missing",
        "Place classifier_efficientnet.pth inside models/ to run Full Analysis.",
    )
    render_medical_disclaimer()
    st.stop()

# Reuse the Self-Audit result for this scan, otherwise run it now
audit = st.session_state.get("nv_last_audit")
if not audit or audit.get("hash") != study["hash"]:
    with st.spinner("Analyzing scan…"):
        try:
            audit = run_audit(study)
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")
            st.stop()
    st.session_state["nv_last_audit"] = audit

dec, clf_res, ood = audit["decision"], audit["clf_res"], audit["ood"]
color, headline = VERDICTS.get(dec.state, ("#F0B44C", "Needs review"))

components.html(
    build_dashboard(
        filename=study.get("filename", ""),
        image=study["display_image"],
        clahe=study.get("display_clahe"),
        mask=study.get("segmentation_mask"),
        prob_map=study.get("prob_map"),
        gradcam=study.get("gradcam_overlay"),
        probabilities=clf_res["probabilities"],
        predicted=clf_res["class"],
        confidence=float(dec.effective_confidence),
        margin=float(dec.probability_margin),
        entropy=float(dec.normalized_entropy),
        calibrated=dec.is_calibrated,
        headline=headline,
        state_color=color,
        reasons=dec.reasons,
        ood_flags=ood.flags if ood.is_ood_flagged else (),
    ),
    height=880,
    scrolling=False,
)
