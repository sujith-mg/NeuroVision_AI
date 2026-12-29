"""
pages/4_Self_Audit_Center.py
NeuroVision AI 2.1 — Unified Self-Audit Center.
"""

import html as _html
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import streamlit as st
from PIL import Image

from src.mlops.experiment_tracker import append_experiment, load_experiments
from src.mlops.model_registry import get_registry_summary
from src.models.classifier import BrainTumorClassifier
from src.models.segmenter import BrainTumorSegmenter
from src.reporting.pdf_generator import (
    ReportLabUnavailableError,
    generate_audit_pdf,
    is_reportlab_available,
)
from src.self_audit.abstention_engine import (
    STATE_ACCEPTED,
    STATE_CONSISTENCY_WARN,
    STATE_LOW_CONF,
    STATE_OOD,
    AbstentionThresholds,
    evaluate_abstention,
    load_abstention_thresholds,
)
from src.self_audit.consistency_engine import evaluate_cross_task_consistency
from src.self_audit.ood_detector import detect_ood_input
from src.ui_components import (
    init_page,
    render_medical_disclaimer,
    render_metric_card,
    render_page_header,
    render_section_break,
    render_study_uploader,
)
from src.utils import classifier_model_status, segmenter_model_status

# state -> (colour, plain-language headline, what to do next)
VERDICTS = {
    STATE_ACCEPTED: ("var(--c-success)", "Passed automated checks",
                     "An expert still needs to review this result."),
    STATE_LOW_CONF: ("var(--c-warning)", "Low confidence",
                     "Do not rely on this prediction."),
    STATE_OOD: ("var(--c-danger)", "Unusual input",
                "Check that this is a brain MRI of acceptable quality."),
    STATE_CONSISTENCY_WARN: ("var(--c-danger)", "Model outputs disagree",
                             "Review the classification and mask manually."),
}


@st.cache_resource(show_spinner=False)
def get_classifier():
    return BrainTumorClassifier()


@st.cache_resource(show_spinner=False)
def get_segmenter():
    return BrainTumorSegmenter()


def to_rgb_uint8(image):
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        if arr.max() <= 1.0:
            arr = arr * 255
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    return arr[..., :3]


def overlay_mask(image, mask, alpha=0.45):
    base = to_rgb_uint8(image)
    m = (np.squeeze(np.asarray(mask)) > 0).astype(np.uint8) * 255
    m = np.array(Image.fromarray(m).resize((base.shape[1], base.shape[0]), Image.NEAREST)) > 0
    out = base.astype(np.float32)
    out[m] = (1 - alpha) * out[m] + alpha * np.array([8, 127, 140], dtype=np.float32)
    return out.astype(np.uint8)


def run_audit(study, cfg, use_segmenter):
    """Run all checks and return one result tied to this scan and these thresholds."""
    clf = get_classifier()
    clf_res = clf.predict_with_logits(study["classifier_tensor"])
    feats = clf.extract_features(study["classifier_tensor"]).numpy()
    study["classification"] = clf_res

    mask = study.get("segmentation_mask")
    prob_map = study.get("prob_map")
    if use_segmenter and (mask is None or prob_map is None):
        try:
            mask, prob_map = get_segmenter().segment_with_probs(study["segmenter_tensor"])
            study["segmentation_mask"] = mask
            study["prob_map"] = prob_map
        except Exception as exc:
            st.warning(f"Segmentation skipped due to error: {exc}")
            mask, prob_map = None, None

    ood = detect_ood_input(study["display_image"], feature_vector=feats)
    consistency = (
        evaluate_cross_task_consistency(clf_res, mask, prob_map=prob_map)
        if mask is not None
        else None
    )
    decision = evaluate_abstention(
        probabilities=[clf_res["probabilities"][k] for k in clf.classes],
        logits=clf_res.get("logits"),
        validation_temperature=None,  # No validation-fitted T stored yet
        consistency_status=consistency.status if consistency else None,
        ood_flagged=ood.is_ood_flagged,
        mask_is_empty=(not np.any(mask > 0)) if mask is not None else None,
        thresholds=cfg,
    )
    return {
        "hash": study["hash"],
        "cfg": cfg,
        "clf_res": clf_res,
        "ood": ood,
        "consistency": consistency,
        "decision": decision,
    }


init_page("Self-Audit Center — NeuroVision AI 2.1", "", "Self-Audit Center")
render_page_header("Self-Audit Center", "Check how far you can trust a prediction on one MRI scan.")

# ── 1. Input ──────────────────────────────────────────────────
render_section_break("1 · SCAN")
col_input, col_preview = st.columns([3, 2], gap="large")

with col_input:
    study = render_study_uploader("self_audit_center")

if not study:
    with col_preview:
        st.info("Upload a brain MRI scan or load the sample MRI to begin.")
    render_medical_disclaimer()
    st.stop()

with col_preview:
    with st.container(border=True):
        st.image(study["display_image"], use_container_width=True)
        st.caption(study.get("filename", ""))

if not classifier_model_status()["exists"]:
    st.warning("Classifier weights (`models/classifier_efficientnet.pth`) are missing. Self-audit requires the classifier.")
    render_medical_disclaimer()
    st.stop()

with col_input:
    with st.expander("Advanced: audit thresholds"):
        defaults = load_abstention_thresholds()
        min_conf = st.slider("Minimum confidence (abstain below)", 0.30, 0.90, float(defaults.min_confidence), 0.05)
        review_conf = st.slider("Review confidence threshold", 0.50, 0.99, float(defaults.review_confidence), 0.05)
        min_margin = st.slider("Minimum top-2 margin", 0.05, 0.50, float(defaults.min_margin), 0.05)
    cfg = AbstentionThresholds(
        min_confidence=min_conf,
        review_confidence=max(review_conf, min_conf),
        min_margin=min_margin,
    )
    if st.button("Run Self-Audit", type="primary", use_container_width=True):
        with st.spinner("Running classification, segmentation and reliability checks…"):
            try:
                st.session_state["nv_last_audit"] = run_audit(
                    study, cfg, segmenter_model_status()["exists"]
                )
            except Exception as exc:
                st.session_state.pop("nv_last_audit", None)
                st.error(f"Audit failed: {exc}")

audit = st.session_state.get("nv_last_audit")

# Never show one scan's result beside another scan
if not audit or audit.get("hash") != study["hash"]:
    st.info("Press **Run Self-Audit** to see the reliability result for this scan.")
    render_medical_disclaimer()
    st.stop()


def thresholds(c):
    return (c.min_confidence, c.review_confidence, c.min_margin)


if thresholds(audit["cfg"]) != thresholds(cfg):
    st.warning("Thresholds changed since this result. Run the audit again to apply them.")

used = audit["cfg"]
dec, ood, con, clf_res = audit["decision"], audit["ood"], audit["consistency"], audit["clf_res"]
mask = study.get("segmentation_mask")

# ── 2. Verdict ────────────────────────────────────────────────
render_section_break("2 · VERDICT")
color, headline, action = VERDICTS.get(
    dec.state, ("var(--c-warning)", "Needs review", "Review this result manually.")
)
st.markdown(
    f"""
    <div class="nv-result-card" style="border-left-color:{color};">
        <div class="nv-result-class" style="color:{color};">{_html.escape(headline)}</div>
        <div class="nv-body">{_html.escape(action)}</div>
        <div class="nv-caption" style="margin-top:8px;">Status: {_html.escape(str(dec.state))}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

m1, m2, m3, m4 = st.columns(4)
with m1:
    render_metric_card("Predicted class", clf_res["class"], "EfficientNet-B0")
with m2:
    render_metric_card(
        "Confidence",
        f"{dec.effective_confidence * 100:.1f}%",
        "Calibrated" if dec.is_calibrated else "Raw softmax, uncalibrated",
    )
with m3:
    render_metric_card("Top-2 margin", f"{dec.probability_margin:.3f}", "Higher is clearer")
with m4:
    render_metric_card("Entropy", f"{dec.normalized_entropy:.3f}", "0 = sharp, 1 = flat")

# ── 3. Details ────────────────────────────────────────────────
render_section_break("3 · DETAILS")
tab_why, tab_seg, tab_input, tab_report = st.tabs(
    ["Why this verdict", "Segmentation", "Input check", "Report & log"]
)

with tab_why:
    for reason in dec.reasons:
        st.markdown(f"- {reason}")
    st.markdown("**Class probabilities**")
    for name, p in sorted(clf_res["probabilities"].items(), key=lambda kv: kv[1], reverse=True):
        st.progress(min(max(float(p), 0.0), 1.0), text=f"{name}: {float(p) * 100:.1f}%")

with tab_seg:
    if con is None or mask is None:
        st.info("U-Net segmentation mask unavailable (weights missing or skipped).")
    else:
        c_img, c_txt = st.columns([2, 3], gap="large")
        with c_img:
            st.image(overlay_mask(study["display_image"], mask),
                     caption="Predicted region (cyan)", use_container_width=True)
        with c_txt:
            st.markdown(f"**Consistency:** `{con.status}` (heuristic: {con.is_heuristic})")
            st.markdown(f"**Predicted tumor area:** `{con.mask_area_px:,} px` ({con.mask_area_pct:.2f}%)")
            if con.flags:
                st.warning("Flags: " + ", ".join(con.flags))
            for note in con.notes:
                st.caption(note)
            st.caption(con.disclaimer)

with tab_input:
    if ood.is_ood_flagged:
        st.warning("Experimental anomaly flags: " + ", ".join(ood.flags))
        for reason in ood.reasons:
            st.caption(reason)
    else:
        st.success("No experimental image-statistics anomalies flagged.")
    st.caption(ood.disclaimer)

with tab_report:
    registry = get_registry_summary()
    for item in registry:
        sha_short = (item["actual_sha256"] or "N/A")[:16]
        st.markdown(
            f"- **{item['name']} ({item['version']})**: `{item['integrity_status']}`, SHA-256 `{sha_short}...`"
        )

    col_pdf, col_save = st.columns(2, gap="large")
    with col_pdf:
        if is_reportlab_available():
            seg_summary = None
            if mask is not None:
                area_px = int(np.sum(mask > 0))
                seg_summary = {
                    "area_px": area_px,
                    "coverage_pct": float(area_px / mask.size * 100.0),
                    "is_empty": area_px == 0,
                }
            payload = {
                "classification": clf_res,
                "segmentation": seg_summary,
                "reliability": {
                    "state": dec.state,
                    "accepted_for_review": dec.accepted_for_review,
                    "effective_confidence": dec.effective_confidence,
                    "is_calibrated": dec.is_calibrated,
                    "normalized_entropy": dec.normalized_entropy,
                    "probability_margin": dec.probability_margin,
                    "reasons": dec.reasons,
                },
                "consistency": {
                    "status": con.status,
                    "is_heuristic": con.is_heuristic,
                    "flags": con.flags,
                } if con else None,
                "ood": {
                    "is_ood_flagged": ood.is_ood_flagged,
                    "is_experimental": ood.is_experimental,
                    "flags": ood.flags,
                },
                "models": registry,
            }
            try:
                st.download_button(
                    "Download Research Audit PDF",
                    data=generate_audit_pdf(payload, study_id=study["hash"][:12]),
                    file_name=f"neurovision_audit_{study['hash'][:8]}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            except (ReportLabUnavailableError, ValueError) as exc:
                st.error(f"PDF export unavailable: {exc}")
        else:
            st.info(
                "PDF export is optional and requires `reportlab`. "
                "Install it in this environment with:\n"
                "```powershell\n"
                ".venv\\Scripts\\pip.exe install reportlab\n"
                "```"
            )

    with col_save:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        # A stable key per scan stops the ID changing on every rerun
        id_key = f"exp_id_{study['hash'][:8]}"
        st.session_state.setdefault(id_key, f"audit_{study['hash'][:8]}_{stamp}")
        exp_id = st.text_input("Experiment ID", key=id_key)
        if st.button("Save Experiment Log", use_container_width=True):
            try:
                append_experiment(
                    experiment_id=exp_id,
                    metrics={
                        "predicted_class": clf_res["class"],
                        "confidence": float(dec.effective_confidence),
                        "normalized_entropy": float(dec.normalized_entropy),
                        "probability_margin": float(dec.probability_margin),
                        "abstention_state": dec.state,
                    },
                    config={
                        "min_confidence": used.min_confidence,
                        "review_confidence": used.review_confidence,
                        "min_margin": used.min_margin,
                    },
                    model_versions={m["key"]: m["version"] for m in registry},
                    model_sha256={m["key"]: m["actual_sha256"] for m in registry},
                    notes="Saved from Self-Audit Center (no PII or raw MRI stored).",
                )
                st.success(f"Saved experiment `{exp_id}` to local JSONL log.")
            except Exception as exc:
                st.error(f"Could not save experiment: {exc}")

    with st.expander("Local experiment history"):
        records, malformed = load_experiments()
        if malformed:
            st.warning(f"Skipped {malformed} malformed JSONL record(s).")
        if records:
            st.dataframe(records[::-1], use_container_width=True)
        else:
            st.caption("No experiments logged yet.")

st.divider()
render_medical_disclaimer()
