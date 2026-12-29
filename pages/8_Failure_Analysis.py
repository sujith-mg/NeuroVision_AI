"""
pages/8_Failure_Analysis.py
NeuroVision AI 2.1 — AI Failure Analysis Lab (real evaluation artifacts only).
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.self_audit.failure_analyzer import (
    DEFAULT_UNET_METRICS_CSV,
    categorize_segmentation_failures,
    load_classifier_eval_summary,
    load_classifier_predictions_csv,
    load_unet_metrics_csv,
)
from src.ui_components import (
    init_page,
    render_medical_disclaimer,
    render_metric_card,
    render_page_header,
    render_section_break,
)

init_page("Failure Analysis Lab — NeuroVision AI 2.1", "", "Failure Analysis")

render_page_header(
    "AI Failure Analysis Lab",
    "Explore actual held-out evaluation artifacts and failure categories. Missing metrics are never fabricated.",
)

# ── EfficientNet-B0 Classification Evaluation ────────────────
render_section_break("EFFICIENTNET-B0 CLASSIFICATION EVALUATION (REAL ARTIFACTS)")
clf_summary = load_classifier_eval_summary()
clf_df = load_classifier_predictions_csv()

if clf_summary is None or clf_df is None:
    st.info(
        "Per-sample classifier predictions are not yet generated. Run "
        "`python evaluate_classifier.py` to generate real confusion matrix, P/R/F1, ECE, and Brier artifacts."
    )
else:
    cm1, cm2, cm3, cm4 = st.columns(4)
    with cm1:
        render_metric_card("Evaluated Scans", f"{clf_summary['num_samples']:,}", clf_summary.get("dataset", "Held-out"))
    with cm2:
        render_metric_card("Accuracy", f"{clf_summary['accuracy']*100:.2f}%", f"Macro F1: {clf_summary['macro_f1']:.4f}")
    with cm3:
        render_metric_card("ECE (10 bins)", f"{clf_summary['ece_10_bins']:.4f}", "Raw uncalibrated")
    with cm4:
        render_metric_card("Brier Score", f"{clf_summary['brier_score']:.4f}", "Lower is better")

    labels = clf_summary["labels"]
    z = clf_summary["confusion_matrix"]
    fig_cm = go.Figure(
        data=go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            text=z,
            texttemplate="%{text}",
            colorscale=[[0, "#F1F6F5"], [1, "#087F8C"]],
        )
    )
    fig_cm.update_layout(
        title="Actual Confusion Matrix (True vs. Predicted)",
        xaxis_title="Predicted Class",
        yaxis_title="True Class",
        yaxis_autorange="reversed",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#172B3A"),
        height=380,
    )
    col_cm, col_pc = st.columns([1.1, 1])
    with col_cm:
        st.plotly_chart(fig_cm, use_container_width=True)
    with col_pc:
        pc_rows = [
            {
                "Class": k,
                "Precision": round(v["precision"], 4),
                "Recall": round(v["recall"], 4),
                "F1": round(v["f1"], 4),
                "Support": v["support"],
            }
            for k, v in clf_summary["per_class"].items()
        ]
        st.markdown("**Per-Class Metrics**")
        st.dataframe(pd.DataFrame(pc_rows), use_container_width=True, hide_index=True)

        rc = pd.DataFrame(clf_summary.get("risk_coverage_curve", []))
        if not rc.empty:
            fig_rc = px.line(
                rc.dropna(subset=["selective_risk"]),
                x="coverage",
                y="selective_risk",
                markers=True,
                title="Selective Risk vs. Coverage",
                color_discrete_sequence=["#087F8C"],
            )
            fig_rc.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#172B3A"),
                height=240,
            )
            st.plotly_chart(fig_rc, use_container_width=True)

    misclassified = clf_df[~clf_df["correct"]].sort_values("confidence", ascending=False)
    st.markdown(f"**Misclassified Cases ({len(misclassified)} of {len(clf_df)})**")
    cls_filter = st.selectbox("Filter by True Class", ["All"] + labels, index=0)
    shown = misclassified if cls_filter == "All" else misclassified[misclassified["true_class"] == cls_filter]
    st.dataframe(
        shown[["image", "true_class", "pred_class", "confidence"]].reset_index(drop=True),
        use_container_width=True,
    )
    st.download_button(
        "Download Classifier Predictions CSV",
        data=clf_df.to_csv(index=False),
        file_name="classifier_test_predictions.csv",
        mime="text/csv",
    )

    # ── False-Negative Tumor -> Healthy Brain Analysis ────────
    fn_tumor = clf_df[(clf_df["true_class"] != "Healthy Brain") & (clf_df["pred_class"] == "Healthy Brain")]
    st.markdown(f"**False-Negative Tumor → Healthy Brain Cases ({len(fn_tumor)} total)**")
    if len(fn_tumor) > 0:
        fn_counts = fn_tumor["true_class"].value_counts().reset_index()
        fn_counts.columns = ["True Tumor Class", "Missed as Healthy"]
        fc1, fc2 = st.columns([1, 1.5])
        with fc1:
            st.dataframe(fn_counts, use_container_width=True, hide_index=True)
        with fc2:
            st.dataframe(
                fn_tumor[["image", "true_class", "confidence"]].sort_values("confidence", ascending=False).reset_index(drop=True),
                use_container_width=True,
            )
        st.download_button(
            "Download False-Negative Cases CSV",
            data=fn_tumor.to_csv(index=False),
            file_name="classifier_false_negatives.csv",
            mime="text/csv",
        )

    from src.evaluation.classification_metrics import compute_class_sensitivity_specificity
    sens_spec = compute_class_sensitivity_specificity(
        clf_df["true_label"].tolist(),
        clf_df["pred_label"].tolist(),
        class_names=labels,
    )
    ss_rows = [
        {
            "Class": k,
            "Sensitivity (Recall)": round(v["sensitivity"], 4),
            "Specificity (TNR)": round(v["specificity"], 4),
            "TP": v["tp"],
            "FN": v["fn"],
            "FP": v["fp"],
        }
        for k, v in sens_spec.items()
    ]
    st.markdown("**Per-Class Sensitivity & Specificity**")
    st.dataframe(pd.DataFrame(ss_rows), use_container_width=True, hide_index=True)

# ── U-Net Segmentation Evaluation ────────────────────────────
render_section_break("U-NET SEGMENTATION EVALUATION (REAL CSV ARTIFACT)")
try:
    df = load_unet_metrics_csv()
except Exception as exc:
    st.error(f"Failed to load U-Net metrics CSV: {exc}")
    df = None

if df is None:
    st.warning(f"Real artifact not found at `{DEFAULT_UNET_METRICS_CSV}`.")
else:
    low_thr = st.slider("Low-Dice Failure Threshold", 0.10, 0.85, 0.50, 0.05)
    crit_thr = st.slider("Critical Low-Dice Threshold", 0.05, min(0.50, low_thr), min(0.20, low_thr), 0.05)
    summary = categorize_segmentation_failures(df, low_dice_threshold=low_thr, critical_dice_threshold=crit_thr)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_metric_card("Evaluated Pairs", f"{summary['total']:,}", "BRISC 2025 CSV")
    with m2:
        render_metric_card("Mean Dice", f"{summary['mean_dice']:.4f}", f"Median: {summary['median_dice']:.4f}")
    with m3:
        render_metric_card("Mean IoU", f"{summary['mean_iou']:.4f}", "Jaccard")
    with m4:
        render_metric_card("Missed Empty Pred", f"{summary['missed_tumor_empty_pred']:,}", "actual > 0, pred = 0")

    c_hist, c_cat = st.columns(2)
    with c_hist:
        fig_d = px.histogram(df, x="dice", nbins=30, title="Actual Dice Distribution (860 Pairs)", color_discrete_sequence=["#087F8C"])
        fig_d.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#172B3A"))
        st.plotly_chart(fig_d, use_container_width=True)
    with c_cat:
        cat_data = {
            "Category": [f"Critical (<{crit_thr:.2f})", f"Moderate ({crit_thr:.2f}-{low_thr:.2f})", f"Acceptable (>={low_thr:.2f})"],
            "Count": [summary["critical_low_dice"], summary["moderate_low_dice"], summary["acceptable"]],
        }
        fig_c = px.bar(cat_data, x="Category", y="Count", title="Failure Category Breakdown", color_discrete_sequence=["#142C3E"])
        fig_c.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#172B3A"))
        st.plotly_chart(fig_c, use_container_width=True)

    st.markdown("**Lowest-Dice Cases (Top 25 Real Samples)**")
    st.dataframe(summary["worst_cases"], use_container_width=True)
    st.download_button(
        "Download U-Net Evaluation CSV",
        data=df.to_csv(index=False),
        file_name="unet_test_metrics_export.csv",
        mime="text/csv",
    )

st.divider()
render_medical_disclaimer()
