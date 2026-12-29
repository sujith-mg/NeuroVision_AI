"""
pages/8_Failure_Analysis.py
NeuroVision AI 2.0 — AI Failure Analysis Lab (real artifacts only).
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import plotly.express as px
import streamlit as st

from src.self_audit.failure_analyzer import (
    DEFAULT_UNET_METRICS_CSV,
    categorize_segmentation_failures,
    load_unet_metrics_csv,
)
from src.ui_components import (
    init_page,
    render_medical_disclaimer,
    render_metric_card,
    render_page_header,
    render_section_break,
)

init_page("Failure Analysis Lab — NeuroVision AI 2.0", "", "Failure Analysis Lab")

render_page_header(
    "AI Failure Analysis Lab",
    "Explore actual evaluation artifacts and failure categories. Missing metrics are explicitly marked unavailable — never fabricated.",
)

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

render_section_break("EFFICIENTNET-B0 CLASSIFICATION FAILURE ARTIFACTS")
st.info(
    "Per-sample classifier prediction CSV / confusion matrix artifact is **not yet stored** in `project_results/`. "
    "Recorded aggregate metrics (`96.31%` overall across 1,600 held-out test images) are shown on the Model Info page. "
    "This lab intentionally does **not** fabricate a confusion matrix or per-class precision/recall/F1 table."
)

st.divider()
render_medical_disclaimer()
