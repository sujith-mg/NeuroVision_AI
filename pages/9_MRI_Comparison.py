"""
pages/9_MRI_Comparison.py
NeuroVision AI 2.0 — Side-by-Side 2D MRI Comparison.
"""

import io
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from src.evaluation.segmentation_metrics import compute_segmentation_measurements
from src.models.segmenter import BrainTumorSegmenter
from src.preprocessing import preprocess_mri
from src.ui_components import (
    _ALLOWED_PIL_FORMATS,
    _MAX_IMAGE_DIM,
    _MAX_UPLOAD_BYTES,
    init_page,
    render_medical_disclaimer,
    render_metric_card,
    render_page_header,
    render_section_break,
)
from src.utils import segmenter_model_status
from src.visualization import overlay_mask_on_image

init_page("MRI Comparison — NeuroVision AI 2.0", "", "MRI Comparison")

render_page_header(
    "2D MRI Comparison",
    "Side-by-side visual comparison of two 2D MRI scans with optional U-Net segmentation overlays.",
)

st.warning(
    "**Important Limitation:** Do **NOT** claim tumor growth, shrinkage, or clinical progression from two "
    "unrelated or unaligned 2D MRI slices. Valid longitudinal comparison requires registered 3D volumetric scans with physical spacing metadata."
)


def _safe_load_upload(uploaded):
    if uploaded is None:
        return None
    raw = uploaded.getvalue()
    if len(raw) > _MAX_UPLOAD_BYTES:
        st.error("File exceeds 10 MB limit.")
        return None
    try:
        pil = Image.open(io.BytesIO(raw))
    except Exception as exc:
        st.error(f"Invalid image file: {exc}")
        return None
    if pil.format not in _ALLOWED_PIL_FORMATS:
        st.error(f"Unsupported format: {pil.format}. Use PNG, JPEG, or BMP.")
        return None
    w, h = pil.size
    if w > _MAX_IMAGE_DIM or h > _MAX_IMAGE_DIM:
        st.error(f"Image dimensions {w}×{h} exceed {_MAX_IMAGE_DIM}×{_MAX_IMAGE_DIM}.")
        return None
    return pil.convert("RGB")


u1, u2 = st.columns(2)
with u1:
    f_a = st.file_uploader("Upload MRI Scan A", type=["png", "jpg", "jpeg", "bmp"], key="cmp_a")
with u2:
    f_b = st.file_uploader("Upload MRI Scan B", type=["png", "jpg", "jpeg", "bmp"], key="cmp_b")

img_a = _safe_load_upload(f_a)
img_b = _safe_load_upload(f_b)

if img_a is None or img_b is None:
    st.info("Upload two valid 2D MRI images (PNG, JPEG, or BMP) to compare them side by side.")
    render_medical_disclaimer()
    st.stop()

run_seg = st.checkbox("Overlay U-Net Segmentation Masks", value=segmenter_model_status()["exists"])
prep_a = preprocess_mri(img_a, apply_clahe_enhancement=True)
prep_b = preprocess_mri(img_b, apply_clahe_enhancement=True)

if prep_a.original_size != prep_b.original_size:
    st.warning(
        f"Image dimensions differ ({prep_a.original_size[0]}×{prep_a.original_size[1]} vs. "
        f"{prep_b.original_size[0]}×{prep_b.original_size[1]}). Scans are not dimensionally aligned."
    )

disp_a = prep_a.display_image
disp_b = prep_b.display_image
meas_a = None
meas_b = None

if run_seg and segmenter_model_status()["exists"]:
    with st.spinner("Running U-Net segmentation on both scans…"):
        seg = BrainTumorSegmenter()
        mask_a = seg.segment(prep_a.segmenter_tensor)
        mask_b = seg.segment(prep_b.segmenter_tensor)
        meas_a = compute_segmentation_measurements(mask_a)
        meas_b = compute_segmentation_measurements(mask_b)
        gray_a = cv2.cvtColor(cv2.resize(cv2.cvtColor(prep_a.display_image, cv2.COLOR_RGB2GRAY), (256, 256)), cv2.COLOR_GRAY2RGB)
        gray_b = cv2.cvtColor(cv2.resize(cv2.cvtColor(prep_b.display_image, cv2.COLOR_RGB2GRAY), (256, 256)), cv2.COLOR_GRAY2RGB)
        disp_a = overlay_mask_on_image(gray_a, mask_a)
        disp_b = overlay_mask_on_image(gray_b, mask_b)

render_section_break("SIDE-BY-SIDE COMPARISON")
c_a, c_b = st.columns(2)
with c_a:
    st.image(disp_a, caption=f"Scan A ({prep_a.original_size[0]}×{prep_a.original_size[1]} px)", use_container_width=True)
    if meas_a:
        render_metric_card("Scan A Mask Area", f"{meas_a['area_px']:,} px", f"{meas_a['coverage_pct']:.2f}% of 256×256 slice")
with c_b:
    st.image(disp_b, caption=f"Scan B ({prep_b.original_size[0]}×{prep_b.original_size[1]} px)", use_container_width=True)
    if meas_b:
        render_metric_card("Scan B Mask Area", f"{meas_b['area_px']:,} px", f"{meas_b['coverage_pct']:.2f}% of 256×256 slice")

if meas_a and meas_b:
    st.caption(
        f"Pixel-area difference (B − A): `{meas_b['area_px'] - meas_a['area_px']:+,} px` "
        "(pixel units only; no physical spacing metadata available, not a clinical growth measurement)."
    )

st.divider()
render_medical_disclaimer()
