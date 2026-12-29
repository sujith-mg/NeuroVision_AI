"""
src/ui_components.py
Reusable UI components for NeuroVision AI — Dark Scientific Editorial design system.
Centralizes sidebar, headers, status indicators, and study session management.
"""

import sys
import html
from pathlib import Path
import hashlib
import streamlit as st
import numpy as np
from PIL import Image

# ── Upload security limits ────────────────────────────────────
_MAX_UPLOAD_BYTES = 10 * 1024 * 1024   # 10 MB hard cap
_MAX_IMAGE_DIM    = 4096               # max width or height in pixels
_ALLOWED_PIL_FORMATS = {"PNG", "JPEG", "BMP"}

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import (
    classifier_model_status, segmenter_model_status,
    load_css, PROJECT_ROOT as _PROJECT_ROOT
)

# ── Font CDN ─────────────────────────────────────────────────
_FONT_LINK = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link href="https://fonts.googleapis.com/css2?'
    'family=IBM+Plex+Mono:wght@400;500;600'
    '&family=Inter:wght@400;500;600'
    '&family=Space+Grotesk:wght@500;600;700'
    '&display=swap" rel="stylesheet">'
)

# Page definitions for navigation (grouped cleanly for sidebar)
CORE_PAGES = [
    {"label": "Home",          "file": "app.py",                   "icon": None},
    {"label": "Analysis",      "file": "pages/1_🔬_Analysis.py",   "icon": None},
    {"label": "Full Analysis", "file": "pages/10_Full_Analysis.py","icon": None},
    {"label": "Model Info",    "file": "pages/2_📊_Model_Info.py", "icon": None},
    {"label": "About",         "file": "pages/3_ℹ️_About.py",      "icon": None},
]

AUDIT_PAGES = [
    {"label": "Self-Audit Center",       "file": "pages/4_Self_Audit_Center.py",       "icon": None},
    {"label": "Stress Simulator",        "file": "pages/5_Stress_Simulator.py",        "icon": None},
    {"label": "Consistency Engine",      "file": "pages/6_Consistency_Engine.py",      "icon": None},
    {"label": "Explanation Reliability", "file": "pages/7_Explanation_Reliability.py", "icon": None},
    {"label": "Failure Analysis",        "file": "pages/8_Failure_Analysis.py",        "icon": None},
    {"label": "MRI Comparison",          "file": "pages/9_MRI_Comparison.py",          "icon": None},
]

PAGES = CORE_PAGES + AUDIT_PAGES


# ═════════════════════════════════════════════════════════════
# Page initialisation
# ═════════════════════════════════════════════════════════════

def init_page(page_title: str, page_subtitle: str = "", active_page: str = ""):
    """
    Initialize a page with consistent config, font loading, CSS injection,
    and sidebar. Call this as the FIRST thing in every page file.
    """
    st.set_page_config(
        page_title=page_title,
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
        menu_items={
            "Get Help": None,
            "Report a bug": None,
            "About": "NeuroVision AI — Academic Brain Tumor Detection System",
        },
    )

    # Load fonts
    st.markdown(_FONT_LINK, unsafe_allow_html=True)

    # Inject CSS
    css = load_css()
    if css:
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

    # Render sidebar
    _render_sidebar(active_page)


# ═════════════════════════════════════════════════════════════
# Sidebar
# ═════════════════════════════════════════════════════════════

def _render_sidebar(active_page: str = ""):
    """Render the unified deep-navy sidebar with grouped navigation, status, and version."""
    with st.sidebar:
        # Wordmark + Version Badge
        st.markdown('''
        <div class="nv-sidebar-wordmark">
            <div>
                <span class="nv-sidebar-wordmark-name">NEUROVISION</span><span class="nv-sidebar-wordmark-ai">AI</span>
            </div>
            <div class="nv-sidebar-wordmark-sub">Intelligent Brain Imaging. Explainable AI.</div>
            <span class="nv-version-tag">NeuroVision AI 2.1</span>
        </div>
        ''', unsafe_allow_html=True)

        st.markdown('<hr class="nv-sidebar-rule">', unsafe_allow_html=True)

        # Grouped navigation: core pages first, then the audit tools
        st.markdown('<div class="nv-sidebar-label">Core Analysis</div>', unsafe_allow_html=True)
        for page in CORE_PAGES:
            st.page_link(page["file"], label=page["label"])

        st.markdown('<div class="nv-sidebar-label" style="margin-top:14px;">Self-Audit Tools</div>', unsafe_allow_html=True)
        for page in AUDIT_PAGES:
            st.page_link(page["file"], label=page["label"])

        st.markdown('<hr class="nv-sidebar-rule">', unsafe_allow_html=True)

        # Engine Status
        st.markdown('<div class="nv-sidebar-label">Engine Status</div>', unsafe_allow_html=True)
        clf_status = classifier_model_status()
        seg_status = segmenter_model_status()

        _sidebar_status("Classifier", clf_status["exists"],
                        f'{clf_status["size_mb"]} MB' if clf_status["exists"] else "Offline")
        _sidebar_status("Segmenter", seg_status["exists"],
                        f'{seg_status["size_mb"]} MB' if seg_status["exists"] else "Not Trained")

        # Active study indicator
        if "nv_study" in st.session_state and st.session_state["nv_study"] is not None:
            _sidebar_status("Study", True, "Loaded")

        st.markdown('<hr class="nv-sidebar-rule">', unsafe_allow_html=True)

        # Disclaimer
        st.markdown('''
        <div class="nv-sidebar-disclaimer">
            <strong>Academic Research Prototype</strong><br>
            Not certified for medical diagnosis, treatment planning, or patient triage.
        </div>
        <div class="nv-sidebar-institution">
            Velalar College of Engineering<br>
            B.E. CSE 2024–25
        </div>
        ''', unsafe_allow_html=True)


def _sidebar_status(label: str, is_active: bool, value: str):
    """Render a single sidebar status row with dot indicator."""
    dot_class = "nv-status-dot-active" if is_active else "nv-status-dot-inactive"
    # SEC-02: escape user-supplied strings before injecting into HTML
    _label = html.escape(str(label))
    _value = html.escape(str(value))
    st.markdown(f'''
    <div class="nv-status-row">
        <span class="nv-status-dot {dot_class}"></span>
        <span class="nv-status-label">{_label}</span>
        <span class="nv-status-value">{_value}</span>
    </div>
    ''', unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════
# Section & heading helpers
# ═════════════════════════════════════════════════════════════

def render_section_break(label: str):
    """Render the signature ruled section break with a technical label."""
    # SEC-02: label is a design constant in all current callers, but escape defensively
    _label = html.escape(str(label))
    st.markdown(f'''
    <div class="nv-section">
        <div class="nv-section-label">{_label}</div>
        <hr class="nv-section-rule">
    </div>
    ''', unsafe_allow_html=True)


def render_page_header(title: str, subtitle: str = ""):
    """Render a consistent page header with H1 title and optional subtitle."""
    # SEC-02: escape title/subtitle — called with page-level strings, but could be user-derived
    _title = html.escape(str(title))
    sub_html = f'<p class="nv-body-sm" style="margin-top:4px;">{html.escape(str(subtitle))}</p>' if subtitle else ""
    st.markdown(f'''
    <div style="margin-bottom:var(--sp-xl);">
        <h1 class="nv-h1">{_title}</h1>
        {sub_html}
    </div>
    ''', unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════
# Data components
# ═════════════════════════════════════════════════════════════

def render_metric_card(label: str, value: str, subtext: str = "", color: str = "", stagger: int = 0):
    """Render a compact metric card with label, value, and optional subtext."""
    # SEC-02: escape text values; color is a CSS token (var(--x) or #hex), not user input
    _label   = html.escape(str(label))
    # Preserve lowercase Greek rho (ρ) inside uppercase metric labels
    if "ρ" in _label:
        _label = _label.replace("ρ", '<span style="text-transform:none;">ρ</span>')
    _value   = html.escape(str(value))
    _subtext = html.escape(str(subtext)) if subtext else ""
    color_style = f'color:{color};' if color else ''
    sub_html = f'<div class="nv-metric-sub">{_subtext}</div>' if _subtext else ""
    st.markdown(f'''
    <div class="nv-metric">
        <div class="nv-metric-label">{_label}</div>
        <div class="nv-metric-value" style="{color_style}">{_value}</div>
        {sub_html}
    </div>
    ''', unsafe_allow_html=True)


def render_confidence_bar(confidence: float, color: str = ""):
    """Render a flat confidence progress bar with percentage label."""
    pct = round(confidence * 100, 1)
    st.markdown(f'''
    <div style="margin:var(--sp-md) 0;">
        <div class="nv-conf-track">
            <div class="nv-conf-fill" style="width:{pct}%;"></div>
        </div>
        <div class="nv-conf-label">
            <span class="nv-caption">0%</span>
            <span class="nv-conf-pct">{pct}%</span>
            <span class="nv-caption">100%</span>
        </div>
    </div>
    ''', unsafe_allow_html=True)


def render_animated_confidence_bar(confidence: float, color: str = ""):
    """Alias for render_confidence_bar for design system compatibility."""
    render_confidence_bar(confidence, color)


def render_inference_progress(message: str = "Running inference…"):
    """Show progress message during inference."""
    st.info(message)


def render_not_trained_panel(
    model_name: str,
    weights_path: str,
    train_command: str,
    dataset_hint: str = ""
):
    """Render a neutral 'model not trained' notice panel."""
    # SEC-02: escape all string values before HTML injection
    _model_name   = html.escape(str(model_name))
    _weights_path = html.escape(str(weights_path))
    _train_cmd    = html.escape(str(train_command))
    dataset_html = ""
    if dataset_hint:
        _hint = html.escape(str(dataset_hint))
        dataset_html = f'<div class="nv-body-sm" style="margin-top:var(--sp-md);">Dataset: <code>{_hint}</code></div>'

    st.markdown(f'''
    <div class="nv-not-trained">
        <div class="nv-not-trained-title">{_model_name} — Weights Required</div>
        <div class="nv-not-trained-body">
            The checkpoint file <code>{_weights_path}</code> was not found.
            Train the model to enable this analysis.
        </div>
        <div class="nv-not-trained-cmd">
            <div class="nv-not-trained-cmd-label">Terminal Command</div>
            <code>{_train_cmd}</code>
        </div>
        {dataset_html}
    </div>
    ''', unsafe_allow_html=True)


def render_state_banner(kind: str, title: str, message: str):
    """
    Render a unified mission-control status banner for standard UI states.

    Supported ``kind`` values:
      no_scan, loading, success, low_confidence, unusual_input,
      missing_weights, invalid_file, empty_mask.
    """
    color_map = {
        "no_scan": "var(--c-primary)",
        "loading": "var(--c-primary)",
        "success": "var(--c-success)",
        "low_confidence": "var(--c-warning)",
        "unusual_input": "var(--c-danger)",
        "missing_weights": "var(--c-warning)",
        "invalid_file": "var(--c-danger)",
        "empty_mask": "var(--c-warning)",
    }
    accent = color_map.get(kind, "var(--c-primary)")
    _title = html.escape(str(title))
    _msg = html.escape(str(message))
    st.markdown(
        f"""
        <div class="nv-state-banner" style="border-left-color:{accent};">
            <div class="nv-state-title" style="color:{accent};">{_title}</div>
            <div class="nv-state-msg">{_msg}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_medical_disclaimer():
    """Render the standard medical/academic disclaimer."""
    st.markdown('''
    <div class="nv-disclaimer">
        <strong>Medical &amp; Research Notice</strong> —
        NeuroVision AI is an academic research prototype developed for methodology evaluation.
        It has not received regulatory clearance (CDSCO, FDA, or CE) and is not certified for
        medical diagnosis, treatment planning, or clinical decision-making.
        Always consult certified medical professionals.
    </div>
    ''', unsafe_allow_html=True)


def render_image_panel(image, caption: str = "", use_container_width: bool = True):
    """Display an image with a border frame and caption."""
    st.markdown('<div class="nv-img-wrap">', unsafe_allow_html=True)
    st.image(image, caption=None, use_container_width=use_container_width)
    st.markdown('</div>', unsafe_allow_html=True)
    if caption:
        # SEC-02: caption may be derived from filename or model output — escape it
        _caption = html.escape(str(caption))
        st.markdown(f'<div class="nv-img-caption">{_caption}</div>', unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════
# Study Session Management
# ═════════════════════════════════════════════════════════════

def _compute_image_hash(pil_image: Image.Image) -> str:
    """Compute a stable hash for an uploaded PIL image (used for cache deduplication only)."""
    arr = np.array(pil_image)
    # usedforsecurity=False: MD5 is used for cache deduplication, not cryptographic security
    return hashlib.md5(arr.tobytes(), usedforsecurity=False).hexdigest()


def load_study_from_upload(uploaded_file) -> dict | None:
    """
    Process an uploaded MRI file into a study session.
    Validates file size, format, and dimensions before processing.
    Caches preprocessing results by image hash to avoid redundant computation.
    """
    if uploaded_file is None:
        return None

    # SEC-05: Enforce file size limit before PIL open
    raw_bytes = uploaded_file.getvalue()
    if len(raw_bytes) > _MAX_UPLOAD_BYTES:
        mb = len(raw_bytes) / (1024 * 1024)
        st.error(
            f"Upload rejected: file is {mb:.1f} MB. "
            f"Maximum allowed size is {_MAX_UPLOAD_BYTES // (1024*1024)} MB."
        )
        return None

    # Attempt to open with PIL
    try:
        import io
        pil_image = Image.open(io.BytesIO(raw_bytes))
    except Exception as e:
        st.error(f"Could not read the uploaded image: {e}")
        return None

    # SEC-05: Verify actual PIL format (not just file extension)
    detected_format = pil_image.format  # set by PIL after open
    if detected_format not in _ALLOWED_PIL_FORMATS:
        st.error(
            f"Upload rejected: detected format '{detected_format}' is not allowed. "
            f"Please upload a PNG, JPEG, or BMP brain MRI image."
        )
        return None

    # SEC-05: Enforce image dimension cap (guards against pixel-flood attacks)
    w, h = pil_image.size
    if w > _MAX_IMAGE_DIM or h > _MAX_IMAGE_DIM:
        st.error(
            f"Upload rejected: image dimensions {w}×{h} exceed the maximum "
            f"of {_MAX_IMAGE_DIM}×{_MAX_IMAGE_DIM} pixels."
        )
        return None

    pil_image = pil_image.convert("RGB")

    img_hash = _compute_image_hash(pil_image)

    # Check cache
    existing = st.session_state.get("nv_study")
    if existing and existing.get("hash") == img_hash:
        return existing

    # Preprocess
    from src.preprocessing import preprocess_mri
    try:
        prep = preprocess_mri(pil_image, apply_clahe_enhancement=True)
    except Exception as e:
        st.error(f"Preprocessing failed: {e}")
        return None

    study = {
        "hash": img_hash,
        "filename": uploaded_file.name,
        "pil_image": pil_image,
        "original_size": prep.original_size,
        "display_image": prep.display_image,
        "display_clahe": prep.display_clahe,
        "classifier_tensor": prep.classifier_tensor,
        "segmenter_tensor": prep.segmenter_tensor,
        "classification": None,
        "segmentation_mask": None,
        "gradcam_heatmap": None,
        "gradcam_overlay": None,
    }

    st.session_state["nv_study"] = study
    return study


def load_sample_mri() -> dict | None:
    """Load the built-in sample MRI for demonstration."""
    sample_path = PROJECT_ROOT / "assets" / "sample_mri" / "test_mri.png"
    if not sample_path.exists():
        st.warning("Sample MRI image not found.")
        return None

    pil_image = Image.open(sample_path).convert("RGB")
    img_hash = _compute_image_hash(pil_image)

    existing = st.session_state.get("nv_study")
    if existing and existing.get("hash") == img_hash:
        return existing

    from src.preprocessing import preprocess_mri
    prep = preprocess_mri(pil_image, apply_clahe_enhancement=True)

    study = {
        "hash": img_hash,
        "filename": "sample_brain_mri.png",
        "pil_image": pil_image,
        "original_size": prep.original_size,
        "display_image": prep.display_image,
        "display_clahe": prep.display_clahe,
        "classifier_tensor": prep.classifier_tensor,
        "segmenter_tensor": prep.segmenter_tensor,
        "classification": None,
        "segmentation_mask": None,
        "gradcam_heatmap": None,
        "gradcam_overlay": None,
    }

    st.session_state["nv_study"] = study
    return study


def get_current_study() -> dict | None:
    """Get the current active study from session state."""
    return st.session_state.get("nv_study")


def render_study_uploader(key_prefix: str = "main", compact: bool = False):
    """
    Render the MRI upload area with optional sample loader.
    Returns the study dict or None.
    """
    uploaded_file = st.file_uploader(
        "Upload Brain MRI Scan" if not compact else "Upload MRI",
        type=["png", "jpg", "jpeg", "bmp"],
        key=f"{key_prefix}_uploader",
        help="Upload a brain MRI scan image (PNG, JPG, JPEG, or BMP)",
    )

    if uploaded_file is not None:
        with st.spinner("Processing MRI scan..."):
            return load_study_from_upload(uploaded_file)

    # Sample loader
    col_sample, col_spacer = st.columns([1, 2])
    with col_sample:
        if st.button("Load Sample MRI", key=f"{key_prefix}_sample_btn", use_container_width=True):
            with st.spinner("Loading sample MRI..."):
                return load_sample_mri()

    # Check if we already have a study loaded
    return get_current_study()
