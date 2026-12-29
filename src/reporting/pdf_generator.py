"""
src/reporting/pdf_generator.py
Optional ReportLab-based PDF research report generator for NeuroVision AI 2.0.

Privacy & Safety Guarantees:
  - ReportLab is imported optionally; if unavailable, raises ReportLabUnavailableError
    with clear installation instructions without breaking the app.
  - Never includes patient names, personal identifiers, raw MRI images, or
    absolute private filesystem paths.
  - Never fabricates missing metrics; unavailable fields are rendered as "Not available".
  - Always includes generation timestamp, report version, and academic disclaimer.
"""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Mapping, Optional

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False


REPORT_VERSION = "2.0.0-phase6"


class ReportLabUnavailableError(RuntimeError):
    """Raised when PDF generation is requested without reportlab installed."""


def is_reportlab_available() -> bool:
    """Return True if reportlab is importable in the current environment."""
    return REPORTLAB_AVAILABLE


def _sanitize_text(value: Any, fallback: str = "Not available") -> str:
    """Convert arbitrary values to safe short text without leaking absolute paths."""
    if value is None:
        return fallback
    text = str(value).strip()
    if not text:
        return fallback
    # Strip Windows/POSIX directory prefixes if a path string slips in
    if ("\\" in text or "/" in text) and (len(text) > 2 and (text[1] == ":" or text.startswith("/"))):
        text = Path(text).name
    # Minimal XML escaping for ReportLab Paragraph markup
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _fmt_metric(value: Any, fmt: str = ".4f") -> str:
    if value is None:
        return "Not available"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return _sanitize_text(value)
    if num != num:  # NaN check
        return "Not available"
    return format(num, fmt)


def generate_audit_pdf(
    report_data: Mapping[str, Any],
    study_id: Optional[str] = None,
) -> bytes:
    """
    Generate a research-oriented PDF summary report as raw bytes.

    Args:
        report_data: Dictionary containing optional sections:
                     ``classification``, ``segmentation``, ``reliability``,
                     ``consistency``, ``ood``, ``robustness``, ``models``.
        study_id:    Optional non-PII short identifier (e.g., truncated hash).

    Returns:
        Raw PDF bytes beginning with ``%PDF-``.
    """
    if not REPORTLAB_AVAILABLE:
        raise ReportLabUnavailableError(
            "ReportLab is not installed. Install it optionally with: pip install reportlab"
        )
    if not isinstance(report_data, Mapping):
        raise ValueError("report_data must be a mapping/dict.")

    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        rightMargin=1.8 * cm,
        leftMargin=1.8 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
        title="NeuroVision AI 2.0 Research Audit Report",
    )

    styles = getSampleStyleSheet()
    title_style = styles["Title"]
    h2_style = ParagraphStyle(
        "NVSection",
        parent=styles["Heading2"],
        spaceBefore=12,
        spaceAfter=6,
        textColor=colors.HexColor("#1B365D"),
    )
    body_style = styles["BodyText"]
    small_style = ParagraphStyle(
        "NVSmall",
        parent=styles["BodyText"],
        fontSize=8.5,
        textColor=colors.HexColor("#444444"),
        leading=11,
    )

    def _kv_table(rows: list[tuple[str, str]]) -> Table:
        tbl = Table([[k, v] for k, v in rows], colWidths=[6.2 * cm, 11.0 * cm])
        tbl.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F2F4F8")),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1A1A1A")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CCCCCC")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ])
        )
        return tbl

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    story: list[Any] = [
        Paragraph("NeuroVision AI 2.0 — Research Self-Audit Report", title_style),
        Spacer(1, 0.2 * cm),
        _kv_table([
            ("Report Version", _sanitize_text(REPORT_VERSION)),
            ("Generated At", timestamp),
            ("Study Identifier (non-PII)", _sanitize_text(study_id, "Not provided")),
        ]),
        Spacer(1, 0.3 * cm),
    ]

    # Classification section
    clf = report_data.get("classification")
    story.append(Paragraph("1. Classification Summary (EfficientNet-B0)", h2_style))
    if isinstance(clf, Mapping):
        conf_val = clf.get("confidence")
        conf_txt = f"{float(conf_val) * 100:.2f}%" if isinstance(conf_val, (int, float)) else "Not available"
        rows = [
            ("Predicted Class", _sanitize_text(clf.get("class"))),
            ("Confidence (raw unless calibrated)", conf_txt),
        ]
        probs = clf.get("probabilities")
        if isinstance(probs, Mapping):
            for k, v in probs.items():
                rows.append((f"Prob: {_sanitize_text(k)}", _fmt_metric(v, ".4f")))
        story.append(_kv_table(rows))
    else:
        story.append(Paragraph("Not available.", body_style))

    # Reliability / Abstention section
    rel = report_data.get("reliability")
    story.append(Paragraph("2. Reliability &amp; Abstention Status", h2_style))
    if isinstance(rel, Mapping):
        reasons = rel.get("reasons") or []
        reasons_txt = "; ".join(_sanitize_text(r) for r in reasons) if reasons else "None"
        story.append(_kv_table([
            ("Decision State", _sanitize_text(rel.get("state"))),
            ("Accepted for Review", _sanitize_text(rel.get("accepted_for_review"))),
            ("Effective Confidence", _fmt_metric(rel.get("effective_confidence"), ".4f")),
            ("Calibrated", _sanitize_text(rel.get("is_calibrated"))),
            ("Normalized Entropy", _fmt_metric(rel.get("normalized_entropy"), ".4f")),
            ("Top-2 Margin", _fmt_metric(rel.get("probability_margin"), ".4f")),
            ("Reasons", reasons_txt),
        ]))
    else:
        story.append(Paragraph("Not available.", body_style))

    # Segmentation section
    seg = report_data.get("segmentation")
    story.append(Paragraph("3. Segmentation Summary (U-Net 2D)", h2_style))
    if isinstance(seg, Mapping):
        story.append(_kv_table([
            ("Predicted Mask Area (px)", _sanitize_text(seg.get("area_px"))),
            ("Slice Coverage (%)", _fmt_metric(seg.get("coverage_pct"), ".2f")),
            ("Mask Empty?", _sanitize_text(seg.get("is_empty"))),
            ("Dice (vs GT if available)", _fmt_metric(seg.get("dice"), ".4f")),
            ("IoU (vs GT if available)", _fmt_metric(seg.get("iou"), ".4f")),
        ]))
    else:
        story.append(Paragraph("Not available.", body_style))

    # Cross-task consistency section
    con = report_data.get("consistency")
    story.append(Paragraph("4. Cross-Task Consistency (Heuristic)", h2_style))
    if isinstance(con, Mapping):
        flags = con.get("flags") or []
        story.append(_kv_table([
            ("Status", _sanitize_text(con.get("status"))),
            ("Is Heuristic", _sanitize_text(con.get("is_heuristic", True))),
            ("Triggered Flags", ", ".join(_sanitize_text(f) for f in flags) if flags else "None"),
        ]))
    else:
        story.append(Paragraph("Not available.", body_style))

    # OOD / Anomaly section
    ood = report_data.get("ood")
    story.append(Paragraph("5. Input Anomaly Check (Experimental OOD)", h2_style))
    if isinstance(ood, Mapping):
        flags = ood.get("flags") or []
        story.append(_kv_table([
            ("Flagged", _sanitize_text(ood.get("is_ood_flagged"))),
            ("Experimental", _sanitize_text(ood.get("is_experimental", True))),
            ("Flags", ", ".join(_sanitize_text(f) for f in flags) if flags else "None"),
        ]))
    else:
        story.append(Paragraph("Not available.", body_style))

    # Robustness section
    rob = report_data.get("robustness")
    story.append(Paragraph("6. Robustness Summary", h2_style))
    if isinstance(rob, Mapping):
        story.append(_kv_table([
            ("Classification Flip Rate", _fmt_metric(rob.get("classification_flip_rate"), ".4f")),
            ("Mean Confidence Drop", _fmt_metric(rob.get("mean_confidence_drop"), ".4f")),
            ("Seg Stability Dice", _fmt_metric(rob.get("mean_segmentation_stability_dice"), ".4f")),
            ("CAM Correlation", _fmt_metric(rob.get("mean_cam_correlation"), ".4f")),
        ]))
    else:
        story.append(Paragraph("Not available.", body_style))

    # Model metadata section
    models = report_data.get("models")
    story.append(Paragraph("7. Model Metadata &amp; Integrity", h2_style))
    if isinstance(models, list) and models:
        m_rows: list[tuple[str, str]] = []
        for m in models:
            if isinstance(m, Mapping):
                name = _sanitize_text(m.get("name"))
                ver = _sanitize_text(m.get("version"))
                status = _sanitize_text(m.get("integrity_status", "unchecked"))
                sha = _sanitize_text(m.get("actual_sha256", "N/A"))[:16]
                m_rows.append((f"{name} ({ver})", f"status={status}, sha256={sha}..."))
        story.append(_kv_table(m_rows))
    else:
        story.append(Paragraph("Not available.", body_style))

    # Disclaimer
    story.append(Spacer(1, 0.5 * cm))
    story.append(
        Paragraph(
            "<b>Academic Research Disclaimer:</b> NeuroVision AI 2.0 is an academic research prototype "
            "and has NOT received regulatory clearance (CDSCO, FDA, or CE). This report is NOT a medical "
            "diagnosis and must not be used for clinical decision-making, treatment planning, or triage. "
            "Heuristic consistency checks and experimental OOD flags are unvalidated research signals. "
            "Empty segmentation masks do not establish a Healthy Brain. No patient identifiers or raw "
            "MRI pixel data are stored in this report.",
            small_style,
        )
    )

    doc.build(story)
    return buf.getvalue()
