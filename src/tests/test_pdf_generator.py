"""Unit tests for src/reporting/pdf_generator.py."""

import pytest

from src.reporting import pdf_generator


def test_pdf_generator_handles_reportlab_unavailable(monkeypatch):
    monkeypatch.setattr(pdf_generator, "REPORTLAB_AVAILABLE", False)
    assert pdf_generator.is_reportlab_available() is False
    with pytest.raises(pdf_generator.ReportLabUnavailableError, match="pip install reportlab"):
        pdf_generator.generate_audit_pdf({"classification": None})


def test_pdf_generator_valid_header_and_missing_fields():
    if not pdf_generator.is_reportlab_available():
        pytest.skip("reportlab not installed in current environment")

    pdf_bytes = pdf_generator.generate_audit_pdf(
        report_data={
            "classification": {
                "class": "Glioma",
                "confidence": 0.91,
                "probabilities": {"Glioma": 0.91, "Healthy Brain": 0.09},
            },
            "reliability": {
                "state": "RESULT ACCEPTED FOR REVIEW",
                "accepted_for_review": True,
                "effective_confidence": 0.91,
                "is_calibrated": False,
                "reasons": ["All checks passed"],
            },
            # segmentation / consistency / ood / robustness / models intentionally omitted
        },
        study_id="abc123def456",
    )
    assert isinstance(pdf_bytes, bytes)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 500


def test_sanitize_strips_absolute_paths():
    assert pdf_generator._sanitize_text(r"D:\private\secret\scan.png") == "scan.png"
    assert pdf_generator._sanitize_text("/home/user/private/scan.png") == "scan.png"
    assert pdf_generator._sanitize_text(None) == "Not available"
