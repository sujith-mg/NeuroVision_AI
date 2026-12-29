"""
src/reporting/__init__.py
Research PDF reporting package for NeuroVision AI 2.0 (Phase 6).
"""

from src.reporting.pdf_generator import (
    REPORT_VERSION,
    ReportLabUnavailableError,
    generate_audit_pdf,
    is_reportlab_available,
)

__all__ = [
    "REPORT_VERSION",
    "ReportLabUnavailableError",
    "generate_audit_pdf",
    "is_reportlab_available",
]
