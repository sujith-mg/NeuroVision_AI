"""Unit tests for failure_analyzer and syntax checks for Phase 5 Streamlit pages."""

import ast
from pathlib import Path

import pandas as pd
import pytest

from src.self_audit.failure_analyzer import (
    categorize_segmentation_failures,
    load_unet_metrics_csv,
)
from src.ui_components import PAGES

PROJECT_ROOT = Path(__file__).parent.parent.parent


def test_load_real_unet_metrics_csv():
    df = load_unet_metrics_csv()
    assert df is not None
    assert len(df) == 860
    summary = categorize_segmentation_failures(df)
    assert summary["total"] == 860
    assert summary["mean_dice"] == pytest.approx(0.830649, abs=1e-4)
    assert summary["mean_iou"] == pytest.approx(0.758292, abs=1e-4)


def test_categorize_empty_dataframe():
    empty = pd.DataFrame(columns=["image", "dice", "iou", "actual_tumor_pixels", "predicted_tumor_pixels"])
    summary = categorize_segmentation_failures(empty)
    assert summary["total"] == 0
    assert summary["mean_dice"] is None
    assert summary["missed_tumor_empty_pred"] == 0


def test_all_registered_pages_exist_and_parse():
    assert len(PAGES) == 11
    for entry in PAGES:
        path = PROJECT_ROOT / entry["file"]
        assert path.exists(), f"Missing page file: {path}"
        source = path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(path))
