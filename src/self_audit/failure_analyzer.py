"""
src/self_audit/failure_analyzer.py
Real evaluation artifact loader and failure categorization helper.

NEVER fabricates missing metrics or confusion matrices.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional
import json

import pandas as pd


PROJECT_ROOT = Path(__file__).parent.parent.parent
DEFAULT_UNET_METRICS_CSV = PROJECT_ROOT / "project_results" / "unet_test_metrics.csv"
DEFAULT_CLF_PREDICTIONS_CSV = PROJECT_ROOT / "project_results" / "classifier_test_predictions.csv"
DEFAULT_CLF_SUMMARY_JSON = PROJECT_ROOT / "project_results" / "classifier_eval_summary.json"


def load_classifier_predictions_csv(csv_path: Optional[Path] = None) -> Optional[pd.DataFrame]:
    """Load real EfficientNet-B0 per-sample test predictions CSV, returning None if absent."""
    path = Path(csv_path) if csv_path else DEFAULT_CLF_PREDICTIONS_CSV
    if not path.exists():
        return None
    df = pd.read_csv(path)
    required = {"image", "true_class", "pred_class", "correct", "confidence"}
    if not required.issubset(df.columns):
        raise ValueError(f"Classifier CSV missing columns: {sorted(required - set(df.columns))}")
    return df


def load_classifier_eval_summary(json_path: Optional[Path] = None) -> Optional[dict]:
    """Load real EfficientNet-B0 evaluation summary JSON, returning None if absent."""
    path = Path(json_path) if json_path else DEFAULT_CLF_SUMMARY_JSON
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_unet_metrics_csv(csv_path: Optional[Path] = None) -> Optional[pd.DataFrame]:
    """Load real U-Net test evaluation metrics CSV, returning None if absent."""
    path = Path(csv_path) if csv_path else DEFAULT_UNET_METRICS_CSV
    if not path.exists():
        return None
    df = pd.read_csv(path)
    required = {"image", "dice", "iou", "actual_tumor_pixels", "predicted_tumor_pixels"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV missing required columns: {sorted(required - set(df.columns))}")
    return df


def categorize_segmentation_failures(
    df: pd.DataFrame,
    low_dice_threshold: float = 0.50,
    critical_dice_threshold: float = 0.20,
) -> dict:
    """
    Categorize real segmentation rows into mutually informative failure buckets.
    """
    total = int(len(df))
    if total == 0:
        return {
            "total": 0,
            "mean_dice": None,
            "mean_iou": None,
            "median_dice": None,
            "missed_tumor_empty_pred": 0,
            "critical_low_dice": 0,
            "moderate_low_dice": 0,
            "acceptable": 0,
            "worst_cases": df.copy(),
        }

    missed = df[(df["actual_tumor_pixels"] > 0) & (df["predicted_tumor_pixels"] == 0)]
    critical = df[df["dice"] < critical_dice_threshold]
    moderate = df[(df["dice"] >= critical_dice_threshold) & (df["dice"] < low_dice_threshold)]
    acceptable = df[df["dice"] >= low_dice_threshold]
    worst = df.sort_values("dice", ascending=True).head(25).reset_index(drop=True)

    return {
        "total": total,
        "mean_dice": float(df["dice"].mean()),
        "mean_iou": float(df["iou"].mean()),
        "median_dice": float(df["dice"].median()),
        "missed_tumor_empty_pred": int(len(missed)),
        "critical_low_dice": int(len(critical)),
        "moderate_low_dice": int(len(moderate)),
        "acceptable": int(len(acceptable)),
        "worst_cases": worst,
    }
