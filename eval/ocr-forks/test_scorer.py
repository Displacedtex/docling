"""Unit tests verifying exact-match counting and edge cases in scorer.py."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from scorer import SheetGroundTruth, SheetPrediction, score_dataset, score_sheet


def test_scorer_counts_exact_matches_on_fixed_example() -> None:
    gts = [
        SheetGroundTruth("s1", "A1.01", "3", [0.80, 0.02, 0.98, 0.98]),
        SheetGroundTruth("s2", "S2.04", "B", [0.80, 0.02, 0.98, 0.98]),
        SheetGroundTruth("s3", "M-105", "2", [0.55, 0.78, 0.98, 0.98]),
        SheetGroundTruth("s4", "E4.02", "C", [0.55, 0.78, 0.98, 0.98]),
        SheetGroundTruth("s5", "P-001", "R2", [0.02, 0.84, 0.98, 0.98]),
    ]

    preds = {
        # Exact match on both (with leading/trailing whitespace + lowercase normalization)
        "s1": SheetPrediction(
            sheet_id="s1",
            title_block_found=True,
            detected_bbox_norm=[0.81, 0.05, 0.97, 0.95],
            sheet_number=" a1.01 ",
            revision="3",
            revision_source="delta_box",
            delta_box_revision="3",
            rev_table_revision="3",
            elapsed_s=1.2,
        ),
        # Sheet number exact, revision exact via table only (delta missed)
        "s2": SheetPrediction(
            sheet_id="s2",
            title_block_found=True,
            detected_bbox_norm=[0.81, 0.05, 0.97, 0.95],
            sheet_number="S2.04",
            revision="B",
            revision_source="rev_table",
            delta_box_revision=None,
            rev_table_revision="B",
            elapsed_s=1.4,
        ),
        # Sheet number off by one char (partial match must NOT count as exact), revision exact
        "s3": SheetPrediction(
            sheet_id="s3",
            title_block_found=True,
            detected_bbox_norm=[0.56, 0.79, 0.97, 0.97],
            sheet_number="M-106",
            revision="2",
            revision_source="delta_box",
            delta_box_revision="2",
            elapsed_s=1.0,
        ),
        # Wrong zone on full sheet (no overlap with GT bbox -> title_block_found must be False)
        "s4": SheetPrediction(
            sheet_id="s4",
            title_block_found=True,
            detected_bbox_norm=[0.05, 0.05, 0.30, 0.30],
            sheet_number="E4.02",
            revision="A",
            revision_source="rev_table",
            elapsed_s=2.0,
        ),
        # Engine failure -> must increment failures and count zero matches
        "s5": SheetPrediction(
            sheet_id="s5",
            title_block_found=False,
            detected_bbox_norm=None,
            sheet_number="P-001",
            revision="R2",
            elapsed_s=0.0,
            error="engine_unavailable",
        ),
    }

    summary = score_dataset(gts, preds, mode="full")

    assert summary["total"] == 5
    assert summary["title_block_found"] == 3  # s1, s2, s3 (s4 wrong bbox, s5 failed)
    assert summary["sheet_number_exact"] == 3  # s1, s2, s4 (s3 wrong digit, s5 failed)
    assert summary["revision_exact"] == 3  # s1, s2, s3 (s4 wrong rev, s5 failed)
    assert summary["delta_box_exact"] == 2  # s1, s3 (s2 was table-only)
    assert summary["both_exact"] == 2  # s1, s2
    assert summary["failures"] == 1  # s5
    assert summary["mean_elapsed_s"] == 1.4  # (1.2 + 1.4 + 1.0 + 2.0) / 4
    assert summary["median_elapsed_s"] == 1.3  # median([1.0, 1.2, 1.4, 2.0])


def test_scorer_crop_mode_and_missing_prediction() -> None:
    gt = SheetGroundTruth("c1", "A1.01", "3", [0.8, 0.0, 1.0, 1.0])
    pred = SheetPrediction(
        sheet_id="c1",
        title_block_found=True,
        detected_bbox_norm=None,
        sheet_number="A1.01",
        revision="3",
        revision_source="delta_box",
        delta_box_revision="3",
        elapsed_s=0.5,
    )
    sc = score_sheet(gt, pred, mode="crop")
    assert sc.title_block_found is True
    assert sc.sheet_number_exact is True
    assert sc.revision_exact is True
    assert sc.delta_box_exact is True
    assert sc.both_exact is True
    assert sc.failed is False

    # Missing prediction counts as failure
    summary = score_dataset([gt], {}, mode="crop")
    assert summary["failures"] == 1
    assert summary["both_exact"] == 0


def test_extractor_handles_inline_revision_and_rotated_table() -> None:
    from extractor import extract_title_block

    inline_ocr = {
        "image_size": [2200, 1550],
        "items": [
            {"text": "PROJECT EASTBROOK", "bbox_norm": [0.25, 0.88, 0.45, 0.92]},
            {"text": "SHEET NUMBER P-001", "bbox_norm": [0.74, 0.88, 0.88, 0.94]},
            {"text": "REVISION R2", "bbox_norm": [0.90, 0.88, 0.97, 0.94]},
        ],
    }
    ext = extract_title_block(inline_ocr, mode="full")
    assert ext.title_block_found is True
    assert ext.sheet_number == "P-001"
    assert ext.revision == "R2"
    assert ext.revision_source == "delta_box"

