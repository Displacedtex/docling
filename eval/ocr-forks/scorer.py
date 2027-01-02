"""Deterministic scorer for title-block OCR evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from statistics import median
from typing import Any


@dataclass(frozen=True)
class SheetGroundTruth:
    sheet_id: str
    sheet_number: str
    revision: str
    title_block_bbox_norm: list[float]


@dataclass(frozen=True)
class SheetPrediction:
    sheet_id: str
    title_block_found: bool
    detected_bbox_norm: list[float] | None
    sheet_number: str | None
    revision: str | None
    revision_source: str | None = None
    delta_box_revision: str | None = None
    rev_table_revision: str | None = None
    elapsed_s: float = 0.0
    error: str | None = None


@dataclass(frozen=True)
class SheetScore:
    sheet_id: str
    title_block_found: bool
    sheet_number_exact: bool
    revision_exact: bool
    delta_box_exact: bool
    both_exact: bool
    elapsed_s: float
    failed: bool
    error: str | None
    expected_sheet_number: str
    predicted_sheet_number: str | None
    expected_revision: str
    predicted_revision: str | None
    revision_source: str | None


def normalize_field(value: str | None) -> str:
    if value is None:
        return ""
    return value.strip().upper()


def boxes_overlap_ratio(pred_box: list[float] | None, gt_box: list[float]) -> float:
    """Intersection area divided by pred_box area (precision of detected box against GT)."""
    if not pred_box or len(pred_box) != 4 or len(gt_box) != 4:
        return 0.0
    ix0 = max(pred_box[0], gt_box[0])
    iy0 = max(pred_box[1], gt_box[1])
    ix1 = min(pred_box[2], gt_box[2])
    iy1 = min(pred_box[3], gt_box[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    pred_area = max((pred_box[2] - pred_box[0]) * (pred_box[3] - pred_box[1]), 1e-9)
    return inter / pred_area


def score_sheet(gt: SheetGroundTruth, pred: SheetPrediction, mode: str) -> SheetScore:
    """Score a single sheet prediction against ground truth using exact matches."""
    failed = pred.error is not None
    if failed:
        return SheetScore(
            sheet_id=gt.sheet_id,
            title_block_found=False,
            sheet_number_exact=False,
            revision_exact=False,
            delta_box_exact=False,
            both_exact=False,
            elapsed_s=pred.elapsed_s,
            failed=True,
            error=pred.error,
            expected_sheet_number=gt.sheet_number,
            predicted_sheet_number=None,
            expected_revision=gt.revision,
            predicted_revision=None,
            revision_source=None,
        )

    if mode == "full":
        overlap = boxes_overlap_ratio(pred.detected_bbox_norm, gt.title_block_bbox_norm)
        tb_found = bool(pred.title_block_found and overlap >= 0.20)
    elif mode == "crop":
        tb_found = bool(pred.title_block_found)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    exp_sn = normalize_field(gt.sheet_number)
    pred_sn = normalize_field(pred.sheet_number)
    exp_rev = normalize_field(gt.revision)
    pred_rev = normalize_field(pred.revision)
    pred_delta = normalize_field(pred.delta_box_revision)

    sn_exact = bool(exp_sn) and (pred_sn == exp_sn)
    rev_exact = bool(exp_rev) and (pred_rev == exp_rev)
    delta_exact = bool(exp_rev) and (pred_delta == exp_rev)

    return SheetScore(
        sheet_id=gt.sheet_id,
        title_block_found=tb_found,
        sheet_number_exact=sn_exact,
        revision_exact=rev_exact,
        delta_box_exact=delta_exact,
        both_exact=sn_exact and rev_exact,
        elapsed_s=pred.elapsed_s,
        failed=False,
        error=None,
        expected_sheet_number=gt.sheet_number,
        predicted_sheet_number=pred.sheet_number,
        expected_revision=gt.revision,
        predicted_revision=pred.revision,
        revision_source=pred.revision_source,
    )


def score_dataset(
    ground_truths: list[SheetGroundTruth],
    predictions: dict[str, SheetPrediction],
    mode: str,
) -> dict[str, Any]:
    """Score a full set of predictions and return aggregate counts, rates, and timings."""
    per_sheet: list[SheetScore] = []
    for gt in ground_truths:
        pred = predictions.get(
            gt.sheet_id,
            SheetPrediction(
                sheet_id=gt.sheet_id,
                title_block_found=False,
                detected_bbox_norm=None,
                sheet_number=None,
                revision=None,
                elapsed_s=0.0,
                error="missing_prediction",
            ),
        )
        per_sheet.append(score_sheet(gt, pred, mode=mode))

    n = len(per_sheet)
    tb_count = sum(1 for s in per_sheet if s.title_block_found)
    sn_count = sum(1 for s in per_sheet if s.sheet_number_exact)
    rev_count = sum(1 for s in per_sheet if s.revision_exact)
    delta_count = sum(1 for s in per_sheet if s.delta_box_exact)
    both_count = sum(1 for s in per_sheet if s.both_exact)
    fail_count = sum(1 for s in per_sheet if s.failed)
    times = [s.elapsed_s for s in per_sheet if not s.failed]

    return {
        "mode": mode,
        "total": n,
        "title_block_found": tb_count,
        "sheet_number_exact": sn_count,
        "revision_exact": rev_count,
        "delta_box_exact": delta_count,
        "both_exact": both_count,
        "failures": fail_count,
        "title_block_found_rate": round(tb_count / n, 4) if n else 0.0,
        "sheet_number_exact_rate": round(sn_count / n, 4) if n else 0.0,
        "revision_exact_rate": round(rev_count / n, 4) if n else 0.0,
        "delta_box_exact_rate": round(delta_count / n, 4) if n else 0.0,
        "both_exact_rate": round(both_count / n, 4) if n else 0.0,
        "mean_elapsed_s": round(sum(times) / len(times), 4) if times else None,
        "median_elapsed_s": round(median(times), 4) if times else None,
        "total_elapsed_s": round(sum(times), 4) if times else 0.0,
        "per_sheet": [asdict(s) for s in per_sheet],
    }
