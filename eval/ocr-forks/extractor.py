"""Engine-agnostic title-block locator and sheet-number / revision extractor.

Operates on a uniform OCR payload produced by any engine runner:
    {
        "items": [
            {"text": "...", "bbox_norm": [x0, y0, x1, y1], "conf": 0.99, "kind": "line|cell|text"}
        ],
        "markdown": "...",
        "image_size": [w, h],
    }

All coordinates in bbox_norm are top-left normalized in [0.0, 1.0].
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

ANCHOR_PATTERNS = (
    re.compile(r"\bSHEET\b", re.I),
    re.compile(r"\bDWG\b", re.I),
    re.compile(r"\bDRAWING\b", re.I),
    re.compile(r"\bREV(?:ISION|S)?\.?\b", re.I),
    re.compile(r"\bPROJECT\b", re.I),
    re.compile(r"\bSCALE\b", re.I),
    re.compile(r"\bDATE\b", re.I),
    re.compile(r"\bDRAWN\b", re.I),
    re.compile(r"\bCHECKED\b", re.I),
    re.compile(r"\bARCHITECT\b", re.I),
    re.compile(r"\bENGINEER\b", re.I),
)

# Typical AEC sheet numbers: A1.01, S2.04, M-105, FP-102, AD1.02, P-001, A2.10A, S-302.1, G0.00, ID-204
SHEET_NUM_RE = re.compile(
    r"^(?:[A-Z]{1,3}[-.]?\d{1,3}(?:\.\d{1,2})?[A-Z]?|\d{2,3}-[A-Z])$"
)
# Non-sheet-number tokens frequently present inside title blocks
SHEET_NUM_BLOCKLIST = re.compile(
    r"^(?:CAD-\d+|PE-\d+|RFI-\d+|NO\.?|NTS|NONE|REV\.?|DATE|SCALE|\d{4}|\d{1,2})$",
    re.I,
)
# Valid single-token revision values: 0..99, A..Z, R0..R99
REV_TOKEN_RE = re.compile(r"^(?:R?\d{1,2}|[A-Z])$")
ISO_DATE_RE = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b")

SHEET_LABEL_RE = re.compile(
    r"\b(?:SHEET\s*(?:NO\.?|NUMBER|#)|DWG\.?\s*NO\.?)\b",
    re.I,
)
REV_BOX_LABEL_RE = re.compile(r"^\s*(?:REV\.?|REVISION)\s*$", re.I)
REV_TABLE_HDR_RE = re.compile(r"\b(?:REVISION\s*(?:SCHEDULE|TABLE)|REVISIONS)\b", re.I)


@dataclass
class ExtractionResult:
    title_block_found: bool
    detected_zone: str | None
    detected_bbox_norm: list[float] | None
    sheet_number: str | None
    revision: str | None
    revision_source: str | None  # "delta_box" | "rev_table" | None
    delta_box_revision: str | None
    rev_table_revision: str | None
    anchor_hits: int


def _center(bbox: list[float]) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def _aspect_dist(b1: list[float], b2: list[float], image_size: tuple[float, float]) -> float:
    """Euclidean distance between box centers scaled by image aspect ratio (normalized by max(w, h))."""
    w, h = image_size
    m = max(w, h, 1.0)
    sx, sy = w / m, h / m
    c1x, c1y = _center(b1)
    c2x, c2y = _center(b2)
    return (((c2x - c1x) * sx) ** 2 + ((c2y - c1y) * sy) ** 2) ** 0.5


def _union_bbox(items: list[dict[str, Any]]) -> list[float] | None:
    boxes = [it["bbox_norm"] for it in items if it.get("bbox_norm")]
    if not boxes:
        return None
    return [
        round(min(b[0] for b in boxes), 4),
        round(min(b[1] for b in boxes), 4),
        round(max(b[2] for b in boxes), 4),
        round(max(b[3] for b in boxes), 4),
    ]


def _count_anchor_hits(items: list[dict[str, Any]]) -> int:
    joined = " ".join(str(it.get("text", "")) for it in items)
    return sum(1 for pat in ANCHOR_PATTERNS if pat.search(joined))


def _filter_zone(items: list[dict[str, Any]], zone_box: tuple[float, float, float, float]) -> list[dict[str, Any]]:
    zx0, zy0, zx1, zy1 = zone_box
    out = []
    for it in items:
        b = it.get("bbox_norm")
        if not b:
            continue
        cx, cy = _center(b)
        if zx0 <= cx <= zx1 and zy0 <= cy <= zy1:
            out.append(it)
    return out


def _clean_token(tok: str) -> str:
    return tok.strip().strip(":;,.()[]{}|").upper()


def _clean_rev_token(tok: str) -> str:
    # Strip whitespace and explicit Unicode delta symbols only (do not strip OCR artifacts like '/')
    return tok.strip().strip("△Δ▲").strip(":;,.|").upper()


def _is_valid_sheet_number(tok: str) -> bool:
    c = _clean_token(tok)
    if not c or len(c) < 3 or len(c) > 10:
        return False
    if SHEET_NUM_BLOCKLIST.match(c):
        return False
    if not any(ch.isdigit() for ch in c) or not any(ch.isalpha() for ch in c):
        return False
    return bool(SHEET_NUM_RE.match(c))


def _is_valid_rev(tok: str) -> bool:
    c = _clean_rev_token(tok)
    if not c:
        return False
    return bool(REV_TOKEN_RE.match(c))


def _extract_sheet_number(
    tb_items: list[dict[str, Any]],
    image_size: tuple[float, float],
) -> str | None:
    # 1. Label-anchored search
    label_items = [
        it for it in tb_items
        if SHEET_LABEL_RE.search(str(it.get("text", "")))
        and "TITLE" not in str(it.get("text", "")).upper()
        and "INDEX" not in str(it.get("text", "")).upper()
    ]

    for lbl in label_items:
        txt = str(lbl.get("text", ""))
        after = SHEET_LABEL_RE.split(txt, maxsplit=1)[-1]
        for raw_tok in re.split(r"[\s|]+", after):
            if _is_valid_sheet_number(raw_tok):
                return _clean_token(raw_tok)

    if label_items:
        best_cand: tuple[float, str] | None = None
        for lbl in label_items:
            lb = lbl.get("bbox_norm")
            if not lb:
                continue
            lcx, lcy = _center(lb)
            for it in tb_items:
                if it is lbl:
                    continue
                ib = it.get("bbox_norm")
                if not ib:
                    continue
                icx, icy = _center(ib)
                dx = icx - lcx
                dy = icy - lcy
                dist = _aspect_dist(lb, ib, image_size)
                if dist > 0.25:
                    continue
                penalty = 0.0 if (dy >= -0.05 and dx >= -0.10) else 0.08
                for raw_tok in re.split(r"[\s|]+", str(it.get("text", ""))):
                    if _is_valid_sheet_number(raw_tok):
                        score = dist + penalty
                        if best_cand is None or score < best_cand[0]:
                            best_cand = (score, _clean_token(raw_tok))
        if best_cand is not None:
            return best_cand[1]

    # 2. Fallback: standalone sheet-number token inside title block
    candidates: list[tuple[float, str]] = []
    for it in tb_items:
        txt = str(it.get("text", "")).strip()
        if ISO_DATE_RE.search(txt):
            continue
        b = it.get("bbox_norm") or [0.0, 0.0, 0.0, 0.0]
        height = max(b[3] - b[1], b[2] - b[0])
        cx, cy = _center(b)
        tokens = [t for t in re.split(r"[\s|]+", txt) if t]
        if len(tokens) > 3:
            continue
        for raw_tok in tokens:
            if _is_valid_sheet_number(raw_tok):
                priority = (1.0 if len(tokens) == 1 else 0.5) + height * 2.0 + 0.3 * (cx + cy)
                candidates.append((priority, _clean_token(raw_tok)))
    if candidates:
        candidates.sort(key=lambda pair: pair[0], reverse=True)
        return candidates[0][1]
    return None


def _extract_rev_from_table(
    tb_items: list[dict[str, Any]],
    image_size: tuple[float, float],
) -> str | None:
    """Find revision rows paired with ISO dates (upright or 90-deg CCW rotated) and return latest."""
    dated_rows: list[tuple[str, float, str]] = []  # (iso_date, order_coord, rev)

    # Case A: Same item contains both rev token and ISO date (e.g. "3  2026-03-14  LOUVER DETAIL")
    for it in tb_items:
        txt = str(it.get("text", "")).strip()
        m_date = ISO_DATE_RE.search(txt)
        if not m_date:
            continue
        prefix = txt[: m_date.start()].strip()
        if prefix:
            toks = [t for t in re.split(r"[\s|]+", prefix) if t]
            if toks and _is_valid_rev(toks[-1]):
                b = it.get("bbox_norm") or [0.0, 0.0, 0.0, 0.0]
                dated_rows.append((m_date.group(0), _center(b)[1], _clean_rev_token(toks[-1])))

    date_items = [it for it in tb_items if ISO_DATE_RE.search(str(it.get("text", ""))) and it.get("bbox_norm")]
    for d_it in date_items:
        d_txt = str(d_it.get("text", ""))
        m_date = ISO_DATE_RE.search(d_txt)
        if not m_date:
            continue
        db = d_it["bbox_norm"]
        dcx, dcy = _center(db)
        dw = max(db[2] - db[0], 0.01)
        dh = max(db[3] - db[1], 0.01)

        # Case B1: Upright table — rev cell on same horizontal row, strictly left of date cell
        best_left: tuple[float, str] | None = None
        # Case B2: 90-deg CCW rotated table — rev cell in same vertical column, below date cell
        best_below: tuple[float, str] | None = None

        for it in tb_items:
            if it is d_it or not it.get("bbox_norm"):
                continue
            txt = str(it.get("text", "")).strip()
            if not _is_valid_rev(txt):
                continue
            ib = it["bbox_norm"]
            icx, icy = _center(ib)
            dist = _aspect_dist(db, ib, image_size)

            if abs(icy - dcy) <= max(dh * 1.4, 0.018) and 0.0 < (dcx - icx) <= 0.40 and dist <= 0.25:
                if best_left is None or dist < best_left[0]:
                    best_left = (dist, _clean_rev_token(txt))
            elif abs(icx - dcx) <= max(dw * 1.4, 0.03) and 0.0 < (icy - dcy) <= 0.20 and dist <= 0.20:
                if best_below is None or dist < best_below[0]:
                    best_below = (dist, _clean_rev_token(txt))

        if best_left is not None:
            dated_rows.append((m_date.group(0), dcy, best_left[1]))
        elif best_below is not None:
            dated_rows.append((m_date.group(0), dcx, best_below[1]))

    if not dated_rows:
        return None
    dated_rows.sort(key=lambda r: (r[0], r[1]))
    return dated_rows[-1][2]


def _extract_rev_from_delta_box(
    tb_items: list[dict[str, Any]],
    sheet_number: str | None,
    image_size: tuple[float, float],
) -> str | None:
    """Find the revision printed in the dedicated REV / REVISION delta box."""
    date_hdrs = [
        it for it in tb_items
        if re.fullmatch(r"\s*DATE\s*", str(it.get("text", "")), re.I) and it.get("bbox_norm")
    ]
    rev_labels: list[dict[str, Any]] = []
    for it in tb_items:
        txt = str(it.get("text", "")).strip()
        if not it.get("bbox_norm"):
            continue
        is_rev_lbl = bool(REV_BOX_LABEL_RE.match(txt)) or bool(
            re.search(r"\bREV(?:ISION)?\.?\b", txt, re.I)
            and not REV_TABLE_HDR_RE.search(txt)
            and not ISO_DATE_RE.search(txt)
            and len(txt) <= 24
        )
        if not is_rev_lbl:
            continue
        ib = it["bbox_norm"]
        icx, icy = _center(ib)
        is_table_col_hdr = False
        for dh in date_hdrs:
            db = dh["bbox_norm"]
            dcx, dcy = _center(db)
            if abs(icy - dcy) <= 0.025 and 0.0 < (dcx - icx) <= 0.35:
                is_table_col_hdr = True
                break
        if not is_table_col_hdr:
            rev_labels.append(it)

    if not rev_labels:
        return None

    for lbl in rev_labels:
        txt = str(lbl.get("text", ""))
        m = re.search(r"\bREV(?:ISION)?\.?\s*[:#-]?\s*([A-Z0-9△Δ]{1,4})\b", txt, re.I)
        if m and _is_valid_rev(m.group(1)):
            return _clean_rev_token(m.group(1))

    best: tuple[float, str] | None = None
    for lbl in rev_labels:
        lb = lbl["bbox_norm"]
        lcx, lcy = _center(lb)
        for it in tb_items:
            if it is lbl or not it.get("bbox_norm"):
                continue
            txt = str(it.get("text", "")).strip()
            if sheet_number and _clean_token(txt) == sheet_number:
                continue
            if not _is_valid_rev(txt):
                continue
            ib = it["bbox_norm"]
            icx, icy = _center(ib)
            dx = icx - lcx
            dy = icy - lcy
            dist = _aspect_dist(lb, ib, image_size)
            if dist > 0.22:
                continue
            if dy < -0.06 and dx < -0.06:
                continue
            if best is None or dist < best[0]:
                best = (dist, _clean_rev_token(txt))
    return best[1] if best is not None else None


def extract_title_block(ocr_result: dict[str, Any], mode: str) -> ExtractionResult:
    """Locate the title block and extract sheet number and revision.

    Args:
        ocr_result: Uniform engine output with 'items' list and optional 'image_size'.
        mode: 'crop' (input is already the title block) or 'full' (full drawing sheet).
    """
    items: list[dict[str, Any]] = ocr_result.get("items") or []
    raw_size = ocr_result.get("image_size") or [1000, 1000]
    image_size = (float(raw_size[0] or 1000), float(raw_size[1] or 1000))

    if not items:
        return ExtractionResult(
            title_block_found=False,
            detected_zone=None,
            detected_bbox_norm=None,
            sheet_number=None,
            revision=None,
            revision_source=None,
            delta_box_revision=None,
            rev_table_revision=None,
            anchor_hits=0,
        )

    if mode == "crop":
        tb_items = items
        anchor_hits = _count_anchor_hits(tb_items)
        zone_name = "crop"
        found = anchor_hits >= 2
    elif mode == "full":
        candidate_zones = [
            ("right_strip", (0.78, 0.0, 1.0, 1.0)),
            ("bottom_right", (0.54, 0.75, 1.0, 1.0)),
            ("bottom_strip", (0.0, 0.80, 1.0, 1.0)),
        ]
        scored: list[tuple[int, int, str, list[dict[str, Any]]]] = []
        for name, box in candidate_zones:
            z_items = _filter_zone(items, box)
            hits = _count_anchor_hits(z_items)
            scored.append((hits, len(z_items), name, z_items))
        scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
        best_hits, _, best_name, best_items = scored[0]
        anchor_hits = best_hits
        zone_name = best_name if best_hits >= 2 else None
        tb_items = best_items if best_hits >= 2 else []
        found = best_hits >= 2
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    if not tb_items:
        return ExtractionResult(
            title_block_found=False,
            detected_zone=None,
            detected_bbox_norm=None,
            sheet_number=None,
            revision=None,
            revision_source=None,
            delta_box_revision=None,
            rev_table_revision=None,
            anchor_hits=anchor_hits,
        )

    sheet_num = _extract_sheet_number(tb_items, image_size)
    delta_rev = _extract_rev_from_delta_box(tb_items, sheet_num, image_size)
    table_rev = _extract_rev_from_table(tb_items, image_size)

    if delta_rev is not None:
        final_rev = delta_rev
        rev_source = "delta_box"
    elif table_rev is not None:
        final_rev = table_rev
        rev_source = "rev_table"
    else:
        final_rev = None
        rev_source = None

    return ExtractionResult(
        title_block_found=found,
        detected_zone=zone_name,
        detected_bbox_norm=_union_bbox(tb_items),
        sheet_number=sheet_num,
        revision=final_rev,
        revision_source=rev_source,
        delta_box_revision=delta_rev,
        rev_table_revision=table_rev,
        anchor_hits=anchor_hits,
    )
