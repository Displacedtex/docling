#!/usr/bin/env python3
"""Generate clean-room synthetic engineering/architectural drawing sheets with title blocks.

Creates 16 landscape drawing sheets (PNG), matching title-block crops (PNG),
and a ground-truth manifest (ground_truth.json) covering:
- Multiple sheet number formats (AIA dotted, hyphenated, sub-discipline, alphanumeric)
- Numeric and alphabetic revision deltas, including triangular delta markers
- Multi-row revision schedules / tables
- Right-strip, bottom-right, bottom-strip, and 90-degree rotated title blocks
- Small-text title blocks
- Degraded inputs: low contrast, Gaussian noise + skew + blur, JPEG artifacts

All project names, firms, and sheet content are synthetic and generic.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

FONT_REG_CANDIDATES = [
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
]
FONT_BOLD_CANDIDATES = [
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
]
FONT_MONO_CANDIDATES = [
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/freefont/FreeMono.ttf",
]
FONT_MONO_BOLD_CANDIDATES = [
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeMonoBold.ttf",
]


def _pick_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


@dataclass(frozen=True)
class RevisionRow:
    rev: str
    date: str
    description: str


@dataclass(frozen=True)
class SheetSpec:
    sheet_id: str
    sheet_number: str
    revision: str
    sheet_title: str
    project_name: str
    firm_name: str
    scale: str
    issue_date: str
    layout: str  # right_strip | bottom_right | bottom_strip | rotated_90_ccw
    conditions: list[str]
    revisions: list[RevisionRow]
    small_text: bool = False
    delta_style: str = "triangle"  # triangle | tight_triangle | plain | badge
    degradation: str | None = None  # None | low_contrast | noisy_skewed | jpeg_shadow


SHEET_SPECS: list[SheetSpec] = [
    SheetSpec(
        sheet_id="sheet_01",
        sheet_number="A1.01",
        revision="3",
        sheet_title="FIRST FLOOR PLAN",
        project_name="CIVIC LIBRARY ANNEX",
        firm_name="NORTHFIELD DESIGN GROUP",
        scale='1/8" = 1\'-0"',
        issue_date="2026-03-14",
        layout="right_strip",
        conditions=["clean", "aia_dotted", "numeric_rev", "rev_table", "delta_triangle"],
        revisions=[
            RevisionRow("1", "2026-01-10", "PERMIT SET"),
            RevisionRow("2", "2026-02-18", "ADDENDUM 1"),
            RevisionRow("3", "2026-03-14", "RFI-014 DOOR SWING"),
        ],
    ),
    SheetSpec(
        sheet_id="sheet_02",
        sheet_number="S2.04",
        revision="B",
        sheet_title="ROOF FRAMING PLAN",
        project_name="HARBOR TRANSIT DEPOT",
        firm_name="BRIDGEWATER STRUCTURAL",
        scale='1/4" = 1\'-0"',
        issue_date="2026-04-02",
        layout="right_strip",
        conditions=["clean", "aia_dotted", "alpha_rev", "rev_table", "delta_triangle"],
        revisions=[
            RevisionRow("A", "2026-02-01", "ISSUED FOR BID"),
            RevisionRow("B", "2026-04-02", "BEAM SIZES UPDATED"),
        ],
    ),
    SheetSpec(
        sheet_id="sheet_03",
        sheet_number="M-105",
        revision="2",
        sheet_title="HVAC DUCTWORK LEVEL 2",
        project_name="OAKRIDGE CLINIC EXPANSION",
        firm_name="SUMMIT MEP ENGINEERS",
        scale='1/8" = 1\'-0"',
        issue_date="2026-05-11",
        layout="bottom_right",
        conditions=["clean", "hyphenated", "numeric_rev", "rev_table", "delta_triangle"],
        revisions=[
            RevisionRow("0", "2026-03-01", "ISSUED FOR CONSTRUCTION"),
            RevisionRow("1", "2026-04-05", "RTU CURB COORD"),
            RevisionRow("2", "2026-05-11", "DIFFUSER SCHEDULE"),
        ],
    ),
    SheetSpec(
        sheet_id="sheet_04",
        sheet_number="E4.02",
        revision="C",
        sheet_title="ONE-LINE RISER DIAGRAM",
        project_name="MUNICIPAL WATER STATION",
        firm_name="GRIDLINE ELECTRICAL LLC",
        scale="NTS",
        issue_date="2026-06-19",
        layout="bottom_right",
        conditions=["clean", "aia_dotted", "alpha_rev", "rev_table", "tight_triangle"],
        delta_style="tight_triangle",
        revisions=[
            RevisionRow("A", "2026-04-12", "PRELIMINARY"),
            RevisionRow("B", "2026-05-20", "PANEL SCHEDULES"),
            RevisionRow("C", "2026-06-19", "GENERATOR FEEDER"),
        ],
    ),
    SheetSpec(
        sheet_id="sheet_05",
        sheet_number="C-101",
        revision="0",
        sheet_title="SITE GRADING AND DRAINAGE",
        project_name="WESTSIDE PARK PAVILION",
        firm_name="TERRACAD CIVIL INC",
        scale='1" = 30\'-0"',
        issue_date="2026-02-25",
        layout="bottom_strip",
        conditions=["clean", "hyphenated", "zero_rev", "rev_table", "plain_rev"],
        delta_style="plain",
        revisions=[
            RevisionRow("0", "2026-02-25", "ISSUED FOR PERMIT"),
        ],
    ),
    SheetSpec(
        sheet_id="sheet_06",
        sheet_number="FP-102",
        revision="4",
        sheet_title="SPRINKLER ZONE LAYOUT",
        project_name="RIVERFRONT ARCHIVE",
        firm_name="CLEARVIEW FIRE PROTECTION",
        scale='1/8" = 1\'-0"',
        issue_date="2026-07-08",
        layout="right_strip",
        conditions=["clean", "multi_letter_prefix", "numeric_rev", "rev_table", "tight_triangle"],
        delta_style="tight_triangle",
        revisions=[
            RevisionRow("1", "2026-03-10", "PERMIT"),
            RevisionRow("2", "2026-04-22", "HYDRAULIC CALC"),
            RevisionRow("3", "2026-06-01", "RISER ROOM"),
            RevisionRow("4", "2026-07-08", "HEAD SPACING"),
        ],
    ),
    SheetSpec(
        sheet_id="sheet_07",
        sheet_number="AD1.02",
        revision="D",
        sheet_title="DEMOLITION PLAN LEVEL 1",
        project_name="OLD TOWN COURTHOUSE",
        firm_name="KEYSTONE ARCHITECTURE",
        scale='3/16" = 1\'-0"',
        issue_date="2026-08-15",
        layout="right_strip",
        conditions=["clean", "subdiscipline", "alpha_rev", "rev_table", "delta_triangle"],
        revisions=[
            RevisionRow("A", "2026-05-01", "DD ISSUE"),
            RevisionRow("B", "2026-06-10", "CD ISSUE"),
            RevisionRow("C", "2026-07-19", "PERMIT COMMENTS"),
            RevisionRow("D", "2026-08-15", "PARTITION DEMO"),
        ],
    ),
    SheetSpec(
        sheet_id="sheet_08",
        sheet_number="P-001",
        revision="R2",
        sheet_title="PLUMBING SCHEDULES AND NOTES",
        project_name="EASTBROOK FIRE HOUSE",
        firm_name="CASCADE ENGINEERING",
        scale="AS NOTED",
        issue_date="2026-05-30",
        layout="bottom_strip",
        conditions=["clean", "hyphenated", "alphanum_rev", "rev_table", "badge_rev"],
        delta_style="badge",
        revisions=[
            RevisionRow("R0", "2026-03-12", "BID SET"),
            RevisionRow("R1", "2026-04-18", "FIXTURE UPDATE"),
            RevisionRow("R2", "2026-05-30", "GREASE TRAP"),
        ],
    ),
    SheetSpec(
        sheet_id="sheet_09",
        sheet_number="A2.10A",
        revision="5",
        sheet_title="EXTERIOR ELEVATIONS NORTH",
        project_name="MEADOWBROOK SCHOOL",
        firm_name="NORTHFIELD DESIGN GROUP",
        scale='1/8" = 1\'-0"',
        issue_date="2026-09-04",
        layout="rotated_90_ccw",
        conditions=["rotated_title_block", "alphanum_sheet", "numeric_rev", "rev_table", "delta_triangle"],
        revisions=[
            RevisionRow("3", "2026-07-01", "WINDOW SCHEDULE"),
            RevisionRow("4", "2026-08-03", "PARAPET HEIGHT"),
            RevisionRow("5", "2026-09-04", "LOUVER DETAIL"),
        ],
    ),
    SheetSpec(
        sheet_id="sheet_10",
        sheet_number="S-302.1",
        revision="A",
        sheet_title="FOUNDATION WALL SECTIONS",
        project_name="CENTRAL PUMP FACILITY",
        firm_name="BRIDGEWATER STRUCTURAL",
        scale='3/4" = 1\'-0"',
        issue_date="2026-04-27",
        layout="rotated_90_ccw",
        conditions=["rotated_title_block", "hyphen_dotted", "alpha_rev", "rev_table", "delta_triangle"],
        revisions=[
            RevisionRow("A", "2026-04-27", "FOOTING STEP REVISED"),
        ],
    ),
    SheetSpec(
        sheet_id="sheet_11",
        sheet_number="G0.00",
        revision="1",
        sheet_title="COVER SHEET AND INDEX",
        project_name="NORTHWAY COMMUNITY HALL",
        firm_name="KEYSTONE ARCHITECTURE",
        scale="NONE",
        issue_date="2026-06-05",
        layout="right_strip",
        conditions=["small_text", "aia_dotted", "numeric_rev", "rev_table", "delta_triangle"],
        small_text=True,
        revisions=[
            RevisionRow("0", "2026-05-01", "PERMIT"),
            RevisionRow("1", "2026-06-05", "SHEET INDEX UPDATE"),
        ],
    ),
    SheetSpec(
        sheet_id="sheet_12",
        sheet_number="ID-204",
        revision="E",
        sheet_title="INTERIOR FINISH PLAN",
        project_name="CIVIC LIBRARY ANNEX",
        firm_name="ALDER INTERIORS STUDIO",
        scale='1/4" = 1\'-0"',
        issue_date="2026-10-12",
        layout="bottom_right",
        conditions=["small_text", "hyphenated", "alpha_rev", "rev_table", "tight_triangle"],
        small_text=True,
        delta_style="tight_triangle",
        revisions=[
            RevisionRow("C", "2026-08-01", "FLOORING SPEC"),
            RevisionRow("D", "2026-09-10", "MILLWORK ELEV"),
            RevisionRow("E", "2026-10-12", "ACOUSTIC BAFFLES"),
        ],
    ),
    SheetSpec(
        sheet_id="sheet_13",
        sheet_number="L-104",
        revision="2",
        sheet_title="PLANTING AND IRRIGATION PLAN",
        project_name="WESTSIDE PARK PAVILION",
        firm_name="GREENLINE LANDSCAPE",
        scale='1" = 20\'-0"',
        issue_date="2026-07-22",
        layout="right_strip",
        conditions=["low_contrast", "degraded", "hyphenated", "numeric_rev", "rev_table"],
        degradation="low_contrast",
        revisions=[
            RevisionRow("1", "2026-06-14", "TREE PROTECTION"),
            RevisionRow("2", "2026-07-22", "DRIP ZONE REVISED"),
        ],
    ),
    SheetSpec(
        sheet_id="sheet_14",
        sheet_number="E1.08",
        revision="6",
        sheet_title="LIGHTING PLAN LEVEL 3",
        project_name="OAKRIDGE CLINIC EXPANSION",
        firm_name="GRIDLINE ELECTRICAL LLC",
        scale='1/8" = 1\'-0"',
        issue_date="2026-11-03",
        layout="right_strip",
        conditions=["noisy_skewed", "degraded", "aia_dotted", "numeric_rev", "rev_table"],
        degradation="noisy_skewed",
        revisions=[
            RevisionRow("4", "2026-09-02", "FIXTURE TYPE F2"),
            RevisionRow("5", "2026-10-08", "EMERG CIRCUITS"),
            RevisionRow("6", "2026-11-03", "DAYLIGHT SENSORS"),
        ],
    ),
    SheetSpec(
        sheet_id="sheet_15",
        sheet_number="S1.12",
        revision="F",
        sheet_title="SHEAR WALL DETAILS",
        project_name="HARBOR TRANSIT DEPOT",
        firm_name="BRIDGEWATER STRUCTURAL",
        scale='1/2" = 1\'-0"',
        issue_date="2026-11-18",
        layout="bottom_right",
        conditions=["jpeg_shadow", "degraded", "aia_dotted", "alpha_rev", "rev_table"],
        degradation="jpeg_shadow",
        revisions=[
            RevisionRow("D", "2026-09-19", "ANCHOR BOLTS"),
            RevisionRow("E", "2026-10-21", "BOUNDARY REBAR"),
            RevisionRow("F", "2026-11-18", "HOLD-DOWN PLATE"),
        ],
    ),
    SheetSpec(
        sheet_id="sheet_16",
        sheet_number="A5.03",
        revision="7",
        sheet_title="WALL SECTIONS AND DETAILS",
        project_name="RIVERFRONT ARCHIVE",
        firm_name="NORTHFIELD DESIGN GROUP",
        scale='1/2" = 1\'-0"',
        issue_date="2026-12-01",
        layout="right_strip",
        conditions=["low_contrast", "small_text", "degraded", "aia_dotted", "numeric_rev", "rev_table"],
        small_text=True,
        degradation="low_contrast",
        revisions=[
            RevisionRow("5", "2026-10-01", "VAPOR BARRIER"),
            RevisionRow("6", "2026-11-02", "FLASHING DETAIL"),
            RevisionRow("7", "2026-12-01", "ROOF DRAIN SUMP"),
        ],
    ),
]


def _draw_delta(
    draw: ImageDraw.ImageDraw,
    cx: int,
    cy: int,
    radius: int,
    rev: str,
    font: ImageFont.ImageFont,
    style: str,
    stroke: int = 2,
) -> None:
    """Draw a revision value, optionally enclosed in an engineering delta triangle."""
    if style == "triangle":
        pts = [
            (cx, cy - radius),
            (cx - int(radius * 0.98), cy + int(radius * 0.78)),
            (cx + int(radius * 0.98), cy + int(radius * 0.78)),
        ]
        draw.polygon(pts, outline=20, width=stroke)
        bbox = draw.textbbox((0, 0), rev, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text((cx - tw / 2 - bbox[0], cy - th / 2 + int(radius * 0.14) - bbox[1]), rev, fill=10, font=font)
    elif style == "tight_triangle":
        r = max(int(radius * 0.78), 16)
        pts = [
            (cx, cy - r),
            (cx - int(r * 0.92), cy + int(r * 0.72)),
            (cx + int(r * 0.92), cy + int(r * 0.72)),
        ]
        draw.polygon(pts, outline=15, width=stroke + 1)
        bbox = draw.textbbox((0, 0), rev, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text((cx - tw / 2 - bbox[0], cy - th / 2 + int(r * 0.12) - bbox[1]), rev, fill=10, font=font)
    elif style == "badge":
        draw.rectangle([cx - radius, cy - int(radius * 0.65), cx + radius, cy + int(radius * 0.65)], outline=20, width=stroke)
        bbox = draw.textbbox((0, 0), rev, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text((cx - tw / 2 - bbox[0], cy - th / 2 - bbox[1]), rev, fill=10, font=font)
    else:
        bbox = draw.textbbox((0, 0), rev, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text((cx - tw / 2 - bbox[0], cy - th / 2 - bbox[1]), rev, fill=10, font=font)


def _draw_plan_field(draw: ImageDraw.ImageDraw, area: tuple[int, int, int, int], rng: random.Random) -> None:
    """Draw synthetic CAD plan geometry, gridlines, notes, and cross-reference distractors."""
    x0, y0, x1, y1 = area
    w, h = x1 - x0, y1 - y0
    f_note = _pick_font(FONT_REG_CANDIDATES, 15)
    f_hdr = _pick_font(FONT_BOLD_CANDIDATES, 18)
    f_dim = _pick_font(FONT_MONO_CANDIDATES, 13)

    # Structural grid lines + bubbles
    cols = 4
    rows = 3
    gx_start = x0 + int(w * 0.12)
    gx_end = x0 + int(w * 0.72)
    gy_start = y0 + int(h * 0.14)
    gy_end = y0 + int(h * 0.78)
    for i in range(cols):
        gx = gx_start + int((gx_end - gx_start) * i / (cols - 1))
        draw.line([(gx, gy_start - 35), (gx, gy_end + 15)], fill=150, width=1)
        draw.ellipse([gx - 18, gy_start - 71, gx + 18, gy_start - 35], outline=40, width=2)
        draw.text((gx - 6, gy_start - 62), str(i + 1), fill=20, font=f_hdr)
    for j, label in enumerate(["A", "B", "C"][:rows]):
        gy = gy_start + int((gy_end - gy_start) * j / (rows - 1))
        draw.line([(gx_start - 35, gy), (gx_end + 25, gy)], fill=150, width=1)
        draw.ellipse([gx_start - 71, gy - 18, gx_start - 35, gy + 18], outline=40, width=2)
        draw.text((gx_start - 59, gy - 10), label, fill=20, font=f_hdr)

    # Synthetic walls / rooms
    wall_x0, wall_y0 = gx_start + 15, gy_start + 15
    wall_x1, wall_y1 = gx_end - 15, gy_end - 15
    draw.rectangle([wall_x0, wall_y0, wall_x1, wall_y1], outline=25, width=4)
    mid_x = (wall_x0 + wall_x1) // 2 + rng.randint(-30, 30)
    mid_y = (wall_y0 + wall_y1) // 2 + rng.randint(-20, 20)
    draw.line([(mid_x, wall_y0), (mid_x, wall_y1)], fill=35, width=3)
    draw.line([(wall_x0, mid_y), (wall_x1, mid_y)], fill=35, width=3)

    # Room tags and dimension strings (realistic distractors)
    rooms = [
        (wall_x0 + 40, wall_y0 + 50, "STORAGE 101", "24'-6\" x 18'-0\""),
        (mid_x + 40, wall_y0 + 50, "CORRIDOR 102", "SEE DETAIL 3/A4.01"),
        (wall_x0 + 40, mid_y + 50, "MECH ROOM 103", "REF S-100 / M-201"),
        (mid_x + 40, mid_y + 50, "LOBBY 104", "EQ. REV NOTE 9"),
    ]
    for rx, ry, title, sub in rooms:
        draw.text((rx, ry), title, fill=30, font=f_hdr)
        draw.text((rx, ry + 26), sub, fill=70, font=f_dim)

    # Dimension line across bottom of building
    dim_y = wall_y1 + 36
    draw.line([(wall_x0, dim_y), (wall_x1, dim_y)], fill=60, width=1)
    draw.line([(wall_x0, dim_y - 8), (wall_x0, dim_y + 8)], fill=60, width=2)
    draw.line([(wall_x1, dim_y - 8), (wall_x1, dim_y + 8)], fill=60, width=2)
    draw.text(((wall_x0 + wall_x1) // 2 - 45, dim_y - 20), "72'-0\" OVERALL", fill=40, font=f_dim)

    # General notes column (realistic distractors mentioning other sheet numbers)
    nx = x0 + int(w * 0.76)
    ny = y0 + int(h * 0.10)
    if x1 - nx > 230:
        draw.text((nx, ny), "GENERAL NOTES:", fill=20, font=f_hdr)
        notes = [
            "1. ALL DIMENSIONS IN FEET AND INCHES.",
            "2. COORDINATE WITH SHEET A0.01 AND S0.01.",
            "3. VERIFY FIELD CONDITIONS PRIOR TO WORK.",
            "4. DO NOT SCALE DRAWINGS. SEE DETAIL 2/A5.01.",
            "5. REFER TO SPEC SECTION 09 29 00.",
            "6. TYPICAL PARTITION TYPE P4 UNLESS NOTED.",
        ]
        for idx, line in enumerate(notes):
            draw.text((nx, ny + 30 + idx * 24), line, fill=45, font=f_note)


def _render_right_strip_tb(img: Image.Image, spec: SheetSpec, bbox: tuple[int, int, int, int]) -> None:
    """Draw a vertical right-hand AEC title block inside bbox."""
    draw = ImageDraw.Draw(img)
    x0, y0, x1, y1 = bbox
    w, h = x1 - x0, y1 - y0
    draw.rectangle([x0, y0, x1, y1], fill=255, outline=15, width=3)

    s = 0.72 if spec.small_text else 1.0
    f_lbl = _pick_font(FONT_BOLD_CANDIDATES, max(10, int(13 * s)))
    f_val = _pick_font(FONT_REG_CANDIDATES, max(11, int(18 * s)))
    f_proj = _pick_font(FONT_BOLD_CANDIDATES, max(12, int(20 * s)))
    f_tbl = _pick_font(FONT_MONO_CANDIDATES, max(10, int(13 * s)))
    f_sheet = _pick_font(FONT_BOLD_CANDIDATES, max(22, int(44 * s)))
    f_rev = _pick_font(FONT_BOLD_CANDIDATES, max(16, int(28 * s)))

    # Vertical sections
    sec_firm_end = y0 + int(h * 0.14)
    sec_proj_end = y0 + int(h * 0.28)
    sec_revtbl_end = y0 + int(h * 0.56)
    sec_meta_end = y0 + int(h * 0.70)
    sec_title_end = y0 + int(h * 0.84)

    for sy in (sec_firm_end, sec_proj_end, sec_revtbl_end, sec_meta_end, sec_title_end):
        draw.line([(x0, sy), (x1, sy)], fill=20, width=2)

    # Firm block
    draw.text((x0 + 14, y0 + 14), "ARCHITECT / ENGINEER", fill=60, font=f_lbl)
    draw.text((x0 + 14, y0 + 44), spec.firm_name, fill=10, font=f_proj)

    # Project block
    draw.text((x0 + 14, sec_firm_end + 12), "PROJECT", fill=60, font=f_lbl)
    draw.text((x0 + 14, sec_firm_end + 42), spec.project_name, fill=10, font=f_proj)

    # Revision table
    draw.text((x0 + 14, sec_proj_end + 10), "REVISION SCHEDULE", fill=20, font=f_lbl)
    hdr_y = sec_proj_end + 36
    draw.line([(x0, hdr_y), (x1, hdr_y)], fill=40, width=1)
    c1 = x0 + int(w * 0.18)
    c2 = x0 + int(w * 0.50)
    draw.line([(c1, hdr_y), (c1, sec_revtbl_end)], fill=60, width=1)
    draw.line([(c2, hdr_y), (c2, sec_revtbl_end)], fill=60, width=1)
    draw.text((x0 + 10, hdr_y + 6), "REV", fill=30, font=f_lbl)
    draw.text((c1 + 8, hdr_y + 6), "DATE", fill=30, font=f_lbl)
    draw.text((c2 + 8, hdr_y + 6), "DESCRIPTION", fill=30, font=f_lbl)
    row_y = hdr_y + 28
    draw.line([(x0, row_y), (x1, row_y)], fill=40, width=1)
    row_h = max(24, int(34 * s))
    for rev_row in spec.revisions:
        draw.text((x0 + 16, row_y + 6), rev_row.rev, fill=10, font=f_tbl)
        draw.text((c1 + 8, row_y + 6), rev_row.date, fill=10, font=f_tbl)
        draw.text((c2 + 8, row_y + 6), rev_row.description[:18], fill=10, font=f_tbl)
        row_y += row_h
        draw.line([(x0, row_y), (x1, row_y)], fill=120, width=1)

    # Metadata block
    mid_meta_x = x0 + w // 2
    mid_meta_y = (sec_revtbl_end + sec_meta_end) // 2
    draw.line([(mid_meta_x, sec_revtbl_end), (mid_meta_x, sec_meta_end)], fill=40, width=1)
    draw.line([(x0, mid_meta_y), (x1, mid_meta_y)], fill=40, width=1)
    draw.text((x0 + 12, sec_revtbl_end + 8), "DATE", fill=60, font=f_lbl)
    draw.text((x0 + 12, sec_revtbl_end + 30), spec.issue_date, fill=10, font=f_val)
    draw.text((mid_meta_x + 12, sec_revtbl_end + 8), "SCALE", fill=60, font=f_lbl)
    draw.text((mid_meta_x + 12, sec_revtbl_end + 30), spec.scale, fill=10, font=f_val)
    draw.text((x0 + 12, mid_meta_y + 8), "DRAWN BY", fill=60, font=f_lbl)
    draw.text((x0 + 12, mid_meta_y + 30), "CAD-01", fill=10, font=f_val)
    draw.text((mid_meta_x + 12, mid_meta_y + 8), "CHECKED", fill=60, font=f_lbl)
    draw.text((mid_meta_x + 12, mid_meta_y + 30), "PE-04", fill=10, font=f_val)

    # Sheet title
    draw.text((x0 + 14, sec_meta_end + 10), "SHEET TITLE", fill=60, font=f_lbl)
    draw.text((x0 + 14, sec_meta_end + 42), spec.sheet_title, fill=10, font=f_proj)

    # Bottom cell: SHEET NUMBER + REV DELTA
    rev_split_x = x0 + int(w * 0.68)
    draw.line([(rev_split_x, sec_title_end), (rev_split_x, y1)], fill=20, width=2)
    draw.text((x0 + 14, sec_title_end + 10), "SHEET NO.", fill=40, font=f_lbl)
    draw.text((x0 + 16, sec_title_end + 46), spec.sheet_number, fill=0, font=f_sheet)

    draw.text((rev_split_x + 14, sec_title_end + 10), "REV.", fill=40, font=f_lbl)
    rcx = (rev_split_x + x1) // 2
    rcy = sec_title_end + int((y1 - sec_title_end) * 0.60)
    _draw_delta(draw, rcx, rcy, max(22, int(34 * s)), spec.revision, f_rev, spec.delta_style)


def _render_bottom_right_tb(img: Image.Image, spec: SheetSpec, bbox: tuple[int, int, int, int]) -> None:
    """Draw a horizontal bottom-right corner title block inside bbox."""
    draw = ImageDraw.Draw(img)
    x0, y0, x1, y1 = bbox
    w, h = x1 - x0, y1 - y0
    draw.rectangle([x0, y0, x1, y1], fill=255, outline=15, width=3)

    s = 0.72 if spec.small_text else 1.0
    f_lbl = _pick_font(FONT_BOLD_CANDIDATES, max(10, int(13 * s)))
    f_val = _pick_font(FONT_REG_CANDIDATES, max(11, int(17 * s)))
    f_proj = _pick_font(FONT_BOLD_CANDIDATES, max(12, int(19 * s)))
    f_tbl = _pick_font(FONT_MONO_CANDIDATES, max(10, int(13 * s)))
    f_sheet = _pick_font(FONT_BOLD_CANDIDATES, max(22, int(42 * s)))
    f_rev = _pick_font(FONT_BOLD_CANDIDATES, max(16, int(26 * s)))

    col_rev = x0 + int(w * 0.42)
    col_sheet = x0 + int(w * 0.74)
    draw.line([(col_rev, y0), (col_rev, y1)], fill=20, width=2)
    draw.line([(col_sheet, y0), (col_sheet, y1)], fill=20, width=2)

    # Left column: Revision schedule
    draw.text((x0 + 12, y0 + 10), "REVISIONS", fill=20, font=f_lbl)
    hdr_y = y0 + 34
    draw.line([(x0, hdr_y), (col_rev, hdr_y)], fill=40, width=1)
    c1 = x0 + int((col_rev - x0) * 0.17)
    c2 = x0 + int((col_rev - x0) * 0.48)
    draw.line([(c1, hdr_y), (c1, y1)], fill=60, width=1)
    draw.line([(c2, hdr_y), (c2, y1)], fill=60, width=1)
    draw.text((x0 + 8, hdr_y + 5), "REV", fill=30, font=f_lbl)
    draw.text((c1 + 6, hdr_y + 5), "DATE", fill=30, font=f_lbl)
    draw.text((c2 + 6, hdr_y + 5), "NOTES", fill=30, font=f_lbl)
    ry = hdr_y + 26
    draw.line([(x0, ry), (col_rev, ry)], fill=40, width=1)
    row_h = max(22, int(32 * s))
    for rev_row in spec.revisions:
        draw.text((x0 + 14, ry + 5), rev_row.rev, fill=10, font=f_tbl)
        draw.text((c1 + 6, ry + 5), rev_row.date, fill=10, font=f_tbl)
        draw.text((c2 + 6, ry + 5), rev_row.description[:18], fill=10, font=f_tbl)
        ry += row_h
        draw.line([(x0, ry), (col_rev, ry)], fill=120, width=1)

    # Middle column: Project, Title, Date/Scale
    row1 = y0 + int(h * 0.34)
    row2 = y0 + int(h * 0.68)
    draw.line([(col_rev, row1), (col_sheet, row1)], fill=30, width=2)
    draw.line([(col_rev, row2), (col_sheet, row2)], fill=30, width=2)
    draw.text((col_rev + 10, y0 + 8), "PROJECT", fill=60, font=f_lbl)
    draw.text((col_rev + 10, y0 + 32), spec.project_name, fill=10, font=f_proj)
    draw.text((col_rev + 10, row1 + 8), "DRAWING TITLE", fill=60, font=f_lbl)
    draw.text((col_rev + 10, row1 + 32), spec.sheet_title, fill=10, font=f_val)
    draw.text((col_rev + 10, row2 + 8), f"DATE: {spec.issue_date}", fill=20, font=f_val)
    draw.text((col_rev + 10, row2 + 34), f"SCALE: {spec.scale}", fill=20, font=f_val)

    # Right column: DWG NO. + REV
    split_y = y0 + int(h * 0.56)
    draw.line([(col_sheet, split_y), (x1, split_y)], fill=20, width=2)
    draw.text((col_sheet + 12, y0 + 10), "DWG NO.", fill=40, font=f_lbl)
    draw.text((col_sheet + 14, y0 + 42), spec.sheet_number, fill=0, font=f_sheet)

    draw.text((col_sheet + 12, split_y + 10), "REV", fill=40, font=f_lbl)
    rcx = (col_sheet + x1) // 2 + 12
    rcy = split_y + int((y1 - split_y) * 0.56)
    _draw_delta(draw, rcx, rcy, max(20, int(30 * s)), spec.revision, f_rev, spec.delta_style)


def _render_bottom_strip_tb(img: Image.Image, spec: SheetSpec, bbox: tuple[int, int, int, int]) -> None:
    """Draw a full-width bottom-strip title block inside bbox."""
    draw = ImageDraw.Draw(img)
    x0, y0, x1, y1 = bbox
    w, h = x1 - x0, y1 - y0
    draw.rectangle([x0, y0, x1, y1], fill=255, outline=15, width=3)

    f_lbl = _pick_font(FONT_BOLD_CANDIDATES, 13)
    f_val = _pick_font(FONT_REG_CANDIDATES, 18)
    f_proj = _pick_font(FONT_BOLD_CANDIDATES, 20)
    f_tbl = _pick_font(FONT_MONO_CANDIDATES, 13)
    f_sheet = _pick_font(FONT_BOLD_CANDIDATES, 42)
    f_rev = _pick_font(FONT_BOLD_CANDIDATES, 28)

    c_firm = x0 + int(w * 0.22)
    c_proj = x0 + int(w * 0.46)
    c_revtbl = x0 + int(w * 0.72)
    c_sheet = x0 + int(w * 0.90)
    for cx in (c_firm, c_proj, c_revtbl, c_sheet):
        draw.line([(cx, y0), (cx, y1)], fill=20, width=2)

    draw.text((x0 + 14, y0 + 12), "ENGINEER OF RECORD", fill=60, font=f_lbl)
    draw.text((x0 + 14, y0 + 42), spec.firm_name, fill=10, font=f_proj)
    draw.text((x0 + 14, y0 + 82), f"SCALE: {spec.scale}", fill=30, font=f_val)
    draw.text((x0 + 14, y0 + 112), f"DATE: {spec.issue_date}", fill=30, font=f_val)

    draw.text((c_firm + 14, y0 + 12), "PROJECT / SHEET TITLE", fill=60, font=f_lbl)
    draw.text((c_firm + 14, y0 + 42), spec.project_name, fill=10, font=f_proj)
    draw.text((c_firm + 14, y0 + 84), spec.sheet_title, fill=20, font=f_val)

    draw.text((c_proj + 12, y0 + 10), "REVISION TABLE", fill=20, font=f_lbl)
    ry = y0 + 36
    draw.line([(c_proj, ry), (c_revtbl, ry)], fill=40, width=1)
    for rev_row in spec.revisions:
        draw.text((c_proj + 10, ry + 6), f"{rev_row.rev:<3} {rev_row.date} {rev_row.description[:14]}", fill=10, font=f_tbl)
        ry += 28
        draw.line([(c_proj, ry), (c_revtbl, ry)], fill=120, width=1)

    draw.text((c_revtbl + 14, y0 + 12), "SHEET NUMBER", fill=40, font=f_lbl)
    draw.text((c_revtbl + 14, y0 + 58), spec.sheet_number, fill=0, font=f_sheet)

    draw.text((c_sheet + 14, y0 + 12), "REVISION", fill=40, font=f_lbl)
    rcx = (c_sheet + x1) // 2
    rcy = y0 + int(h * 0.62)
    _draw_delta(draw, rcx, rcy, 32, spec.revision, f_rev, spec.delta_style)


def _render_rotated_tb(img: Image.Image, spec: SheetSpec, bbox: tuple[int, int, int, int]) -> None:
    """Draw a horizontal title block and paste it rotated 90 degrees CCW on the right edge."""
    x0, y0, x1, y1 = bbox
    target_w, target_h = x1 - x0, y1 - y0
    # Draw horizontally at (target_h x target_w), then rotate 90 CCW -> (target_w x target_h)
    panel = Image.new("L", (target_h, target_w), color=255)
    _render_bottom_strip_tb(panel, spec, (0, 0, target_h - 1, target_w - 1))
    rotated = panel.rotate(90, expand=True)
    img.paste(rotated, (x0, y0))


def _apply_degradation(img: Image.Image, mode: str, seed: int) -> Image.Image:
    """Apply realistic scan/reprographics degradations deterministically."""
    rng = random.Random(seed)
    if mode == "low_contrast":
        # Faded diazo / low-contrast photocopy look
        img = ImageEnhance.Contrast(img).enhance(0.42)
        img = ImageEnhance.Brightness(img).enhance(1.12)
        return img
    if mode == "noisy_skewed":
        # Slight scan skew + blur + monochrome speckle noise
        img = img.rotate(1.4, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=242)
        img = img.filter(ImageFilter.GaussianBlur(radius=0.75))
        px = img.load()
        w, h = img.size
        for _ in range(int(w * h * 0.012)):
            rx = rng.randrange(w)
            ry = rng.randrange(h)
            val = px[rx, ry]
            delta = rng.randint(-45, 45)
            px[rx, ry] = max(0, min(255, val + delta))
        return img
    if mode == "jpeg_shadow":
        # Subtle right-edge scanner shadow + low-quality JPEG recompression
        px = img.load()
        w, h = img.size
        for x in range(w - 180, w):
            shade = int(38 * ((x - (w - 180)) / 180.0) ** 1.5)
            for y in range(h):
                px[x, y] = max(0, px[x, y] - shade)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=28)
        buf.seek(0)
        return Image.open(buf).convert("L")
    return img


def generate_all(fixtures_dir: Path) -> dict[str, Any]:
    """Generate all synthetic sheets, title-block crops, and ground_truth.json."""
    sheets_dir = fixtures_dir / "sheets"
    crops_dir = fixtures_dir / "crops"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    width, height = 2200, 1550
    margin = 40
    records: list[dict[str, Any]] = []

    for idx, spec in enumerate(SHEET_SPECS, start=1):
        rng = random.Random(1000 + idx)
        img = Image.new("L", (width, height), color=255)
        draw = ImageDraw.Draw(img)

        # Outer drawing border
        draw.rectangle([margin, margin, width - margin, height - margin], outline=15, width=4)

        if spec.layout == "right_strip":
            tb_bbox = (width - margin - 430, margin, width - margin, height - margin)
            plan_area = (margin + 10, margin + 10, tb_bbox[0] - 10, height - margin - 10)
            _draw_plan_field(draw, plan_area, rng)
            _render_right_strip_tb(img, spec, tb_bbox)
        elif spec.layout == "bottom_right":
            tb_bbox = (width - margin - 920, height - margin - 300, width - margin, height - margin)
            plan_area = (margin + 10, margin + 10, width - margin - 10, tb_bbox[1] - 10)
            _draw_plan_field(draw, plan_area, rng)
            _render_bottom_right_tb(img, spec, tb_bbox)
        elif spec.layout == "bottom_strip":
            tb_bbox = (margin, height - margin - 210, width - margin, height - margin)
            plan_area = (margin + 10, margin + 10, width - margin - 10, tb_bbox[1] - 10)
            _draw_plan_field(draw, plan_area, rng)
            _render_bottom_strip_tb(img, spec, tb_bbox)
        elif spec.layout == "rotated_90_ccw":
            tb_bbox = (width - margin - 220, margin, width - margin, height - margin)
            plan_area = (margin + 10, margin + 10, tb_bbox[0] - 10, height - margin - 10)
            _draw_plan_field(draw, plan_area, rng)
            _render_rotated_tb(img, spec, tb_bbox)
        else:
            raise ValueError(f"Unknown layout: {spec.layout}")

        if spec.degradation:
            img = _apply_degradation(img, spec.degradation, seed=2000 + idx)

        sheet_rel = f"sheets/{spec.sheet_id}.png"
        crop_rel = f"crops/{spec.sheet_id}_tb.png"
        sheet_path = fixtures_dir / sheet_rel
        crop_path = fixtures_dir / crop_rel

        img.save(sheet_path, format="PNG", optimize=True)

        # Pad crop slightly by 8px inside bounds
        cx0 = max(0, tb_bbox[0] - 8)
        cy0 = max(0, tb_bbox[1] - 8)
        cx1 = min(width, tb_bbox[2] + 8)
        cy1 = min(height, tb_bbox[3] + 8)
        crop = img.crop((cx0, cy0, cx1, cy1))
        crop.save(crop_path, format="PNG", optimize=True)

        records.append(
            {
                "sheet_id": spec.sheet_id,
                "full_image": sheet_rel,
                "crop_image": crop_rel,
                "image_size": [width, height],
                "title_block_bbox_px": list(tb_bbox),
                "title_block_bbox_norm": [
                    round(tb_bbox[0] / width, 4),
                    round(tb_bbox[1] / height, 4),
                    round(tb_bbox[2] / width, 4),
                    round(tb_bbox[3] / height, 4),
                ],
                "sheet_number": spec.sheet_number,
                "revision": spec.revision,
                "sheet_title": spec.sheet_title,
                "project_name": spec.project_name,
                "layout": spec.layout,
                "delta_style": spec.delta_style,
                "conditions": spec.conditions,
                "revisions": [asdict(r) for r in spec.revisions],
                "full_sha256": hashlib.sha256(sheet_path.read_bytes()).hexdigest(),
                "crop_sha256": hashlib.sha256(crop_path.read_bytes()).hexdigest(),
            }
        )

    manifest = {
        "schema_version": "1.0",
        "description": "Clean-room synthetic AEC drawing sheets for title-block OCR evaluation",
        "count": len(records),
        "sheets": records,
    }
    (fixtures_dir / "ground_truth.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    fixtures_dir = Path(__file__).resolve().parent / "fixtures"
    manifest = generate_all(fixtures_dir)
    total_bytes = sum(p.stat().st_size for p in fixtures_dir.rglob("*") if p.is_file())
    print(f"Generated {manifest['count']} sheets + crops in {fixtures_dir} ({total_bytes / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()
