#!/usr/bin/env python3
"""Verify deterministic repeatability between two evaluation runs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCORE_KEYS = (
    "total",
    "title_block_found",
    "sheet_number_exact",
    "revision_exact",
    "delta_box_exact",
    "both_exact",
    "failures",
)


def compare_runs(r1: dict[str, Any], r2: dict[str, Any]) -> list[str]:
    diffs: list[str] = []
    if set(r1["engines"].keys()) != set(r2["engines"].keys()):
        return [f"Engine sets differ: {set(r1['engines'])} vs {set(r2['engines'])}"]

    for eng in sorted(r1["engines"].keys()):
        m1_all = r1["engines"][eng]["modes"]
        m2_all = r2["engines"][eng]["modes"]
        if set(m1_all.keys()) != set(m2_all.keys()):
            diffs.append(f"{eng}: mode sets differ")
            continue
        for mode in sorted(m1_all.keys()):
            m1, m2 = m1_all[mode], m2_all[mode]
            for k in SCORE_KEYS:
                if m1[k] != m2[k]:
                    diffs.append(f"{eng}/{mode}.{k}: {m1[k]} != {m2[k]}")
            p1 = {s["sheet_id"]: s for s in m1["per_sheet"]}
            p2 = {s["sheet_id"]: s for s in m2["per_sheet"]}
            for sid in sorted(p1.keys()):
                for field in (
                    "title_block_found",
                    "sheet_number_exact",
                    "revision_exact",
                    "delta_box_exact",
                    "both_exact",
                    "failed",
                    "predicted_sheet_number",
                    "predicted_revision",
                    "revision_source",
                ):
                    if p1[sid][field] != p2[sid][field]:
                        diffs.append(
                            f"{eng}/{mode}/{sid}.{field}: {p1[sid][field]!r} != {p2[sid][field]!r}"
                        )
    return diffs


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify two benchmark runs produce identical scores.")
    ap.add_argument("run1", type=Path)
    ap.add_argument("run2", type=Path)
    args = ap.parse_args()

    r1 = json.loads(args.run1.read_text(encoding="utf-8"))
    r2 = json.loads(args.run2.read_text(encoding="utf-8"))
    diffs = compare_runs(r1, r2)
    if diffs:
        print(f"REPEATABILITY MISMATCH ({len(diffs)} diffs):", file=sys.stderr)
        for d in diffs:
            print(f"  - {d}", file=sys.stderr)
        return 1

    print("REPEATABILITY OK: 100% identical scores and per-sheet predictions across Run 1 and Run 2.")
    for eng in ("docling", "myna-ocr", "dt-ocr"):
        if eng not in r1["engines"]:
            continue
        for mode in ("crop", "full"):
            if mode not in r1["engines"][eng]["modes"]:
                continue
            t1 = r1["engines"][eng]["modes"][mode]["mean_elapsed_s"]
            t2 = r2["engines"][eng]["modes"][mode]["mean_elapsed_s"]
            print(f"  {eng:<10} {mode:<5} mean_s: run1={t1} run2={t2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
