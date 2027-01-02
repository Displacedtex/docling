#!/usr/bin/env python3
"""End-to-end OCR forks evaluation harness.

Runs each engine in its own isolated virtual environment on both title-block crops
and full drawing sheets, extracts sheet number and revision with the shared
engine-agnostic extractor, scores exact matches, and writes structured results.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from extractor import extract_title_block
from scorer import SheetGroundTruth, SheetPrediction, score_dataset

HERE = Path(__file__).resolve().parent


def _load_ground_truth(fixtures_dir: Path) -> tuple[list[dict[str, Any]], list[SheetGroundTruth]]:
    manifest = json.loads((fixtures_dir / "ground_truth.json").read_text(encoding="utf-8"))
    raw_sheets = manifest["sheets"]
    gts = [
        SheetGroundTruth(
            sheet_id=s["sheet_id"],
            sheet_number=s["sheet_number"],
            revision=s["revision"],
            title_block_bbox_norm=s["title_block_bbox_norm"],
        )
        for s in raw_sheets
    ]
    return raw_sheets, gts


def _invoke_runner(cmd: list[str]) -> dict[str, Any]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Runner failed (exit {proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    out_idx = cmd.index("--output") + 1
    return json.loads(Path(cmd[out_idx]).read_text(encoding="utf-8"))


def evaluate_engine(
    engine: str,
    python_bin: Path,
    extra_args: list[str],
    fixtures_dir: Path,
    raw_sheets: list[dict[str, Any]],
    gts: list[SheetGroundTruth],
    modes: list[str],
) -> dict[str, Any]:
    runner_map = {
        "docling": HERE / "runners" / "run_docling.py",
        "myna-ocr": HERE / "runners" / "run_myna.py",
        "dt-ocr": HERE / "runners" / "run_dtocr.py",
    }
    runner_script = runner_map[engine]
    engine_summary: dict[str, Any] = {"engine": engine, "modes": {}}

    with tempfile.TemporaryDirectory(prefix=f"eval-{engine}-") as tmp:
        tmp_dir = Path(tmp)
        for mode in modes:
            img_key = "crop_image" if mode == "crop" else "full_image"
            jobs = [
                {
                    "sheet_id": s["sheet_id"],
                    "image_path": str((fixtures_dir / s[img_key]).resolve()),
                }
                for s in raw_sheets
            ]
            jobs_file = tmp_dir / f"jobs_{mode}.json"
            out_file = tmp_dir / f"raw_{mode}.json"
            jobs_file.write_text(json.dumps(jobs, indent=2), encoding="utf-8")

            cmd = [
                str(python_bin),
                str(runner_script),
                "--jobs",
                str(jobs_file),
                "--output",
                str(out_file),
                *extra_args,
            ]
            raw_out = _invoke_runner(cmd)
            engine_summary["engine_version"] = raw_out.get("engine_version")
            engine_summary["config"] = raw_out.get("config")

            preds: dict[str, SheetPrediction] = {}
            extractions: dict[str, Any] = {}
            for s in raw_sheets:
                sid = s["sheet_id"]
                rec = raw_out["results"][sid]
                if rec.get("error"):
                    preds[sid] = SheetPrediction(
                        sheet_id=sid,
                        title_block_found=False,
                        detected_bbox_norm=None,
                        sheet_number=None,
                        revision=None,
                        elapsed_s=float(rec.get("elapsed_s") or 0.0),
                        error=rec["error"],
                    )
                    extractions[sid] = {"error": rec["error"], "item_count": 0}
                else:
                    ext = extract_title_block(rec, mode=mode)
                    preds[sid] = SheetPrediction(
                        sheet_id=sid,
                        title_block_found=ext.title_block_found,
                        detected_bbox_norm=ext.detected_bbox_norm,
                        sheet_number=ext.sheet_number,
                        revision=ext.revision,
                        revision_source=ext.revision_source,
                        delta_box_revision=ext.delta_box_revision,
                        rev_table_revision=ext.rev_table_revision,
                        elapsed_s=float(rec.get("elapsed_s") or 0.0),
                        error=None,
                    )
                    extractions[sid] = {
                        **asdict(ext),
                        "item_count": len(rec.get("items") or []),
                        "raw_items_sample": [
                            {"text": it["text"], "bbox_norm": it["bbox_norm"]}
                            for it in (rec.get("items") or [])
                        ],
                    }

            scored = score_dataset(gts, preds, mode=mode)
            scored["init_elapsed_s"] = raw_out.get("init_elapsed_s")
            scored["extractions"] = extractions
            engine_summary["modes"][mode] = scored

    return engine_summary


def _print_summary(report: dict[str, Any]) -> None:
    print(f"\n=== Evaluation Summary ({report['run_label']}) ===")
    header = (
        f"{'Engine':<10} {'Mode':<6} {'TB Found':<10} {'Sheet# Exact':<14} "
        f"{'Rev Exact':<11} {'Delta Exact':<13} {'Both Exact':<12} {'Fail':<6} {'Mean s/sh':<10}"
    )
    print(header)
    print("-" * len(header))
    for eng_name, eng_data in report["engines"].items():
        for mode, m in eng_data["modes"].items():
            n = m["total"]
            mean_s = f"{m['mean_elapsed_s']:.2f}s" if m["mean_elapsed_s"] is not None else "N/A"
            print(
                f"{eng_name:<10} {mode:<6} "
                f"{m['title_block_found']}/{n:<7} "
                f"{m['sheet_number_exact']}/{n:<11} "
                f"{m['revision_exact']}/{n:<8} "
                f"{m['delta_box_exact']}/{n:<10} "
                f"{m['both_exact']}/{n:<9} "
                f"{m['failures']:<6} {mean_s:<10}"
            )


def main() -> None:
    ap = argparse.ArgumentParser(description="Run CPU OCR fork evaluation on title-block fixtures.")
    ap.add_argument("--fixtures-dir", type=Path, default=HERE / "fixtures")
    ap.add_argument("--docling-python", type=Path, required=True)
    ap.add_argument("--docling-artifacts", type=Path, required=True)
    ap.add_argument("--myna-python", type=Path, required=True)
    ap.add_argument("--myna-models", type=Path, required=True)
    ap.add_argument("--dtocr-python", type=Path, required=True)
    ap.add_argument("--dtocr-layout-model", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--modes", nargs="+", default=["crop", "full"], choices=["crop", "full"])
    ap.add_argument("--run-label", default="run1")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    raw_sheets, gts = _load_ground_truth(args.fixtures_dir)
    engines_spec = [
        (
            "docling",
            args.docling_python,
            ["--artifacts-path", str(args.docling_artifacts), "--threads", str(args.threads)],
        ),
        (
            "myna-ocr",
            args.myna_python,
            ["--models-dir", str(args.myna_models), "--threads", str(args.threads)],
        ),
        (
            "dt-ocr",
            args.dtocr_python,
            (["--layout-model", str(args.dtocr_layout_model)] if args.dtocr_layout_model else []),
        ),
    ]

    report: dict[str, Any] = {
        "run_label": args.run_label,
        "sheet_count": len(gts),
        "threads": args.threads,
        "engines": {},
    }
    for name, py_bin, extra in engines_spec:
        report["engines"][name] = evaluate_engine(
            engine=name,
            python_bin=py_bin,
            extra_args=extra,
            fixtures_dir=args.fixtures_dir,
            raw_sheets=raw_sheets,
            gts=gts,
            modes=args.modes,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _print_summary(report)


if __name__ == "__main__":
    main()
