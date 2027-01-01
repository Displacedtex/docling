#!/usr/bin/env python3
"""Isolated CPU runner for Myna OCR (CPU-first ONNX pipeline).

Invoked inside Myna OCR's own virtual environment. Reads a JSON job spec containing
image paths and writes uniform OCR JSON results to --output.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import time
from pathlib import Path
from typing import Any

from myna_ocr import pipeline
from myna_ocr.export import page_json


def run_batch(jobs: list[dict[str, str]], models_dir: Path, threads: int) -> dict[str, Any]:
    t_init0 = time.monotonic()
    converter = pipeline.Converter(str(models_dir), threads=threads)
    init_elapsed = time.monotonic() - t_init0

    results: dict[str, Any] = {}
    for job in jobs:
        sheet_id = job["sheet_id"]
        image_path = str(job["image_path"])
        t0 = time.monotonic()
        try:
            pages = [p for _, p in converter.convert(image_path)]
            elapsed = time.monotonic() - t0
            if not pages:
                raise RuntimeError("myna-ocr returned 0 pages")
            pg = pages[0]
            pj = page_json(pg, 0)
            items: list[dict[str, Any]] = []
            for ln in pj.get("lines", []):
                txt = (ln.get("text") or "").strip()
                if not txt:
                    continue
                norm = (ln.get("box") or {}).get("norm")
                items.append(
                    {
                        "text": txt,
                        "bbox_norm": [round(float(v), 5) for v in norm] if norm else None,
                        "conf": ln.get("conf"),
                        "kind": "line",
                    }
                )
            results[sheet_id] = {
                "sheet_id": sheet_id,
                "image_size": [int(pj.get("width", 0)), int(pj.get("height", 0))],
                "rotation": pj.get("rotation", 0),
                "items": items,
                "markdown": pg.markdown,
                "elapsed_s": round(elapsed, 4),
                "error": None,
            }
        except Exception as exc:  # noqa: BLE001
            results[sheet_id] = {
                "sheet_id": sheet_id,
                "image_size": None,
                "items": [],
                "markdown": "",
                "elapsed_s": round(time.monotonic() - t0, 4),
                "error": f"{type(exc).__name__}: {exc}",
            }

    return {
        "engine": "myna-ocr",
        "engine_version": importlib.metadata.version("myna-ocr"),
        "config": {
            "script": "auto",
            "text_type": "auto",
            "device": "cpu",
            "threads": threads,
        },
        "init_elapsed_s": round(init_elapsed, 4),
        "results": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=Path, required=True)
    ap.add_argument("--models-dir", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    jobs = json.loads(args.jobs.read_text(encoding="utf-8"))
    out = run_batch(jobs, args.models_dir, args.threads)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
