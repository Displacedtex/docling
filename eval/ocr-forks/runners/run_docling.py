#!/usr/bin/env python3
"""Isolated CPU runner for Docling (StandardPdfPipeline + RapidOCR ONNX + TableFormer).

Invoked inside Docling's own virtual environment. Reads a JSON job spec containing
image paths and writes uniform OCR JSON results to --output.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
from docling.document_converter import DocumentConverter, ImageFormatOption
from docling_core.types.doc import CoordOrigin, TableItem


def _norm_bbox(bbox: Any, width: float, height: float) -> list[float] | None:
    if bbox is None or width <= 0 or height <= 0:
        return None
    if getattr(bbox, "coord_origin", None) == CoordOrigin.BOTTOMLEFT:
        tl = bbox.to_top_left_origin(page_height=height)
    else:
        tl = bbox
    x0 = max(0.0, min(1.0, float(tl.l) / width))
    y0 = max(0.0, min(1.0, float(tl.t) / height))
    x1 = max(0.0, min(1.0, float(tl.r) / width))
    y1 = max(0.0, min(1.0, float(tl.b) / height))
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return [round(x0, 5), round(y0, 5), round(x1, 5), round(y1, 5)]


def run_batch(jobs: list[dict[str, str]], artifacts_path: Path, threads: int) -> dict[str, Any]:
    t_init0 = time.monotonic()
    opts = PdfPipelineOptions(
        artifacts_path=artifacts_path,
        do_ocr=True,
        do_table_structure=True,
        ocr_options=RapidOcrOptions(
            backend="onnxruntime",
            lang=["english"],
            force_full_page_ocr=True,
        ),
        accelerator_options=AcceleratorOptions(
            num_threads=threads,
            device=AcceleratorDevice.CPU,
        ),
    )
    converter = DocumentConverter(
        format_options={InputFormat.IMAGE: ImageFormatOption(pipeline_options=opts)}
    )
    converter.initialize_pipeline(InputFormat.IMAGE)
    init_elapsed = time.monotonic() - t_init0

    results: dict[str, Any] = {}
    for job in jobs:
        sheet_id = job["sheet_id"]
        image_path = Path(job["image_path"])
        t0 = time.monotonic()
        try:
            res = converter.convert(image_path)
            elapsed = time.monotonic() - t0
            pg = res.pages[0] if res.pages else None
            w = float(pg.size.width) if pg and pg.size else 1.0
            h = float(pg.size.height) if pg and pg.size else 1.0

            items: list[dict[str, Any]] = []
            for item, _ in res.document.iterate_items():
                if isinstance(item, TableItem):
                    tbl_box = (
                        _norm_bbox(item.prov[0].bbox, w, h)
                        if getattr(item, "prov", None)
                        else None
                    )
                    for cell in item.data.table_cells:
                        txt = (cell.text or "").strip()
                        if not txt:
                            continue
                        cbox = _norm_bbox(cell.bbox, w, h) if cell.bbox is not None else tbl_box
                        items.append(
                            {
                                "text": txt,
                                "bbox_norm": cbox,
                                "conf": None,
                                "kind": "table_cell",
                            }
                        )
                else:
                    txt = (getattr(item, "text", None) or "").strip()
                    if not txt:
                        continue
                    prov = getattr(item, "prov", None) or []
                    bbox = _norm_bbox(prov[0].bbox, w, h) if prov else None
                    items.append(
                        {
                            "text": txt,
                            "bbox_norm": bbox,
                            "conf": None,
                            "kind": "text",
                        }
                    )

            results[sheet_id] = {
                "sheet_id": sheet_id,
                "image_size": [int(w), int(h)],
                "items": items,
                "markdown": res.document.export_to_markdown(),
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

    import importlib.metadata

    return {
        "engine": "docling",
        "engine_version": importlib.metadata.version("docling"),
        "config": {
            "ocr": "RapidOcrOptions(backend='onnxruntime', lang=['english'], force_full_page_ocr=True)",
            "do_table_structure": True,
            "device": "cpu",
            "threads": threads,
        },
        "init_elapsed_s": round(init_elapsed, 4),
        "results": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=Path, required=True)
    ap.add_argument("--artifacts-path", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    jobs = json.loads(args.jobs.read_text(encoding="utf-8"))
    out = run_batch(jobs, args.artifacts_path, args.threads)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
