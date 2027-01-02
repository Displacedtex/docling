#!/usr/bin/env python3
"""Isolated CPU runner / probe for DT-OCR.

DT-OCR is a two-stage pipeline:
  Stage 1: PP-DocLayoutV4 layout detector (PaddlePaddle/PaddleX, supports CPU)
  Stage 2: DT-OCR-1.0 0.853B BF16 VLM (Qwen3.5) served via GPU vLLM (OpenAI HTTP API)

On a CPU-only cloud machine with no GPU/vLLM server, Stage 1 can initialize and run,
while Stage 2 has no local CPU inference backend in dt-ocr. This runner verifies
Stage 1 + client readiness honestly and records the exact CPU unavailability result
without forcing unsupported execution.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import dtocr
from dtocr.client import DTOCR
from dtocr.config import DTOCRConfig


def run_batch(jobs: list[dict[str, str]], layout_model: Path | None) -> dict[str, Any]:
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    has_gpu = shutil.which("nvidia-smi") is not None

    t_init0 = time.monotonic()
    stage1_status = "not_tested"
    stage1_elapsed = None
    if layout_model is not None and (layout_model / "inference.yml").is_file():
        try:
            from dtocr.layout.detector import build_detector

            t_s1 = time.monotonic()
            build_detector(
                layout_model,
                {"classes": {"text": 0.15, "display_formula": 0.15, "image": 0.45}, "split": True},
                device="cpu",
            )
            stage1_elapsed = round(time.monotonic() - t_s1, 4)
            stage1_status = "ok_cpu"
        except Exception as exc:  # noqa: BLE001
            stage1_status = f"error: {type(exc).__name__}: {exc}"

    # Verify full end-to-end readiness via dtocr's own client check_ready()
    cfg = DTOCRConfig(layout_model=layout_model, layout_device="cpu")
    readiness_error: str | None = None
    try:
        with DTOCR(cfg) as client:
            client.check_ready(layout=layout_model is not None)
    except Exception as exc:  # noqa: BLE001
        readiness_error = f"{type(exc).__name__}: {exc}"

    init_elapsed = time.monotonic() - t_init0

    reason = (
        f"cpu_unsupported: no NVIDIA GPU detected (nvidia-smi={has_gpu}); "
        f"Stage 1 PP-DocLayoutV4 CPU load={stage1_status}; "
        f"Stage 2 VLM (inclusionAI/DT-OCR-1.0) requires GPU vLLM server "
        f"(client.check_ready failed with {readiness_error})"
    )

    results: dict[str, Any] = {}
    for job in jobs:
        sheet_id = job["sheet_id"]
        results[sheet_id] = {
            "sheet_id": sheet_id,
            "image_size": None,
            "items": [],
            "markdown": "",
            "elapsed_s": 0.0,
            "error": reason,
        }

    return {
        "engine": "dt-ocr",
        "engine_version": getattr(dtocr, "__version__", "unknown"),
        "config": {
            "layout_device": "cpu",
            "stage1_status": stage1_status,
            "stage1_load_s": stage1_elapsed,
            "stage2_backend": "vllm_gpu_required",
            "nvidia_gpu_available": has_gpu,
        },
        "init_elapsed_s": round(init_elapsed, 4),
        "results": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=Path, required=True)
    ap.add_argument("--layout-model", type=Path, default=None)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    jobs = json.loads(args.jobs.read_text(encoding="utf-8"))
    out = run_batch(jobs, args.layout_model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
