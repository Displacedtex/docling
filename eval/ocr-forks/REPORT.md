# OCR Forks Evaluation: `docling`, `dt-ocr`, and `myna-ocr` on Drawing Title Blocks

**Scope:** CPU-only evaluation for plan-sheet indexing — locating the title block and extracting the exact **sheet number** and **revision** (including delta-triangle markers and revision schedules) on clean-room synthetic engineering/architectural drawing sheets.

---

## 1. Executive Summary & Recommendations

| Engine | Version / Commit | CPU Ready | Best Full-Sheet Score (16 sheets) | Best Crop Score (16 crops) | Mean CPU Time / Sheet | Recommendation |
|---|---|---|---|---|---|---|
| **docling** | `2.90.0` (`075fa69`) | Yes (ONNX RapidOCR + CPU PyTorch) | **16/16** Sheet# · **13/16** Rev (`2/16` delta, `11/16` table) · **13/16** Both | **12/16** Sheet# · **12/16** Rev (`5/16` delta) · **10/16** Both | `7.36s` full / `5.37s` crop | **TRIAL** |
| **myna-ocr** | `1.1.1` (`48300fc`) | Yes (pure ONNX Runtime + C helpers) | **14/16** Sheet# · **7/16** Rev (`3/16` delta) · **6/16** Both | **14/16** Sheet# · **6/16** Rev (`2/16` delta) · **5/16** Both | `1.82s` full / `1.12s` crop | **TRIAL (narrow)** |
| **dt-ocr** | `1.0.0` (`97f18cf`) | **No** (Stage 2 requires GPU vLLM) | `0/16` (`16/16` CPU-unsupported failures) | `0/16` (`16/16` CPU-unsupported failures) | N/A | **REJECT (for CPU)** |

### Rationale per engine

- **`docling` — TRIAL:** Strongest overall CPU accuracy on full sheets (**100% sheet number exact**, **81.3% revision exact**, **8/8** on clean upright sheets, **2/2** on small-text sheets, **0 crashes**). Not an unconditional **adopt** yet for two concrete reasons uncovered in testing:
  1. Its Heron layout model classifies triangular delta markers (`△3`, `△B`, `△C`) as `PICTURE` (`<!-- image -->`), dropping `14/16` delta boxes on full sheets; most revision hits relied on TableFormer + RapidOCR reading the revision schedule table. Drawings that carry a delta triangle *without* a revision table will fail unless paired with a targeted delta-region cropper or direct RapidOCR pass.
  2. Feeding zoomed-in title-block crops into Docling's full-page layout pipeline regressed sheet-number accuracy from `16/16` to `12/16` because Heron misclassified 4 large bold sheet numbers as `PICTURE`. Next trial step: test Docling's PDF text-layer path plus a bypass of Heron layout on pre-cropped title blocks.
- **`myna-ocr` — TRIAL (narrow role: fast CPU sheet-number / orientation tier):** Impressive CPU engineering — **4–5× faster** than Docling (`1.82s` full, `1.12s` crop), **74 MB** total model footprint (every network `< 1M` parameters), **zero PyTorch dependency**, **zero runtime network calls**, clean Apache-2.0 licensing + `NOTICE`, and automatic 90° rotated title-block detection (`2/2` both-exact on rotated full sheets via `SIDE_SCAN`). However, it **fails standalone revision-delta indexing** (`6/16` crop, `7/16` full) because its 283 KB line detector drops isolated 1-character table cells and misreads glyphs framed by delta triangles (`'/2'`, `'/B'`, `'12'`). Worth trialing only as a fast first-pass page-orientation / sheet-number pre-indexer paired with a specialized revision/delta reader (reject if a single engine must extract revision deltas out of the box).
- **`dt-ocr` — REJECT (for CPU indexing):** Although Stage 1 (`PP-DocLayoutV4`, 131 MB) installs and loads on CPU (`~5.2–5.7s`), Stage 2 (`inclusionAI/DT-OCR-1.0`, 0.853B BF16 `Qwen3_5ForConditionalGeneration`) has **no local CPU inference backend** in `dt-ocr`. The client strictly calls an OpenAI-compatible HTTP endpoint (`DTOCR_VLLM_URL`), and its launcher strictly runs `vllm serve --trust-remote-code --gpu-memory-utilization 0.85` with `CUDA_VISIBLE_DEVICES` (CUDA 12.8, `vllm==0.17.0`, `transformers==5.9.0` override, Python 3.10 pinned in `scripts/install.sh`). On a CPU-only cloud machine with no NVIDIA GPU, it cannot complete end-to-end OCR. Revisit only if dedicated GPU serving becomes in-scope.

---

## 2. Source Review & Supply-Chain Audit

All three repositories were inspected directly from source prior to installation (treating repo prose as untrusted and verifying against code and manifests).

### 2.1 Repository Metadata, Licensing & Notices

| Repo | Commit SHA | Version | License | NOTICE / Legal Files |
|---|---|---|---|---|
| `Displacedtex/docling` | `075fa69491826a0b295a3022f64c568822a3f68d` | `2.90.0` | MIT (`LICENSE`, Copyright IBM) | None |
| `Displacedtex/myna-ocr` | `48300fcb64fc28f2d871bc9bae9f5daa9d5f5514` | `1.1.1` | Apache-2.0 (`LICENSE`, code + weights) | `NOTICE` (documents build-time KaTeX MIT, Google Fonts, and 15 training datasets with licenses) + `DATA.md` |
| `Displacedtex/dt-ocr` | `97f18cf764cf7c3f6322f330a3ba43e46e4d4b61` | `1.0.0` | Apache-2.0 (`LICENSE`) | No `NOTICE`; includes `LEGAL.md` (states Chinese code comments are the governing version) and `MODEL_CARD.md` |

### 2.2 Dependencies, Model Weights, Download Sources & Runtime Network Calls

#### `docling` (`2.90.0`)
- **Installed CPU stack:** `docling==2.90.0`, `docling-core==2.110.0`, `docling-ibm-models==3.15.0`, `docling-parse==5.11.0`, `rapidocr==3.10.1`, `onnxruntime==1.32.0`, `torch==2.16.0+cpu`, `torchvision==0.29.2+cpu`, `pypdfium2==5.16.1`, `huggingface-hub==1.33.0`, `pillow==12.3.0`.
- **Model weight sources (600 MB downloaded via `docling-tools models download layout tableformer rapidocr`):**
  - Layout (`docling-project/docling-layout-heron`) and TableFormer (`docling-project/docling-models`): fetched from `huggingface.co` via `huggingface_hub.snapshot_download`.
  - RapidOCR PP-OCRv4 (`onnxruntime` and `torch` English + Chinese mobile weights): fetched from ModelScope (`https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.8.0/...`) via `docling/models/stages/ocr/rapid_ocr_model.py`.
- **Runtime network calls:** None during image/PDF inference once `artifacts_path` is populated locally (optional remote services and HTML image fetching are unused for local image/PDF inputs).
- **Verified model SHA-256 checksums (selected active CPU models):**
  - `docling-project--docling-layout-heron/model.safetensors`: `00333a43451945aaf89db8ca9c0a17e75d1537c17db60fdb91aa95f4c7929e0c`
  - `docling-project--docling-models/model_artifacts/tableformer/accurate/tableformer_accurate.safetensors`: `2a7d6c924b3cd12fb99a09280ca9c33a89c5d60b93253617d2e088c1a40374d9`
  - `docling-project--docling-models/model_artifacts/tableformer/fast/tableformer_fast.safetensors`: `3119563aab5a7c96fda4d621119b63fd8806272b86c30936d15507616422f718`
  - `RapidOcr/onnx/PP-OCRv4/det/en_PP-OCRv3_det_mobile.onnx`: `ea07c15d38ac40cd69da3c493444ec75b44ff23840553ff8ba102c1219ed39c2`
  - `RapidOcr/onnx/PP-OCRv4/cls/ch_ppocr_mobile_v2.0_cls_mobile.onnx`: `e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c`
  - `RapidOcr/onnx/PP-OCRv4/rec/en_PP-OCRv4_rec_mobile.onnx`: `e8770c967605983d1570cdf5352041dfb68fa0c21664f49f47b155abd3e0e318`

#### `myna-ocr` (`1.1.1`)
- **Installed CPU stack:** `myna-ocr==1.1.1`, `onnxruntime==1.32.0`, `opencv-python-headless==4.14.0.94`, `pypdfium2==4.30.0`, `numpy==2.6.0`, `marisa-trie==1.4.2`, `python-bidi==0.7.0`, `pillow==13.0.0`, plus all 13 optional native C helper libraries compiled via `myna_ocr/native/build.sh` with `gcc`.
- **Model weight sources (74 MB total, 67 files):** Hugging Face `greasebird/myna-ocr` (explicit manual download via `huggingface_hub`, passed via `--models`).
- **Runtime network calls:** **Zero.** Static audit of `myna_ocr/` found no HTTP client imports (`urllib`, `requests`, `httpx`, `huggingface_hub`, or sockets) anywhere in the runtime package; every asset loads strictly from the local `--models` directory.
- **Verified model SHA-256 checksums (core ONNX models):**
  - `det.onnx` (283 KB): `2eb4cbd4a7e4bc1b084e5f247663270d04b72d07f2a62f3aa2e175866f5e136a`
  - `rec_topk.onnx`: `1d0ce9b7ad6c1ef39376462336b5f34340d572de366f761c1ad380365a6a1aca`
  - `orient.onnx`: `4fe85bf477a827658ddbbc8e379d6cb5d91876c7a86293b0110b22f3fe9f4d71`
  - `wordgraph_mt.onnx`: `a276af41623cbe465949a839855b762aede40051d3f470711b2ec6e278e2ea92`
  - `wordgraph_tab.onnx`: `6ea2844b0f0d76cc498d222c1216e37e9ee03669fd916fae305541a58e767382`

#### `dt-ocr` (`1.0.0`)
- **Installed CPU client/layout stack:** `dtocr==1.0.0`, `openai==2.54.0`, `paddlepaddle==3.3.0`, `paddlex==3.8.0`, `opencv-contrib-python==4.10.0.84`, `pypdfium2==5.16.1`, `numpy==2.3.5`, `pillow==13.0.0`.
- **Stage 2 GPU server stack (`requirements.txt` + `benchmarks/omnidocbench/transformers.txt`, not installable/runnable on CPU-only VM):** `torch==2.10.0` (cu128), `vllm==0.17.0`, `transformers==5.9.0` (override), `mistral_common==1.10.0`, Python 3.10.
- **Model weight sources:**
  - Stage 1 layout (`PP-DocLayoutV4`, 131 MB): Baidu BOS (`https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/PP-DocLayoutV4_infer.tar`).
    - `inference.json`: `9c4cdcecfee996d8c3f209b896ed10171e5e82821e8de5fdeecdef8769a3793b`
    - `inference.pdiparams`: `7d05848c1c8639b11c550b3579c46050079489d1dceb236e84c373ba29cbcc8b`
    - `inference.yml`: `12073ce49d0f7c96fc5ad5ebda2098267913b6b4a21fe453a9085765034ee408`
  - Stage 2 recognizer (`inclusionAI/DT-OCR-1.0`, ~0.853B BF16 `Qwen3_5ForConditionalGeneration`): Hugging Face (`config/checkpoint.json` pins `model.safetensors` SHA-256 `caa371ff658ce09bd7c40487f89d96ddf8ede6cf62b3c45f612cfa27be8d46e0`).
- **Runtime network calls:** `src/dtocr/backend/scheduler.py` sends base64-encoded PNG region crops via `openai.OpenAI` / `httpx` (`trust_env=False`) to `DTOCR_VLLM_URL` (default `http://127.0.0.1:8000/v1`). `src/dtocr/backend/launcher.py` polls `/v1/models` on loopback and launches `vllm serve ... --trust-remote-code`. `PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True` is set by `dtocr` before loading PaddleX.

---

## 3. Setup, Quick Checks & Synthetic Benchmark

### 3.1 Cloud CPU Environment
- **Hardware:** 4× Intel Xeon CPU @ 2.30 GHz (x86_64, AVX2), 15 GiB RAM, **no NVIDIA GPU** (`/dev/nvidia*` and `nvidia-smi` absent).
- **OS / Python:** Ubuntu 24.04 Linux, Python `3.12.16`.
- **Isolation:** Each engine was installed in its own virtual environment outside the repo (`<venvs>/{docling,myna-ocr,dt-ocr}`) and invoked via a thin runner script (`eval/ocr-forks/runners/`) using 4 CPU threads (`--threads 4`).

### 3.2 Engine Quick Checks & Harness Unit Tests
- **`docling` quick checks:**
  - `pytest -q tests/test_rapid_ocr_lang.py tests/test_rapid_ocr_model.py tests/test_ocr_utils.py` → **10 passed** in `9.44s`.
  - `pytest -q tests/test_options.py` → **9 passed** in `441.21s`.
- **`myna-ocr` quick checks:**
  - `myna_ocr/native/build.sh` compiled all 13 C helpers cleanly.
  - `pytest -q tests/` → **103 passed, 17 skipped** in `18.20s`.
- **`dt-ocr` quick checks:**
  - `dtocr --version` → `1.0.0`.
  - Stage 1 `PP-DocLayoutV4` loaded on CPU via `build_detector(..., device="cpu")` in `5.74s`.
  - `dtocr doctor --layout-model ... --layout-device cpu` → exited 1 (`dtocr: Connection error.`) because no GPU vLLM server is available.
- **Scorer & extractor unit tests:**
  - `pytest -v eval/ocr-forks/test_scorer.py` → **3 passed** in `0.12s` (verifies exact-match counting, partial-match rejection, full-sheet bounding-box overlap check, failure accounting, missing predictions, and inline `REVISION` extraction).

### 3.3 Synthetic Drawing Set (`eval/ocr-forks/fixtures/`)
Generated deterministically by `eval/ocr-forks/generate_fixtures.py` (`16` landscape sheets at `2200×1550` px + `16` title-block crops + `ground_truth.json`, **1.20 MB total**):
- **Sheet number formats:** AIA dotted (`A1.01`, `S2.04`, `E4.02`, `G0.00`, `E1.08`, `S1.12`, `A5.03`), hyphenated (`M-105`, `C-101`, `P-001`, `ID-204`, `L-104`), multi-letter / sub-discipline (`FP-102`, `AD1.02`), alphanumeric suffix (`A2.10A`), hyphen-dotted (`S-302.1`).
- **Revision formats & markers:** Numeric (`0`–`7`), alphabetic (`A`–`F`), prefixed (`R2`); drawn inside standard delta triangles, tight delta triangles, rectangular badges, and plain text, plus 1-to-4-row `REVISION SCHEDULE` tables.
- **Title-block layouts:** Right vertical strip (`8` sheets), bottom-right corner (`4` sheets), bottom horizontal strip (`2` sheets), and 90° CCW rotated right-edge strip (`2` sheets: `sheet_09`, `sheet_10`).
- **Hard conditions:** Small-text title blocks (`sheet_11`, `sheet_12`, `sheet_16`), low-contrast faded prints (`sheet_13`, `sheet_16`), 1.4° scan skew + Gaussian blur + speckle noise (`sheet_14`), and JPEG Q28 + scanner edge shadow (`sheet_15`).
- **Distractors:** Every full sheet includes structural grid bubbles (`1`–`4`, `A`–`C`), dimensions, room tags, and general notes referencing other sheet numbers (`A0.01`, `S0.01`, `3/A4.01`, `2/A5.01`, `S-100 / M-201`) to test title-block localization.

### 3.4 Shared Scoring Protocol
All engines emit a uniform JSON list of `{text, bbox_norm, conf, kind}` items consumed by the same engine-agnostic `extractor.py` and `scorer.py`:
- **Title Block Found:** On crops, `>= 2` title-block anchor keywords (`SHEET`, `DWG`, `REV`, `PROJECT`, `SCALE`, `DATE`, etc.). On full sheets, `>= 2` anchor keywords in the winning perimeter zone (`right_strip`, `bottom_right`, or `bottom_strip`) AND `>= 20%` bounding-box overlap with the ground-truth title block.
- **Sheet Number Exact:** Case-insensitive, whitespace-trimmed exact string match against ground truth.
- **Revision Exact:** Exact match against ground truth, preferring the dedicated `REV.` delta box (`delta_box`) and falling back to the latest dated row in the `REVISION SCHEDULE` table (`rev_table`). **Delta Exact** is also reported separately to expose direct delta-triangle readability.

---

## 4. Benchmark Results

### 4.1 Main Results Table (Run 1 & Run 2 — 16 Sheets Each)

| Engine | Mode | TB Found | Sheet# Exact | Rev Exact | Delta Box Exact | Both Exact | Failures | Init (s) | Mean s/sheet (R1 / R2) | Median s/sheet (R2) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **docling** (`2.90.0`) | `crop` | 16/16 (100%) | 12/16 (75.0%) | 12/16 (75.0%) | 5/16 (31.3%) | 10/16 (62.5%) | 0 | 3.03s | 5.69s / **5.37s** | 5.81s |
| **docling** (`2.90.0`) | `full` | 16/16 (100%) | **16/16 (100%)** | **13/16 (81.3%)** | 2/16 (12.5%) | **13/16 (81.3%)** | 0 | 2.94s | 7.41s / **7.36s** | 6.83s |
| **myna-ocr** (`1.1.1`) | `crop` | 16/16 (100%) | 14/16 (87.5%) | 6/16 (37.5%) | 2/16 (12.5%) | 5/16 (31.3%) | 0 | 2.77s | 1.11s / **1.12s** | 0.99s |
| **myna-ocr** (`1.1.1`) | `full` | 16/16 (100%) | 14/16 (87.5%) | 7/16 (43.8%) | 3/16 (18.8%) | 6/16 (37.5%) | 0 | 2.79s | 1.87s / **1.82s** | 1.54s |
| **dt-ocr** (`1.0.0`) | `crop` | 0/16 (0%) | 0/16 (0%) | 0/16 (0%) | 0/16 (0%) | 0/16 (0%) | 16 | 8.61s | N/A | N/A |
| **dt-ocr** (`1.0.0`) | `full` | 0/16 (0%) | 0/16 (0%) | 0/16 (0%) | 0/16 (0%) | 0/16 (0%) | 16 | 7.41s | N/A | N/A |

**Repeatability check (`verify_repeatability.py`):** **100% identical** aggregate scores and per-sheet predictions across Run 1 (`results_run1.json`) and Run 2 (`results_run2.json`) for every engine and mode.

### 4.2 Accuracy Breakdown by Sheet Condition

| Condition Bucket | `docling` (crop) SN / Rev / Both | `docling` (full) SN / Rev / Both | `myna-ocr` (crop) SN / Rev / Both | `myna-ocr` (full) SN / Rev / Both |
|---|---:|---:|---:|---:|
| Clean upright (`sheet_01`–`08`) | 4/8 · 6/8 · 4/8 | **8/8 · 8/8 · 8/8** | 7/8 · 3/8 · 3/8 | 7/8 · 4/8 · 3/8 |
| Rotated 90° CCW (`sheet_09`–`10`) | **2/2 · 2/2 · 2/2** | 2/2 · 1/2 · 1/2 | 2/2 · 1/2 · 1/2 | **2/2 · 2/2 · 2/2** |
| Small text clean (`sheet_11`–`12`) | 2/2 · 1/2 · 1/2 | **2/2 · 2/2 · 2/2** | 2/2 · 0/2 · 0/2 | 1/2 · 0/2 · 0/2 |
| Degraded (`sheet_13`–`16`) | 4/4 · 3/4 · 3/4 | 4/4 · 2/4 · 2/4 | 3/4 · 2/4 · 1/4 | 4/4 · 1/4 · 1/4 |

---

## 5. Failure Examples & Root Causes

1. **Docling Heron layout drops delta triangles as `PICTURE` (`sheet_01`, `sheet_03`, `sheet_04`, `sheet_06`, `sheet_07`, `sheet_14`, `sheet_15`):**
   - On `sheet_01` (`A1.01`, `△3`), Docling outputs `SHEET NO.`, `REV.`, `A1.01`, and `<!-- image -->` in place of the triangle. It still scored `Rev Exact = True` because TableFormer + RapidOCR cleanly extracted `| 3 | 2026-03-14 | RFI-014 DOOR SWING |`.
   - On tight triangle `sheet_12` crop (`ID-204`, `△E`), RapidOCR misread the triangle + `E` as `'A'`, overriding the correct revision table value `'E'`.
2. **Docling crop-mode regression on large bold sheet numbers (`sheet_04`, `sheet_05`, `sheet_07`, `sheet_08`):**
   - On tight crops, Heron classified the large bold `E4.02`, `C-101`, `AD1.02`, and `P-001` glyphs as graphics (`PICTURE`), omitting them completely from text items (`sheet_05` then fell back to misread `ISSUED F0R PER` → `F0R`). On full 2200×1550 sheets, Heron kept all 4 as text and achieved `16/16` sheet-number exact match.
3. **Docling low-contrast single-char drops & hyphen spacing (`sheet_13`, `sheet_16`):**
   - On low-contrast `sheet_16` (`A5.03`, `7`), RapidOCR inserted spaces around hyphens (`'2026 - 12 - 01'`) and dropped single-digit revisions on full-sheet mode (`sheet_13`: `2` dropped; `sheet_16`: `7` dropped).
4. **Myna-OCR drops isolated single-character revision cells (`sheet_01`, `sheet_03`, `sheet_06`, `sheet_09`, `sheet_11`, `sheet_12`, `sheet_16`):**
   - On `sheet_01` crop, `myna-ocr` read all dates and descriptions cleanly (`2026-01-10 PERMIT SET`, `2026-03-14 RFI-014 DOOR SWING`) but emitted empty `<td></td>` cells for the 1-character `REV` column (`1`, `2`, `3`).
   - On `sheet_03` (`M-105`, rev `2`) and `sheet_11` (`G0.00`, rev `1`), it detected row `0` but dropped rows `1` and `2`, causing the extractor to return stale revision `0`.
5. **Myna-OCR delta-triangle border corruption (`sheet_01`, `sheet_02`, `sheet_04`, `sheet_07`, `sheet_14`, `sheet_15`):**
   - Diagonal triangle strokes fused with the inner character, yielding raw OCR strings `'/2'` (for `△3` on `sheet_01`), `'/B'` (for `△B` on `sheet_02`), `'E'` (for `△C` on `sheet_04`), `'6'` (for `△D` on `sheet_07`), `'/k.'` + `'0'` (for `△6` on `sheet_14`), and `'12'` + `'/P'` (for `△F` on `sheet_15`).
6. **Myna-OCR single-character sheet-number confusions (`sheet_02`, `sheet_12`, `sheet_13`):**
   - `S2.04` → `'52.04'` (crop) and `'S2,04'` (full); low-contrast `L-104` → `'-104'` (crop); small-text `ID-204` → `'D-204'` (full).
7. **DT-OCR Stage 2 CPU unavailability (`sheet_01`–`16`):**
   - `client.check_ready()` fails immediately with `APIConnectionError: Connection error.` because no GPU vLLM server is running and `dt-ocr` ships no CPU inference path for `DT-OCR-1.0`.

---

## 6. Limits & Caveats

- **Synthetic raster sheets only:** Real-world plan sets include CAD vector PDFs (where PDF text-layer extraction in both `docling` and `myna-ocr` bypasses OCR on born-digital sheets), hand-drawn/legacy blueprint scans, stamped engineer seals overlapping title blocks, and non-standard multi-line sheet numbers.
- **No domain-specific post-processing or delta cropping:** Intentionally evaluated each engine's default CPU pipeline with a shared, engine-agnostic extractor. A production plan indexer could substantially boost both `docling` and `myna-ocr` by adding triangle contour removal / masked delta-crop OCR, custom regex/lexicon constraints, and avoiding Heron layout on pre-cropped title-block images.
- **CPU-only scope:** `dt-ocr` was not benchmarked on GPU; its rejection applies strictly to CPU-only cloud indexing.

---

## 7. Reproducing the Benchmark

```bash
# 1. Regenerate synthetic fixtures (already committed under eval/ocr-forks/fixtures/)
python eval/ocr-forks/generate_fixtures.py

# 2. Run scorer and extractor unit tests
pytest -v eval/ocr-forks/test_scorer.py

# 3. Run end-to-end evaluation twice (pointing to each engine's isolated venv & models)
python eval/ocr-forks/run_eval.py \
  --fixtures-dir eval/ocr-forks/fixtures \
  --docling-python /path/to/venvs/docling/bin/python \
  --docling-artifacts /path/to/models/docling \
  --myna-python /path/to/venvs/myna-ocr/bin/python \
  --myna-models /path/to/models/myna-ocr \
  --dtocr-python /path/to/venvs/dt-ocr/bin/python \
  --dtocr-layout-model /path/to/models/dt-ocr-layout \
  --threads 4 --run-label run1 --output eval/ocr-forks/results_run1.json

python eval/ocr-forks/run_eval.py \
  ... --run-label run2 --output eval/ocr-forks/results_run2.json

# 4. Verify 100% deterministic score repeatability
python eval/ocr-forks/verify_repeatability.py \
  eval/ocr-forks/results_run1.json eval/ocr-forks/results_run2.json
```
