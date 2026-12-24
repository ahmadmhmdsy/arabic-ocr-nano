---
language:
- ar
license: cc-by-sa-4.0
library_name: onnx
pipeline_tag: image-to-text
tags:
- ocr
- arabic
- arabic-ocr
- printed-text
- document-ocr
- text-recognition
- text-detection
- line-detection
- crnn
- ctc
- onnx
- safetensors
- pytorch
- tiny
- cpu
- on-device
- edge
- digitization
metrics:
- cer
model-index:
- name: arabic-ocr-nano
  results:
  - task:
      type: image-to-text
      name: Arabic printed page OCR
    dataset:
      name: SARD (held-out part)
      type: sard
    metrics:
    - type: cer
      value: 1.2
      name: CER (%, marks removed)
  - task:
      type: image-to-text
      name: Arabic printed page OCR
    dataset:
      name: KITAB-Bench hindawi (held-out part)
      type: kitab-hindawi
    metrics:
    - type: cer
      value: 8.3
      name: CER (%, marks removed)
  - task:
      type: image-to-text
      name: Arabic printed page OCR
    dataset:
      name: Misraj real documents (held-out part)
      type: misraj
    metrics:
    - type: cer
      value: 20.2
      name: CER (%, marks removed)
---

# Arabic OCR Nano: printed Arabic page OCR in 2.3M parameters

**[اقرأ هذه الصفحة بالعربية ←](https://huggingface.co/ahmadsy/arabic-ocr-nano/blob/main/README.ar.md)** · English

**arabic-ocr-nano** reads **printed Arabic pages** (التعرف الضوئي على الحروف العربية). It takes a page image and returns the page text in reading order, with a box for every line. The reader is **1.85M parameters** (7.5 MB); since v0.3 a **0.47M-parameter character language model** (1.9 MB) helps it pick the most likely text. With ONNX Runtime (no language model) it runs on a plain CPU in **about 0.6 s per page**; with PyTorch and the language model it takes about 1.5–2 s per page on CPU (about 1.7× v0.2). On every printed external set in our held-out tests it had a lower character error rate than Tesseract 5.4 and PP-OCRv5 (see [Results](#results)); large vision-language OCR models are still more accurate. **v0.3** adds the language model to the decoding and reads short single-line images whole: on 224 fresh pages from 43 Wikisource books it never saw, page CER fell from 7.44% to 6.71% (see [Results](#results)). **v0.2** retrained the recogniser on real scanned book lines (on 50 unseen books, 14.9% → 10.7%).

- **Try it in your browser:** [ahmadsy/arabic-ocr-nano-demo](https://huggingface.co/spaces/ahmadsy/arabic-ocr-nano-demo) (runs on your device; the image is not uploaded)
- **Code on GitHub:** [ahmadmhmdsy/arabic-ocr-nano](https://github.com/ahmadmhmdsy/arabic-ocr-nano) (a mirror of this repo, weights included)
- **Input:** a page image (scan, PDF render, screenshot). **Output:** text in reading order + line boxes.
- **Formats:** PyTorch `safetensors` (inference and fine-tuning), ONNX fp32 and ONNX int8 (inference without PyTorch). See [Files and formats](#files-and-formats).
- **Licence:** code MIT, weights CC BY-SA 4.0. Commercial use is allowed (see [Licence](#licence)).

It has two small models we trained from scratch:

| Part | What | Parameters |
|---|---|---|
| Line detector | U-Net that predicts line cores, then line boxes from the text mask | 0.93M |
| Recogniser | CRNN-CTC (conv trunk + BiLSTM) on 32 px high line crops, 642 output tokens (Arabic letters with harakat, digits, punctuation, Latin) | 0.92M |
| Language model (v0.3) | 2-layer character GRU over base letters, used inside a CTC beam search (width 16) to rescore the recogniser's candidates; PyTorch backend only | 0.47M |

Reading order (columns, verse, simple tables) comes from rules on the line boxes.

## Quick start

```bash
huggingface-cli download ahmadsy/arabic-ocr-nano --local-dir arabic-ocr-nano
pip install "./arabic-ocr-nano[onnx]"       # CPU, no PyTorch (onnxruntime-gpu also works)
# or: pip install "./arabic-ocr-nano[torch]"  # PyTorch backend, needed for fine-tuning
arabic-ocr-nano page.png                   # prints the text
arabic-ocr-nano *.png --json out.jsonl     # text, line boxes and line confidences per page
```

```python
import numpy as np
from PIL import Image
from arabic_ocr_nano import Pipeline, Config, ONNX

ocr = Pipeline(Config(**ONNX))            # ONNX Runtime, greedy; Config() uses PyTorch + the language model when installed
res = ocr.page(np.asarray(Image.open("page.png").convert("L")))
print(res.text)                           # one line per text row
res.lines                                 # [(row, (left, top, right, bottom), text), ...]
res.confidences                           # one number per line, same order (0 to 1)
check = [l for l, c in zip(res.lines, res.confidences) if c < 0.5]   # lines worth a second look
```

**Line confidence** (since v0.1.1) is the lowest model probability among the characters of the line (0 for an empty line). It ranks wrong lines well but is not a calibrated probability. Measured with the v0.1.1 recogniser (not yet re-measured for v0.2): on 2,000 held-out synthetic lines in fonts not seen in training, it separated lines with an error from error-free lines with AUROC 0.87 (clean) and 0.91 (scan-like noise). With a 0.5 threshold, 81% (clean) and 93% (noisy) of the flagged lines had an error, against 20% and 30% of the unflagged ones. These are synthetic lines; check the threshold on your own pages.

<details>
<summary>Without pip: load the package that ships inside this repo</summary>

```python
import sys
from huggingface_hub import snapshot_download

sys.path.insert(0, snapshot_download("ahmadsy/arabic-ocr-nano"))
from arabic_ocr_nano import Pipeline, Config, ONNX
```

Needs `pip install onnxruntime numpy pillow opencv-python-headless huggingface_hub`.
</details>

**Language model (v0.3).** With PyTorch, `Config()` decodes with the language model (`lm_ckpt="lm.safetensors"`, `lm_alpha=0.7`, `lm_beta=0.5`, `beam=16`, chosen on our development pages). `Config(lm_ckpt="")` gives the faster greedy decoding of v0.2. The ONNX backends and the browser demo always decode greedily. Line confidences come from the recogniser alone, as before.

The input is a grey page image, with dark text on a light background. Light text on a dark background is inverted automatically. Without PyTorch, `Config()` falls back to the ONNX files by itself.

## Files and formats

All files are in `arabic_ocr_nano/weights/`.

| File | Format | Size | Use |
|---|---|---|---|
| `det.safetensors`, `rec.safetensors` | PyTorch state dicts | 3.7 MB each | inference (CPU/GPU) and **fine-tuning** |
| `det.onnx`, `rec.onnx` | ONNX fp32, opset 17, dynamic height/width/batch | 3.7 MB each | **fastest on CPU**; any ONNX Runtime (Python, C++, C#, Java, JS, mobile) |
| `det.int8.onnx`, `rec.int8.onnx` | ONNX, dynamic int8 weights | 0.96 MB each | when download size matters most |
| `vocab.json` | the 642 CTC tokens | 7.6 KB | decoding in other languages |
| `lm.safetensors`, `lm.json` | character GRU language model (v0.3) and its shape | 1.9 MB | beam decoding with PyTorch |

Measured on the held-out pages (first 30 pages per set, CER in %, marks removed, laptop i7-10850H CPU / Quadro RTX 3000 GPU):

| Backend (v0.3) | misraj CER | hindawi CER | SARD CER | s/page |
|---|---|---|---|---|
| PyTorch CPU + language model (default) | 12.70 | 5.63 | 0.91 | 1.45–2.18 |
| PyTorch GPU + language model | 12.69 | 5.62 | 0.91 | 2.12–3.72 (slower than CPU) |
| PyTorch CPU, greedy (`lm_ckpt=""`) | 12.58 | 6.98 | 0.89 | 0.81–1.24 |
| **ONNX fp32 (CPU, greedy)** | 12.58 | 6.98 | 0.89 | **0.53–0.79** |
| ONNX fp32 (GPU, greedy) | 12.58 | 6.98 | 0.89 | 0.37–0.55 |
| ONNX int8 (CPU, greedy) | 13.11 | 6.98 | 0.90 | 1.00–1.51 |

ONNX fp32 gives the same CER as PyTorch greedy decoding; the language model lowers hindawi CER from 6.98 to 5.63 on these 30 pages and is slightly worse on SARD. The int8 files are 4× smaller but were not faster on this CPU and add up to 0.4 CER points, so use them only for size.

**ONNX graph contract.** Detector: input `image` float32 `[1, 1, H, W]`, ink = 1 (that is `(255 - gray) / 255`), H and W multiples of 16, page scaled so H = 1024 before padding; output `logits` `[1, 2, H/2, W/2]` (after sigmoid: channel 0 = line core, channel 1 = full line area). Recogniser: input `lines` float32 `[B, 1, 32, W]`, same ink scaling, W a multiple of 4; output `logits` `[B, W/2, 642]`; greedy CTC with blank 0, read the frames right to left. `detector.py`, `recognizer.py` and `pipeline.py` are the reference for the box and reading-order steps.

## Fine-tuning on your own data

The recogniser can be fine-tuned on your own line images (a new typeface, a print style, a domain):

```bash
pip install "./arabic-ocr-nano[torch]"
python -m arabic_ocr_nano.finetune --train train.jsonl --val val.jsonl --out my_rec.safetensors --onnx
```

Each JSONL line is `{"image": "lines/0001.png", "text": "the text on that line"}`, one cropped text line per image. The script uses the same CTC loss and scan-like augmentation as the original training, reports validation CER before and after, and keeps the weights with the lowest validation CER. Use the result with `Config(rec_ckpt="/abs/path/my_rec.safetensors")` (or the `.onnx`). Keep the validation lines out of training. A few hundred lines is a start; for a new typeface, more is better. `--freeze_trunk` trains only the sequence head for very small sets.

The line detector can be fine-tuned, or trained from scratch, on your own page images with a box around every text line:

```bash
python -m arabic_ocr_nano.det_train --train train.jsonl --val val.jsonl --out my_det.safetensors --onnx
```

Each JSONL line is `{"image": "pages/0001.png", "boxes": [[x0, y0, x1, y1], ...]}` (or give a folder of `0001.png` + `0001.json` pairs). Box every text line on the page, including titles and page numbers, since unboxed text is learnt as background. The script uses the original recipe (page scale jitter, 512 px crops, scan-like noise, line-core and full-line targets, BCE + dice) and keeps the weights with the best validation core-mask F1. `--scratch --steps 15000 --lr 2e-3` trains a new detector from random weights, as for v0.1. Pixel F1 only guides training: check the result on your own pages with the full pipeline. Use it with `Config(det_ckpt="/abs/path/my_det.safetensors")`.

Both scripts start from the `safetensors` weights, which hold the exact trained tensors, so they are also the starting point for a v2.

## What it is good for

- **Good fit:**
  - scans, PDF renders and screenshots of printed Arabic books, articles, reports and forms;
  - batch digitisation and search indexing;
  - devices without a GPU.
- **Expect errors on:**
  - complex magazine layouts and tables, where reading order can be wrong;
  - small or degraded print;
  - harakat, which are read less reliably than the bare letters.
- **Out of scope** (it was not trained for these and does poorly):
  - handwriting;
  - manuscripts;
  - photos of signs (scene text);
  - single-word crops.

## Results

**How we measured:**
- Character error rate (CER), lower is better.
- Each release was frozen *before* the held-out part of each external set was scored with it, and was scored on it once. v0.1 opened those parts first, so for later versions they are a report, not a fresh test; the fresh tests are the Wikisource sets below (v0.3: 224 pages; v0.2: 91 pages).
- No benchmark data was used for training or for choosing settings.

### Fresh Wikisource pages (v0.3 headline test)

224 scanned pages (at least 300 characters each) from 43 Arabic Wikisource books with no page in training: proofread pages of the v0.2 test books that the v0.2 test did not use, at most 6 per book. Drawn and sealed before any v0.3 setting was chosen; scored once, after v0.3 was frozen.

| CER (%, marks removed, all pages pooled) | v0.2 | v0.3 |
|---|---|---|
| All pages | 7.44 | **6.71** |

The gain is 0.73 points, with a paired 95% bootstrap interval of 0.54 to 0.96. v0.2 scores 7.44% here but 10.71% on its own test below: different pages give different levels, so compare versions within one table, not across tables.

### Wikisource books never seen in training (v0.2 headline test)

91 scanned pages of 50 Arabic Wikisource books (pages with at least 300 characters), each book with no page in training. Scored once, after v0.2 was frozen.

| CER (%, marks removed, all pages pooled) | v0.1.1 | v0.2 |
|---|---|---|
| All pages | 14.88 | **10.71** |
| Median page | 6.65 | **4.46** |

The gain has a paired 95% bootstrap interval of 2.89 to 5.72 points, and no book got worse. Books in Latin script or in manuscript hands stay far above these numbers; they are out of scope.

**Correction (2026-12-17).** The first version of this card gave 16.34 → 12.28 (median page 10.59 → 7.35, interval 2.82 to 5.59). The Wikisource reference text of 31 of the 91 pages contained the wiki's automatic table of contents ("محتويات" and numbered entries), which is not printed on the page, so every system was charged for not reading it. The references now leave it out; nothing else changed (same pages, same outputs, scored again). The comparison with PP-OCRv5 does not change (18.39 → 17.07 on the same pages). Running heads and page numbers are still read and still count as errors here, since the references leave them out.

### External sets, held-out part (our metric: marks removed)

The other systems' rows are the v0.1 runs; they did not change.

| Set | arabic-ocr-nano v0.3 | v0.2 | v0.1 | Tesseract 5.4 | PP-OCRv5 (Arabic) |
|---|---|---|---|---|---|
| SARD (book pages) | 1.2% | **1.0%** | 1.6% | 7.0% | 16.2% |
| patsocr (lines)* | **2.0%** | 4.4% | 6.9% | 9.8% | 11.3% |
| synthesizear (lines) | **7.0%** | 8.5% | 10.5% | 24.1% | 27.0% |
| hindawi (book pages) | **8.3%** | 9.6% | 11.5% | 32.5% | 21.9% |
| isippt (slides) | **8.0%** | 8.8% | 12.5% | 14.1% | 27.1% |
| misraj (real documents) | **20.2%** | 20.6% | 24.0% | 29.0% | 34.5% |

\* 31 of patsocr's 371 held-out items overlap our training text.

Two small printed sets not in the table: kitab_arabicocr (50 items) 0.47% → 0.72% and kitab_historicalbooks (10 pages) 38.5% → 33.9% (v0.2 → v0.3). On very clean print (SARD, arabicocr) the language model sometimes rewrites text that was already right, so v0.3 is slightly worse there; `Config(lm_ckpt="")` keeps v0.2's decoding.

### KITAB-Bench metric (CER as a fraction)

v0.2 numbers; not re-run for v0.3.

| | arabic-ocr-nano v0.2 (1.85M) | v0.1 | PP-OCRv5 | Tesseract | Katib-0.8B | Nuqta-4B† |
|---|---|---|---|---|---|---|
| Printed sets (6) | **0.110** | 0.147 | 0.199 | 0.251 | 0.434 | 0.052 |
| Handwriting, manuscripts, scene (7) | 0.595 | 0.684 | 0.459 | 0.594 | 0.624 | 0.161 |
| All 13 sets | 0.371 | 0.436 | 0.339 | 0.436 | 0.537 | 0.111 |

Whole sets (both parts) in this table. Of the printed sets, only kitab_arabicocr (50 items) got worse: 0.002 to 0.004.

† Copied from its model card; we did not rerun it.

**Reading.**
- On printed Arabic it is the best of the four systems we ran.
- Large vision-language models (0.7B to 4B+ parameters, e.g. Nuqta-4B, Gemini) are still clearly more accurate.
- On hindawi pages (KITAB CER 0.085; v0.1 0.104), it is ahead of published numbers for Qwen2.5-VL-7B (0.27) and GPT-4o (0.34).

### Speed

See [Files and formats](#files-and-formats). On 20 Wikisource pages on the same laptop CPU (6 threads, median of 3 interleaved rounds, with other programs running): v0.2 1.06 s/page, v0.3 with the language model 1.82 s/page (1.72×). The language-model search runs in NumPy on CPU; on a GPU it is slower than on CPU, so use `device="cpu"` with the language model, or ONNX for speed. ONNX fp32 on CPU takes about 0.6 s per page.

## Training data

- **Line detector:** synthetic pages only, rendered from text with OFL-licensed fonts. The label is the source string.
- **Recogniser:** the same synthetic lines, plus (since v0.2) about 104,000 real line crops from 5,022 public-domain and CC0 book scans of 190 books on Arabic Wikisource. Each crop is labelled with the matching span of the proofread Wikisource transcription. To find the spans, our pipeline read every page, and each line read was aligned to the transcription; the training batches were half real, half synthetic. This was repeated once with the improved recogniser.
- **Text:** Tashkeela (GPL v2), Arabic Wikipedia (CC BY-SA 4.0), Arabic Wikisource transcriptions (CC BY-SA 4.0).
- **Fonts:** Google Fonts, SIL OFL 1.1.
- **Kept out of training:** every book in our test sets, and every book whose Commons credit names Hindawi.

Attribution is in `NOTICE.md`.

## Limitations and bias

- **Reading order:** the hand-written rules can put columns, side notes or table cells in the wrong order.
- **Typefaces:** it was trained on Naskh-style and modern typefaces. Rare display or calligraphic fonts are weaker.
- **Mixed text:** it outputs Latin words and digits embedded in Arabic text, but it is not an English OCR.
- **Language model:** it was trained on book text (Wikisource and Wikipedia). It favours common spellings, so rare names and unusual spellings can be changed into common words.
- **Text only:** no layout labels (headings, tables, figures) and no per-character confidence are returned.

## Licence

- **Code:** MIT (`LICENSE`).
- **Weights:** CC BY-SA 4.0 (`LICENSE-WEIGHTS.md`), in every format in this repo.
- **Commercial use:** allowed under both.
- **Reuse for other tasks:** allowed. You may fine-tune the weights, convert them, prune them, or use parts of them (for example the recogniser trunk as a feature extractor) in any task. If you **share** weights derived from these, credit this model and release them under CC BY-SA 4.0 (or a compatible licence). Using the model inside a product or service without sharing the weights needs only the credit where you describe the model.
- **Your outputs:** the text you recognise is yours.

## Versions

| Tag | Date | Change |
|---|---|---|
| `v0.3` | 2026-12-18 | character language model in a CTC beam search (PyTorch backend; fresh Wikisource test 7.44% → 6.71% CER); short single-line images (slide titles, captions) read whole when the line finder fails; whole page read in one recogniser call; ONNX backends unchanged (greedy) |
| `v0.2` | 2026-12-14 | recogniser retrained with real Wikisource scan lines (Wikisource test 14.9% → 10.7% CER, corrected 2026-12-17; first published as 16.3% → 12.3%); pipeline defaults `assign="nearest"`, `reach=0.75`, `norm_h=7.0` (line boxes stay off the line above; very large print is rescaled); same detector, same API |
| `v0.1.1` | 2026-12-12 | per-line confidence (`res.confidences`, `confidences` in `--json`); same weights, same text |
| `v0.1` | 2026-12-12 | first release |

Pin a version with `huggingface-cli download ahmadsy/arabic-ocr-nano --revision v0.3.1` or `snapshot_download(..., revision="v0.3.1")`. `v0.3.1` has the same weights as `v0.3` and fixes loading from the Hugging Face cache, which fails in `v0.3`. GitHub has the tags up to `v0.3`.

## Citation

```bibtex
@software{arabic_ocr_nano_2026,
  title   = {arabic-ocr-nano: printed Arabic page OCR in 2.3M parameters},
  author  = {ahmadsy},
  year    = {2026},
  version = {0.3.0},
  url     = {https://huggingface.co/ahmadsy/arabic-ocr-nano}
}
```
