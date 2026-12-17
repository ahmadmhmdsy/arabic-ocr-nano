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
      value: 1.0
      name: CER (%, marks removed)
  - task:
      type: image-to-text
      name: Arabic printed page OCR
    dataset:
      name: KITAB-Bench hindawi (held-out part)
      type: kitab-hindawi
    metrics:
    - type: cer
      value: 9.6
      name: CER (%, marks removed)
  - task:
      type: image-to-text
      name: Arabic printed page OCR
    dataset:
      name: Misraj real documents (held-out part)
      type: misraj
    metrics:
    - type: cer
      value: 20.6
      name: CER (%, marks removed)
---

# Arabic OCR Nano: printed Arabic page OCR in 1.85M parameters

**[اقرأ هذه الصفحة بالعربية ←](https://huggingface.co/ahmadsy/arabic-ocr-nano/blob/main/README.ar.md)** · English

**arabic-ocr-nano** reads **printed Arabic pages** (التعرف الضوئي على الحروف العربية). It takes a page image and returns the page text in reading order, with a box for every line. The whole system is **1.85M parameters** (7.5 MB) and runs on a plain CPU in **about 0.6 s per page** with ONNX Runtime. On every printed external set in our held-out tests it had a lower character error rate than Tesseract 5.4 and PP-OCRv5 (see [Results](#results)); large vision-language OCR models are still more accurate. **v0.2** retrains the recogniser on real scanned book lines as well as synthetic ones: on 50 books it never saw, page CER fell from 14.9% to 10.7% (corrected on 2026-12-17; see [Results](#results)).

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

ocr = Pipeline(Config(**ONNX))            # ONNX Runtime; Config() uses PyTorch when it is installed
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

The input is a grey page image, with dark text on a light background. Light text on a dark background is inverted automatically. Without PyTorch, `Config()` falls back to the ONNX files by itself.

## Files and formats

All files are in `arabic_ocr_nano/weights/`.

| File | Format | Size | Use |
|---|---|---|---|
| `det.safetensors`, `rec.safetensors` | PyTorch state dicts | 3.7 MB each | inference (CPU/GPU) and **fine-tuning** |
| `det.onnx`, `rec.onnx` | ONNX fp32, opset 17, dynamic height/width/batch | 3.7 MB each | **fastest on CPU**; any ONNX Runtime (Python, C++, C#, Java, JS, mobile) |
| `det.int8.onnx`, `rec.int8.onnx` | ONNX, dynamic int8 weights | 0.96 MB each | when download size matters most |
| `vocab.json` | the 642 CTC tokens | 7.6 KB | decoding in other languages |

Measured on the held-out pages (first 30 pages per set, CER in %, marks removed, laptop i7-10850H CPU / Quadro RTX 3000 GPU):

| Backend | misraj CER | hindawi CER | SARD CER | CPU s/page |
|---|---|---|---|---|
| PyTorch (GPU, fp16) | 12.66 | 6.97 | 0.89 | 0.20–0.49 on GPU |
| PyTorch (CPU, fp32) | 12.66 | 6.99 | 0.89 | 0.83–1.15 |
| **ONNX fp32 (CPU)** | 12.66 | 6.99 | 0.89 | **0.52–0.77** |
| ONNX int8 (CPU) | 13.08 | 6.97 | 0.90 | 0.80–1.07 |

ONNX fp32 gives the same CER as PyTorch. The int8 files are 4× smaller but were not faster on this CPU and add up to 0.4 CER points, so use them only for size.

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
- Each release was frozen *before* the held-out part of each external set was scored with it, and was scored on it once. v0.1 opened those parts first, so for v0.2 they are a report, not a fresh test; the fresh test for v0.2 is the Wikisource set below.
- No benchmark data was used for training or for choosing settings.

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

| Set | arabic-ocr-nano v0.2 | v0.1 | Tesseract 5.4 | PP-OCRv5 (Arabic) |
|---|---|---|---|---|
| SARD (book pages) | **1.0%** | 1.6% | 7.0% | 16.2% |
| patsocr (lines)* | **4.4%** | 6.9% | 9.8% | 11.3% |
| synthesizear (lines) | **8.5%** | 10.5% | 24.1% | 27.0% |
| hindawi (book pages) | **9.6%** | 11.5% | 32.5% | 21.9% |
| isippt (slides) | **8.8%** | 12.5% | 14.1% | 27.1% |
| misraj (real documents) | **20.6%** | 24.0% | 29.0% | 34.5% |

\* 31 of patsocr's 371 held-out items overlap our training text.

### KITAB-Bench metric (CER as a fraction)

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

See [Files and formats](#files-and-formats): about 0.6 s per page on a laptop CPU with ONNX fp32, and 0.2–0.5 s on a laptop GPU with PyTorch.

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
| `v0.2` | 2026-12-14 | recogniser retrained with real Wikisource scan lines (Wikisource test 14.9% → 10.7% CER, corrected 2026-12-17; first published as 16.3% → 12.3%); pipeline defaults `assign="nearest"`, `reach=0.75`, `norm_h=7.0` (line boxes stay off the line above; very large print is rescaled); same detector, same API |
| `v0.1.1` | 2026-12-12 | per-line confidence (`res.confidences`, `confidences` in `--json`); same weights, same text |
| `v0.1` | 2026-12-12 | first release |

Pin a version with `huggingface-cli download ahmadsy/arabic-ocr-nano --revision v0.2` or `snapshot_download(..., revision="v0.2")`. GitHub has the same tags.

## Citation

```bibtex
@software{arabic_ocr_nano_2026,
  title   = {arabic-ocr-nano: printed Arabic page OCR in 1.85M parameters},
  author  = {ahmadsy},
  year    = {2026},
  version = {0.2.0},
  url     = {https://huggingface.co/ahmadsy/arabic-ocr-nano}
}
```
