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
- book-ocr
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
      name: SARD (regular part, 240 pages)
      type: sard
    metrics:
    - type: cer
      value: 0.91
      name: CER (%, KITAB recipe)
  - task:
      type: image-to-text
      name: Arabic printed page OCR
    dataset:
      name: KITAB-Bench hindawi (200 pages)
      type: kitab-hindawi
    metrics:
    - type: cer
      value: 2.90
      name: CER (%, KITAB recipe)
  - task:
      type: image-to-text
      name: Arabic printed page OCR
    dataset:
      name: Misraj-DocOCR (400 pages)
      type: misraj
    metrics:
    - type: cer
      value: 20.56
      name: CER (%, KITAB recipe)
---

# Arabic OCR Nano v0.5: printed Arabic book pages, with the doubtful words marked

**[اقرأ هذه الصفحة بالعربية ←](https://huggingface.co/ahmadsy/arabic-ocr-nano/blob/main/README.ar.md)** · English

**arabic-ocr-nano** reads **printed Arabic book pages** (التعرف الضوئي على الحروف العربية). Give it a page image. It returns:

- the page text in reading order, with a box for every line;
- a doubt score for every word, and a mark on the words it is least sure of, so a person checks those and not the whole page;
- a page grade: "looks clean" or "check this page".

All models are small and were trained by us from scratch. The full v0.5 system has **6.3M parameters** (25 MB of weights). The seven weight files in `arabic_ocr_nano/weights/` add up to 7.2M (29 MB) because the line finder is stored twice: `m1_det` is the same file as `b4_det`. It runs on a plain CPU, and in the browser.

- **Try it in your browser:** [ahmadsy/arabic-ocr-nano-demo](https://huggingface.co/spaces/ahmadsy/arabic-ocr-nano-demo). It reads on your device; nothing is uploaded. It takes one image, many images, or a whole PDF book, and exports TXT, Markdown, Word, JSON or ZIP.
- **Code on GitHub:** [ahmadmhmdsy/arabic-ocr-nano](https://github.com/ahmadmhmdsy/arabic-ocr-nano), a mirror of this repo with the weights included.
- **Licence:** code MIT, weights CC BY-SA 4.0. Commercial use is allowed (see [Licence](#licence)).

## What is new in v0.5

- **Two new readers, trained on more real print.** They learned from about 70,000 more lines of real book pages, whose text was typed by our own readers. They are the same size and read the same way; nothing else changed.
- On 60 pages of 15 new books, never trained on, the two readers together got **8.85** Arabic words and numbers wrong per 100, against **9.39** for the v0.4 readers (change -0.54, 95% interval -1.06 to -0.11). They were worse in 5 of the 15 books, by at most 0.82.
- **On the public bench v0.5 is level with v0.4**, not better: SARD 1.19 → 1.10 wrong words per 100, KITAB macro 0.291 → 0.295 CER.

## What v0.4 added

- **Two readers read every line together.** Each one scores the other's answer for the whole line.
- **Taller lines.** The readers see lines 48 px high, up from 32 px.
- **Doubtful words are marked.** A third, older reader (M1) gives a second opinion. Words where the readers disagree, or where a letter is unsure, are marked.
- **Latin footnotes** are read left to right, and **raised note numbers** such as (1) are kept.
- **Contents pages** are read row by row: each title next to its page number.
- **Better line finder** on worn and speckled scans.
- **Labels that match the print:** where the training transcription spelled hamza or final ya differently from the printed page, the label was corrected to the print.

The v0.3 system is still inside, unchanged: `Pipeline()` reads exactly as v0.3 did.

## Quick start

```bash
huggingface-cli download ahmadsy/arabic-ocr-nano --revision v0.5 --local-dir arabic-ocr-nano
pip install "./arabic-ocr-nano[torch]"          # or [onnx] for no PyTorch (then add --web)
python -m arabic_ocr_nano.r035 page.png         # text; doubtful words shown as ⟦word⟧
python -m arabic_ocr_nano.r035 *.png --json out.jsonl   # words, doubt, marks, line boxes, page grade
```

```python
import numpy as np
from PIL import Image
from arabic_ocr_nano import Book                 # v0.5, needs PyTorch

book = Book()                                    # Book(marks=False): same text, no marks, about a quarter less time
P = book.page(np.asarray(Image.open("page.png").convert("L")))
print(P.text)                                    # one line per text row
P.clean                                          # True: the page looks clean
[w["text"] for w in P.words if w["mark"]]        # the words worth a second look
```

Without PyTorch, `from arabic_ocr_nano.r035.web import WebBook` gives the same system on ONNX Runtime and NumPy. This is the path the browser demo runs. ONNX and NumPy round numbers differently from PyTorch, so a close call between two readings could fall the other way. On our 57 check pages (73,657 characters) it gave the same text and the same marked words as `Book()` on every page (doubt scores, not marks, can differ in the last digits). The older command `arabic-ocr-nano page.png` still reads the v0.3 way.

## The parts

| Part | What | Parameters | File |
|---|---|---|---|
| Line finder | U-Net that predicts line cores, then line boxes | 0.93M | `b4_det` |
| Reader 1 and reader 2 | CRNN-CTC (conv trunk + BiLSTM), 48 px lines, trained from two seeds (new in v0.5) | 1.46M each | `b4_rec`, `b4_rec2` |
| Language model | 2-layer character GRU (320 units), inside the CTC beam search | 1.04M | `b4_lm` |
| Doubt system (M1) | an older reader and language model; same line finder as above (`m1_det` is the same file as `b4_det`); used only to mark doubtful words | 0.93M + 0.47M | `m1_rec`, `m1_lm` |
| **Total** | | **6.3M** (25 MB) | |

Reading order (columns, footnotes, contents pages, verse) comes from rules on the line boxes. Every model is in `arabic_ocr_nano/weights/` as `safetensors` (PyTorch, also for fine-tuning) and `onnx`. The language models are also stored as `npz`. The v0.3 files (`det`, `rec`, `lm` and the int8 ONNX files) are kept for `Pipeline()`.

## Results

**How we measured.**

- **Bench:** our own bench script, with Nuqta OCR's scorer (arXiv 2612.03484, KITAB recipe). Each model is scored once per set. No bench item was used for training or for choosing settings. Character error rate (CER), lower is better.
- **Spent sets.** Earlier versions (R-028) tuned settings on the regular parts of KITAB and SARD. These scores are fresh, but the sets have been looked at before.
- **Overlap.** Our training text was screened against every bench set (word 5-grams, at least 5% shared). PATS: 229 of 500 items were flagged, but the 5 commonest shared phrases explain 174 of them (set phrases, not leaked pages). historicalbooks: 3 of 10. SARD: 59 of 240. Other sets: 0 to 8.

### Bench: all sets (CER, lower is better)

v0.5 was benched once, after it was chosen (bench run `base5-s-2027-01-01`).

| Set | Pages | v0.5 | v0.4 | v0.3 | Waraqa v1 (not ours) | Waraqa h96 (not ours) |
|---|---|---|---|---|---|---|
| SARD (book pages) | 240 | 0.0091 | 0.0089 | 0.0111 | 0.0078 | 0.0102 |
| hindawi (book pages) | 200 | 0.0290 | 0.0285 | 0.0726 | 0.0203 | 0.0297 |
| arabicocr | 50 | 0.0019 | 0.0026 | 0.0043 | 0.0003 | 0.0097 |
| patsocr (lines) | 500 | 0.0088 | 0.0099 | 0.0164 | 0.0157 | 0.0203 |
| synthesizear (lines) | 500 | 0.0524 | 0.0513 | 0.0594 | 0.0351 | 0.0445 |
| isippt (slides) | 500 | 0.0601 | 0.0618 | 0.0731 | 0.0396 | 0.0685 |
| misraj (real documents) | 400 | 0.2056 | 0.2056 | 0.2395 | 0.2356 | 0.2342 |
| historyar | 200 | 0.2940 | 0.2926 | 0.3471 | 0.3010 | 0.3106 |
| historicalbooks | 10 | 0.3780 | 0.3617 | 0.3396 | 0.4780 | 0.5121 |
| khatt (handwriting) | 200 | 0.3514 | 0.3509 | 0.3984 | 0.3448 | 0.3693 |
| onlinekhatt (handwriting) | 200 | 0.3238 | 0.3212 | 0.3706 | 0.3375 | 0.3706 |
| khattparagraph (handwriting) | 200 | 0.4552 | 0.4607 | 0.6218 | 0.5809 | 0.5882 |
| evarest (scene text) | 800 | 0.4886 | 0.4703 | 0.4896 | 0.2826 | 0.4931 |
| muharaf (manuscripts) | 200 | 0.5716 | 0.5763 | 0.5853 | 0.4898 | 0.5095 |
| adab (short handwritten words) | 200 | 0.8201 | 0.7974 | 0.5144 | 0.3794 | 0.4567 |
| KITAB macro (13 sets) | | 0.2946 | 0.2908 | 0.2992 | 0.2546 | 0.2908 |

**v0.5 on the bench is level with v0.4, not better.** Book pages barely move (SARD 0.0089 → 0.0091, hindawi 0.0285 → 0.0290), and the KITAB macro is slightly worse (0.2908 → 0.2946), mostly from scene text (evarest), adab and historicalbooks (10 pages). The gain shows on our own book pages, not on these sets.

On SARD, v0.5 gets 1.10 Arabic words wrong per 100, v0.4 1.19, v0.3 1.61, Waraqa v1 0.88, Waraqa h96 0.66.

**Got worse:** adab (0.51 → 0.80) and historicalbooks (0.34 → 0.36, only 10 pages). Adab items look like short handwritten words, probably town names. The v0.4 line finder was trained on print, and it cuts that handwriting into several rows where the ink shows one line. Use `Pipeline()` (v0.3) for single-line images.

**Against Nuqta** (a 0.8B vision-language model, not ours), on misraj only, with its published predictions scored by the same scorer: Nuqta 0.8B 0.1414, as given; 0.1299 when small images are first enlarged to 2.4 MP. v0.4: 0.2056. Nuqta chose its checkpoints on these benchmarks.

Waraqa v1 (Apache-2.0) is another book OCR system; we ran its own full pipeline on our machine. Waraqa h96 is a newer Waraqa reader (Apache-2.0) in the same pipeline, without its language model; it ties v0.4 on the KITAB macro (0.2908). It is better than v0.4 on most sets, worse on misraj, patsocr, historicalbooks, historyar, onlinekhatt and khattparagraph.

### Printed books (R-035 pages, wrong Arabic words and numbers per 100)

Scans of public-domain books from Wikimedia Commons, with no page in training:

| System | 55 choosing pages (settings tuned here) | 96 judge pages, 24 books |
|---|---|---|
| v0.3 | 19.27 | 13.49 |
| v0.4 (before the finder fix) | 5.45 | 4.95 |
| v0.4 (as released) | 5.43 | not read |
| **v0.5** | **4.78** | not read |
| Nuqta 0.8B (not ours) | 7.67 | 4.16 |

- **v0.5 on new books.** The 96 judge pages were not read again. The v0.5 readers were judged once on a new set: 60 pages of 15 new books (Wikimedia Commons, public domain, never trained on). The two readers alone, without the rest of the system, scored 8.85 against 9.39 for the v0.4 readers (14,905 words; change -0.54, 95% interval -1.06 to -0.11). A check of 614 reference words found 1 wrong, fixed before judging. Numbers read right: 75.0% against 75.4%.
- **Doubt marks in v0.5:** 4.6% of words are marked on the choosing pages (v0.4: 5.2%). How many of the wrong words the marks catch with the new readers was **not measured again**; the v0.4 figures below are for the v0.4 readers.

- **No lead over Nuqta is shown.** The judge texts began as Nuqta's drafts and were then corrected by hand, which may favour Nuqta.
- **Doubt marks, on the 96 judge pages** (also before the finder fix): 4.9% of words are marked, and 51.9% of the wrong words are among them. Before marks, 45 words in 1,000 are wrong; 22.8 in 1,000 are wrong and not marked.
- **Clean pages:** pages graded clean have 14.9 wrong words in 1,000 unmarked words. The interval of that number reaches 21, so on new books expect between about 1 in 100 and 1 in 50.
- **Books differ a lot:** from 0 to 101 wrong unmarked words per 1,000.
- **Overlap:** 4 of the 96 judge pages share text with our training text (0.7%), one of them 43% (an Ibn Khaldun page).

### Speed

Measured on a laptop CPU (Intel Core i7-10850H, 4 threads), no GPU. The same 12 book pages for every system, 1 warm-up page, 3 rounds with the systems taking turns, median seconds per page (`release/check_v04.py speed2`):

| System | Seconds per page |
|---|---|
| v0.4 `Book()` (PyTorch, with marks) | 8.2 |
| v0.4 `Book(marks=False)` (PyTorch, no marks) | 6.2 |
| v0.4 `WebBook()` (ONNX Runtime + NumPy, with marks) | 9.5 |
| v0.3 `Pipeline()` (PyTorch, language model) | 1.8 |
| v0.3 `Pipeline(Config(**ONNX))` (ONNX, no language model) | 0.6 |

**v0.5 reads at the same speed as v0.4:** 6.56 against 6.72 seconds per page in one run on the same 12 pages, with the two versions taking turns (`release/check_v0.5.0_speed.json`). The table above was measured for v0.4. v0.4 is about 5 times slower than v0.3: it reads every line with two readers and a beam search, and a third reader for the marks. In the browser demo on the same laptop, a full page of 54 lines took 119 s with v0.4, 87 s without marks and 13 s with v0.3 (median of 3 reads after a warm-up, `release/check_v0.4.0_browser_speed.json`). The browser runs the same code more slowly than Python.

## What it is good for

- **Good fit:**
  - scans and PDF renders of printed Arabic books, with footnotes, contents pages and two columns;
  - batch digitisation, when a person checks the marked words;
  - devices without a GPU, and the browser.
- **Expect errors on:**
  - tilted pages: a tilt of 0.7° raises wrong words to 7.9 per 100, so straighten scans first;
  - worn or blotted print, and very old type;
  - missing dots and joined or split words, which are often not marked;
  - complex magazine layouts and tables.
- **Out of scope** (not trained for these, poor results):
  - handwriting, manuscripts, photos of signs;
  - single lines or single words (use `Pipeline()`);
  - harakat: they are read less reliably than bare letters, and not scored here.

## Fine-tuning

`python -m arabic_ocr_nano.finetune` and `python -m arabic_ocr_nano.det_train` work as in v0.3 (see their `--help` and the v0.3 card). They fine-tune the v0.3 reader and the line finder. Fine-tuning the v0.4 48 px readers is not packaged yet.

## Training data

- **Line finder:** synthetic pages only, drawn from text with OFL-licensed fonts. The label is the source string.
- **Readers:** synthetic lines, plus about 104,000 real line crops from 5,022 public-domain and CC0 book scans of 190 books on Arabic Wikisource. Each crop is labelled with the matching span of the proofread Wikisource transcription. For v0.4, hamza and final-ya spellings were corrected to the print by a checking reader of our own. v0.4 also added made-up Latin footnotes and Arabic lines in more fonts, with raised note numbers, uneven spaces and worn ink.
- **Language models:** Wikisource transcription lines of the training books, and Arabic Wikipedia text filtered against the bench.
- **Text sources:** Tashkeela (GPL v2), Arabic Wikipedia (CC BY-SA 4.0), Arabic Wikisource transcriptions (CC BY-SA 4.0).
- **Fonts:** Arabic families from Google Fonts (SIL OFL 1.1), and 3 Latin fonts shipped with matplotlib. They are listed in `fonts.txt`.
- **Kept out of training:** every bench and test page, every book in our test sets, and every book whose Commons credit names Hindawi.

Attribution is in `NOTICE.md`; the licence review is in `CLEARANCE.md`.

## Limitations and bias

- **Doubt marks are not a guarantee.** About half of the wrong words are not marked. Check important text in full.
- **Reading order:** rules on line boxes can still put side notes or table cells in the wrong order.
- **Typefaces:** trained on Naskh-style and modern typefaces. Rare display or calligraphic fonts are weaker.
- **Language model:** trained on book text. It favours common spellings, so rare names can be changed into common words.

## Licence

- **Code:** MIT (`LICENSE`).
- **Weights:** CC BY-SA 4.0 (`LICENSE-WEIGHTS.md`), in every format in this repo.
- **Commercial use:** allowed under both.
- **Reuse:** you may fine-tune, convert, prune or reuse parts of the weights. If you **share** derived weights, credit this model and use CC BY-SA 4.0 or a compatible licence. Using the model inside a product without sharing the weights needs only the credit.
- **Your outputs:** the text you recognise is yours.

## Versions

| Tag | Date | Change |
|---|---|---|
| `v0.5` | 2027-01-01 | two readers retrained with about 70,000 more real book lines typed by our own readers; 60 pages of 15 new books: 9.39 → 8.85 wrong words per 100. Bench: SARD 1.19 → 1.10 words wrong per 100, KITAB macro 0.291 → 0.295 (level). Everything else as v0.4. |
| `v0.4` | 2026-12-31 | two 48 px readers read together; doubtful words marked and pages graded; Latin footnotes, raised note numbers, contents pages; finder fixes for worn and speckled scans; labels corrected to the print. Bench: KITAB macro 0.299 → 0.291, SARD 0.0111 → 0.0089, hindawi 0.073 → 0.029; adab worse (0.51 → 0.80). `Pipeline()` unchanged. |
| `v0.3` | 2026-12-18 | character language model in a CTC beam search; short single-line images read whole; ONNX backends unchanged (greedy) |
| `v0.2` | 2026-12-14 | recogniser retrained with real Wikisource scan lines (Wikisource test 14.9% → 10.7% CER) |
| `v0.1.1` | 2026-12-12 | per-line confidence |
| `v0.1` | 2026-12-12 | first release |

Pin a version with `huggingface-cli download ahmadsy/arabic-ocr-nano --revision v0.5` or `snapshot_download(..., revision="v0.5")`. GitHub has the same tags. The v0.3 card, with its own tests, is at `--revision v0.3`.

## Citation

```bibtex
@software{arabic_ocr_nano_2026,
  title   = {arabic-ocr-nano: small printed Arabic book OCR with doubtful-word marks},
  author  = {ahmadsy},
  year    = {2026},
  version = {0.5.0},
  url     = {https://huggingface.co/ahmadsy/arabic-ocr-nano}
}
```
