# Notices and attribution

Every model in this repo was trained by us from scratch. The line finders were trained only on **pages we drew ourselves** (synthetic). Since v0.2 the readers are also trained on **line crops from public-domain book scans**, described under *Scanned pages* below. Up to v0.1.1 everything was trained on synthetic images only.

## Fonts

The synthetic images were drawn with the fonts in `fonts.txt`:

- **Arabic text:** 49 font families from Google Fonts (https://github.com/google/fonts), all under the SIL Open Font License 1.1. Up to v0.3, 28 families were used for training. The new v0.4 synthetic lines draw from 40: the same 28 plus 12 more, less 3 that drew unreadable lines and were dropped. 7 families are kept out of training and used only for testing, and 2 are not used at all (`configs/fonts.yaml`).
- **Latin notes (v0.4):** STIX General (OFL 1.1), DejaVu Serif (Bitstream Vera / DejaVu licence) and Computer Modern cmr10 (BaKoMa licence), as shipped with matplotlib.

**No font files are distributed here.**

## Text

Text was used as drawing input and as the label strings:

- **Tashkeela** (Taha Zerrouki and Amar Balla, *Data in Brief*, 2017), GNU GPL v2: https://sourceforge.net/projects/tashkeela/
- **Arabic Wikipedia** (https://ar.wikipedia.org), CC BY-SA 4.0. The text is by Wikipedia contributors.
- **Latin notes (v0.4):** made-up book references. They were built from a hand-written list of common words, surnames, city names and abbreviations, plus single English words taken from Python's own help texts (`pydoc_data`, Python Software Foundation licence). No real reference was copied.

No corpus text is distributed here.

## Scanned pages (readers, since v0.2)

About 104,000 line crops were cut from 5,022 scanned pages of 190 books on Arabic Wikisource (https://ar.wikisource.org). Each crop's label is the matching span of the book's proofread Wikisource transcription.

- **Scans:** Wikimedia Commons files (https://commons.wikimedia.org). The Commons licence of every page used is **public domain** (5,020 pages) or **CC0** (2 pages).
- **Transcriptions:** text by Wikisource contributors, CC BY-SA 4.0 (the site licence; the underlying works are in the public domain).
- **Excluded:** books whose Commons credit names Hindawi, books with an unknown licence, and every book in our evaluation sets.
- **v0.4 label repair:** where a transcription spells a word differently from the print (hamza on alef, dots on final ya), the label was corrected to the printed spelling. The correction was made by a checking reader of our own, trained on our synthetic lines. No other system made or checked these labels.
- **v0.5 self-typed lines:** the v0.5 readers also trained on 70,149 line crops from unused pages (at most 6,136 pages) of 78 of the same training books (77 public domain, 1 CC0 on Commons). Their labels were typed by our own readers: four of our readers read each line three ways, and a line was kept only if the readings agreed closely. No transcription text, and no other system, made these labels.

No scans, crops or transcription text are distributed here.

## Character language models (`lm.safetensors` v0.3, `b4_lm` and `m1_lm` v0.4)

Trained on text only: the Wikisource transcription lines of the training books above, and Arabic Wikipedia text filtered to remove text that overlaps our evaluation sets. Both are CC BY-SA 4.0 (Wikisource and Wikipedia contributors). No text is distributed here.

## Software in the package

- **rapidfuzz** (MIT), used by the v0.4 doubt marks.
- **NumPy, OpenCV, Pillow, ONNX Runtime, PyTorch, safetensors:** installed by you, not shipped here. Each has its own licence.

## Evaluation data (not used for training)

The following were used **only to measure** the model. Nothing from them is distributed here:

- KITAB-Bench, Misraj-DocOCR and SARD;
- held-out Arabic Wikisource books (books with no page in training);
- the R-035 development and judge pages, which are scans from Wikimedia Commons (public domain, one CC0).

Some reference texts for the judge pages were first drafted with Nuqta (Apache-2.0) and then corrected by hand against the scans. They were used for scoring only, never for training.
