# Notices and attribution

The line detector was trained only on **synthetic images** that we rendered ourselves. Since v0.2 the recogniser is also trained on **line crops from public-domain book scans** (see *Scanned pages* below). Up to v0.1.1 both models used synthetic images only.

## Fonts

The images were rendered with Arabic font families from Google Fonts (https://github.com/google/fonts), all under the SIL Open Font License 1.1. Some families were used for training and the rest were held out for evaluation; all 34 are listed in `fonts.txt`. **No font files are distributed here.**

## Text

Text was used as rendering input and as the label strings:

- **Tashkeela** (Taha Zerrouki and Amar Balla, *Data in Brief*, 2017), GNU GPL v2: https://sourceforge.net/projects/tashkeela/
- **Arabic Wikipedia** (https://ar.wikipedia.org), CC BY-SA 4.0. The text is by Wikipedia contributors.

No corpus text is distributed here.

## Scanned pages (recogniser, since v0.2)

About 104,000 line crops were cut from 5,022 scanned pages of 190 books on Arabic Wikisource (https://ar.wikisource.org). Each crop's label is the matching span of the book's proofread Wikisource transcription.

- **Scans:** Wikimedia Commons files (https://commons.wikimedia.org). The Commons licence of every page used is **public domain** (5,020 pages) or **CC0** (2 pages).
- **Transcriptions:** text by Wikisource contributors, CC BY-SA 4.0 (the site licence; the underlying works are in the public domain).
- **Excluded:** books whose Commons credit names Hindawi, books with an unknown licence, and every book in our evaluation sets.

No scans, crops or transcription text are distributed here.

## Character language model (`lm.safetensors`, v0.3)

Trained on text only: the Wikisource transcription lines of the training books above, and Arabic Wikipedia text filtered to remove text that overlaps our evaluation sets. Both are CC BY-SA 4.0 (Wikisource and Wikipedia contributors). No text is distributed here.

## Evaluation data (not used for training)

KITAB-Bench, Misraj-DocOCR, SARD and held-out Arabic Wikisource books (books with no page in training) were used **only to measure** the model. Nothing from them is distributed here.
