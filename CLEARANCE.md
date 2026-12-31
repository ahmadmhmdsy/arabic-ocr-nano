# Clearance memo: publishing arabic-ocr-nano v0.4

*This is a reasoning aid, not legal advice or a fatwa. For a commercial launch, get review from a lawyer and a scholar.*

The v0.1 memo (code under MIT, weights under CC BY-SA 4.0, owner's decision of 2026-12-12) still applies. This memo covers only what v0.4 adds.

## What v0.4 adds

| Added | Source | Licence | Verdict |
|---|---|---|---|
| Two 1.46M-parameter readers (`b4_rec`, `b4_rec2`), a finder (`b4_det`), a 1.04M-parameter language model (`b4_lm`), and the M1 system (`m1_*`) used only to mark doubtful words | Trained by us | CC BY-SA 4.0, like the v0.3 weights | OK |
| 12 more Arabic font families for the synthetic lines | Google Fonts | OFL 1.1 (`fonts/manifest.json`, all 49 entries OFL-1.1) | OK. No font file is shipped. |
| Latin-note fonts: STIX General, DejaVu Serif, cmr10 | Shipped with matplotlib | STIX: OFL 1.1 (`LICENSE_STIX`). DejaVu: free, commercial use allowed (`LICENSE_DEJAVU`). cmr10: BaKoMa licence, **text not checked** (not in our matplotlib install). | OK for STIX and DejaVu. cmr10 is the weak point: it is one of 8 font slots for Latin notes, and no font file is shipped. |
| Latin-note words | A hand-written word bank, plus single words from Python's `pydoc_data` help texts | Our own list. The Python texts are under the PSF licence, which allows commercial use. Only single words are taken, shuffled. | OK |
| Label repair (hamza, final ya) | Our own checking reader | Our own work | OK |
| Code: joint reading, contents pages, Latin direction, raised marks, doubt marks, NumPy path for the browser | Written by us | MIT | OK |
| rapidfuzz, a new dependency | PyPI | MIT | OK. It is installed by the user, not shipped. |

## Not used for training (checked)

- **Nuqta (Apache-2.0)** drafted some reference texts for the judge pages. These were then corrected by hand and used only for scoring. No Nuqta output is in any training label.
- **OpenITI part B is excluded.** It is licensed for non-commercial use only.
- **PyMuPDF (AGPL)** was used only in our own development scripts. It is not shipped and is not a dependency.
- **Benchmarks and the R-035 judge pages:** scoring only. No item is shipped.

## Known weak points

- **Tashkeela (GPL-2.0).** Same as v0.1: CC BY-SA 4.0 does not formally satisfy GPL-2.0, if the weights were held to derive from Tashkeela. This is judged low risk, because the weights store no text.
- **cmr10:** licence text not read (see the table above).

## Decision

- **Cleared to publish,** under the same licences as v0.3 and with `NOTICE.md` updated.
- **Upload needs the owner's separate yes, with the targets named.**
