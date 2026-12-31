"""v0.4 from the command line: python -m arabic_ocr_nano.r035 page.png [more.png ...] [--json out.jsonl] [--web] [--no-marks]
Prints each page's text; words the readers doubt are shown as ⟦word⟧, and the first line says whether the page looks clean. --web reads without torch (ONNX Runtime + NumPy,
the browser path). The older arabic-ocr-nano command still reads the v0.3 way."""
import argparse, json, sys


def main(argv=None):
    a = argparse.ArgumentParser(prog="python -m arabic_ocr_nano.r035", description=__doc__.split("\n")[0])
    a.add_argument("images", nargs="+"); a.add_argument("--json", help="write text, words (doubt, mark), line boxes and page grade per page")
    a.add_argument("--web", action="store_true", help="no torch: ONNX Runtime + NumPy"); a.add_argument("--no-marks", action="store_true", help="skip the doubt reader (faster)")
    a = a.parse_args(argv)
    import numpy as np
    from .doubt_out import show, data
    from PIL import Image
    if a.web:
        from .web import WebBook; B = WebBook(marks=not a.no_marks)
    else:
        from . import Book; B = Book(marks=not a.no_marks)
    out = open(a.json, "w", encoding="utf-8") if a.json else None
    for f in a.images:
        P = B.page(np.asarray(Image.open(f).convert("L")))
        if len(a.images) > 1: print(f"== {f}")
        print(show(P))
        if out: out.write(json.dumps(dict(image=f, **data(P)), ensure_ascii=False) + "\n")
    if out: out.close()


if __name__ == "__main__":
    sys.exit(main())
