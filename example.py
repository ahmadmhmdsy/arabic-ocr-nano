"""Minimal use: python example.py page.png"""
import sys
import numpy as np
from PIL import Image
from arabic_ocr_nano import Pipeline, Config

ocr = Pipeline(Config())                      # device: cuda if available, else cpu
gray = np.asarray(Image.open(sys.argv[1]).convert("L"))
res = ocr.page(gray)
print(res.text)                               # page text, one line per text row, in reading order
for row, (l, t, r, b), text in res.lines:     # every line box with its text
    print(row, (l, t, r, b), text)
