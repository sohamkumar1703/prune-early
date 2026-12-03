"""Tile the 9 slides of slides.pdf into one 3 x 3 poster page (poster.pdf).

    python poster/assemble.py
"""
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
slides = pymupdf.open(HERE / "slides.pdf")
w, h = slides[0].rect.width, slides[0].rect.height
poster = pymupdf.open()
page = poster.new_page(width=3 * w, height=3 * h)
for i in range(9):
    r, c = divmod(i, 3)
    page.show_pdf_page(pymupdf.Rect(c * w, r * h, (c + 1) * w, (r + 1) * h), slides, i)
for k in (1, 2):   # hairlines between slides
    page.draw_line((k * w, 0), (k * w, 3 * h), color=(0.84, 0.85, 0.86), width=0.6)
    page.draw_line((0, k * h), (3 * w, k * h), color=(0.84, 0.85, 0.86), width=0.6)
poster.save(HERE / "poster.pdf")
print("wrote", HERE / "poster.pdf")
