"""Poster as 12 slides for the course board. Slides 1-3 hold only the header above the line (the course covers
the rest with our panels), slides 4-12 are the 9 full content panels, placed 3 x 3 below the header.

Few words per slide: one title, one visual, one or two short lines. Style follows the team's
Google Slides poster (Cambria titles, Calibri text, navy and orange).

    pip install python-pptx
    python poster/make_figures.py      # curve.png is copied from final/
    python poster/make_pptx.py           # 12 slides: poster/poster.pptx
    python poster/make_pptx.py --single  # header strip + 9 panels on one slide: poster/poster_single.pptx
"""
import re
import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_TICK_LABEL_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
# Office palette as on the example board: dark gray text, green and periwinkle boxes, blue accents
NAVY, ORANGE, BLUE, GREY = RGBColor(0x26, 0x26, 0x26), RGBColor(0x38, 0x76, 0x1D), RGBColor(0x44, 0x72, 0xC4), RGBColor(0xBF, 0xBF, 0xBF)
CARD, MUTED, WHITE, RED = RGBColor(0xB4, 0xC7, 0xE7), RGBColor(0x59, 0x59, 0x59), RGBColor(0xFF, 0xFF, 0xFF), RGBColor(0xC0, 0x00, 0x00)
GREEN, GREENBAR, TITLE = RGBColor(0xA9, 0xD1, 0x8E), RGBColor(0x70, 0xAD, 0x47), RGBColor(0x40, 0x40, 0x40)
HEAD, BODY = "Calibri", "Calibri"
W, H, M = 13.333, 7.5, 0.55

SINGLE = "--single" in sys.argv
prs = Presentation()
HB = 1.42                 # height of the header strip left visible on the board
prs.slide_width, prs.slide_height = Inches(3 * W if SINGLE else W), Inches(HB + 3 * H if SINGLE else H)
BLANK = prs.slide_layouts[6]


class _OffsetShapes:
    """Shape collection that shifts every new shape by the panel's offset (single-slide mode)."""
    def __init__(self, shapes, dx, dy):
        self._s, self._dx, self._dy = shapes, dx, dy

    def add_shape(self, kind, x, y, w, h):
        return self._s.add_shape(kind, x + self._dx, y + self._dy, w, h)

    def add_textbox(self, x, y, w, h):
        return self._s.add_textbox(x + self._dx, y + self._dy, w, h)

    def add_picture(self, path, x, y, width=None, height=None):
        return self._s.add_picture(path, x + self._dx, y + self._dy, width, height)

    def add_chart(self, kind, x, y, w, h, data):
        return self._s.add_chart(kind, x + self._dx, y + self._dy, w, h, data)

    def add_connector(self, kind, x1, y1, x2, y2):
        return self._s.add_connector(kind, x1 + self._dx, y1 + self._dy, x2 + self._dx, y2 + self._dy)


class _Panel:
    def __init__(self, shapes):
        self.shapes = shapes


_board, _count, _hcount = None, 0, 0


def new_slide(header_only=False, dy=0.0):
    """One slide per panel, or (with --single) the next cell of one big slide. dy moves the whole panel up."""
    global _board, _count, _hcount
    if not SINGLE:
        sl = prs.slides.add_slide(BLANK)
        return _Panel(_OffsetShapes(sl.shapes, 0, Inches(-dy))) if dy else sl
    if _board is None:
        _board = prs.slides.add_slide(BLANK)
    if header_only:
        _hcount += 1
        return _Panel(_OffsetShapes(_board.shapes, Inches((_hcount - 1) * W), 0))
    r, c = divmod(_count, 3)
    _count += 1
    return _Panel(_OffsetShapes(_board.shapes, Inches(c * W), Inches(HB + r * H - dy)))


# small text printed on a letter-size card shrinks to about 0.8x, so the small sizes are raised a step
BUMP = {14: 16, 15: 16.5, 16: 17.5, 17: 18}     # sizes not listed here (such as 15.2) are used as given


def runs(p, text, size, color=NAVY, font=BODY, bold=False):
    """**x** bold, ^^x^^ orange bold, [[x]] red."""
    for part in re.split(r"(\*\*.+?\*\*|\^\^.+?\^\^|\[\[.+?\]\])", text):
        if not part:
            continue
        r = p.add_run()
        r.text = part[2:-2] if part[:2] in ("**", "^^", "[[") else part
        r.font.size, r.font.name = Pt(BUMP.get(size, size)), font
        r.font.bold = bold or part[:2] in ("**", "^^")
        r.font.color.rgb = ORANGE if part.startswith("^^") else RED if part.startswith("[[") else color


def text(s, x, y, w, h, lines, size=22, color=NAVY, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, font=BODY, space=6, bullets=False):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = anchor
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space)
        if bullets:
            ppr = p._p.get_or_add_pPr()
            ppr.set("marL", str(int(Inches(0.3)))); ppr.set("indent", str(-int(Inches(0.26))))
            clr = ppr.makeelement(qn("a:buClr"), {}); clr.append(clr.makeelement(qn("a:srgbClr"), {"val": "70AD47"})); ppr.append(clr)
            ppr.append(ppr.makeelement(qn("a:buChar"), {"char": "•"}))
        if isinstance(line, tuple):
            line, sz, col = line
            runs(p, line, sz, col, font)
        else:
            runs(p, line, size, color, font)
    return tb


def box(s, x, y, w, h, fill=CARD, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    b = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        b.adjustments[0] = 0.07
    b.fill.solid(); b.fill.fore_color.rgb = fill
    if line is None:
        b.line.fill.background()
    else:
        b.line.color.rgb = line; b.line.width = Pt(1.5)
    b.shadow.inherit = False
    return b


def stat(s, x, y, w, h, big, small, big_color=ORANGE, big_size=48, small_size=18, fill=None):
    box(s, x, y, w, h, fill=fill or GREEN)
    text(s, x + 0.2, y + 0.15, w - 0.4, h - 0.3, [(big, big_size, big_color)] + [(t, small_size, NAVY) for t in small.split("|")],
         font=HEAD, anchor=MSO_ANCHOR.MIDDLE, space=4)


def title(s, number, words, y):
    text(s, M, y - 0.05, W - 2 * M, 0.75, [(words, 36, TITLE)], font=HEAD, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space=0)


HEADBAND = RGBColor(0x2F, 0x55, 0x97)      # dark blue header band, white text


def picture(s, name, x, y, w=None, h=None):
    iw, ih = Image.open(HERE / name).size
    if w is None:
        w = h * iw / ih
    s.shapes.add_picture(str(HERE / name), Inches(x), Inches(y), width=Inches(w))
    return w, w * ih / iw


def arrow(s, x1, y1, x2, y2, color=NAVY):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color; c.line.width = Pt(2.5)
    ln = c.line._get_or_add_ln(); ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))


def bar_chart(s, x, y, w, h, cats, vals, colors, fmt='+0.00', horizontal=False, size=16, maxv=None):
    cd = CategoryChartData(); cd.categories = cats; cd.add_series("Gain", vals)
    kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    ch = s.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    ch.has_legend = False
    size = BUMP.get(size, size)
    ch.font.size, ch.font.name = Pt(size), BODY
    ch.font.color.rgb = NAVY
    plot = ch.plots[0]
    plot.gap_width = 45
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format, dl.number_format_is_linked = fmt, False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(size); dl.font.color.rgb = NAVY
    va, ca = ch.value_axis, ch.category_axis
    va.has_major_gridlines = False
    va.tick_label_position = XL_TICK_LABEL_POSITION.NONE
    va.format.line.fill.background()
    if maxv is not None:
        va.maximum_scale = maxv
    va.minimum_scale = 0 if not horizontal else None
    ca.format.line.color.rgb = GREY
    ca.tick_labels.font.size = Pt(size)
    for i, col in enumerate(colors):
        f = plot.series[0].points[i].format.fill
        f.solid(); f.fore_color.rgb = col
    return ch


TOP, Y0 = 1.6, 0.4        # title y as panels 1-3 were laid out (below the old header), and on the other panels
DY = 0.9                  # panels 1-3 move up by this, title pinned at Y0, so the title-to-content gap matches the rest

# ------------------------------------------------------------------ header slides
# As on the course's example board, only the strip above the line shows, the course sticks our 9 panels over the rest.
# Same dark banner style as before, but each card is printed and glued on its own, so each one carries complete text.
BAND, PALE = RGBColor(0x1B, 0x2A, 0x4A), RGBColor(0xC9, 0xD6, 0xEE)   # dark navy banner, pale blue sub-text
for k in range(3):
    s = new_slide(header_only=True)
    box(s, -0.01, 0, W + 0.02, 1.3, fill=BAND, shape=MSO_SHAPE.RECTANGLE)
    ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(0), Inches(1.35), Inches(W), Inches(1.35))
    ln.line.color.rgb = GREENBAR; ln.line.width = Pt(4)
    if k == 0:
        text(s, M, 0.06, 1.9, 1.18, [("GROUP", 16, PALE), ("**52**", 46, WHITE)], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space=0)
        text(s, M + 2.45, 0.06, W - M - (M + 2.45), 1.18, [("**10-423/623/723 Generative AI**", 26, WHITE),
                                                        ("Fall 2026", 18, PALE)], anchor=MSO_ANCHOR.MIDDLE, space=2)
    elif k == 1:
        text(s, M, 0.06, W - 2 * M, 1.18, [("**Prune Early: Judging Physics from the First Second of Video Generation**", 26, WHITE)],
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space=0)
    else:           # official CMU wordmark (white on red), from CMU's brand site, saved as poster/cmu_logo.png
        text(s, M, 0.06, W - 2 * M - 1.3, 1.18, [("**Soham Kumar, Shreenidhi Sathyanarayanan, Aniruddha Mukherjee**", 22, WHITE),
                                              ("Carnegie Mellon University", 18, PALE)], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space=2)
        s.shapes.add_picture(str(HERE / "cmu_logo.png"), Inches(W - M - 1.1), Inches(0.1), width=Inches(1.1))

# ------------------------------------------------------------------ 1
s = new_slide(dy=DY)
title(s, 1, "GeoPhys++ needs the full video, we judge at 1 s", Y0 + DY)
# left: best of N on one A100 (MAGI-1 4.5B timing logs, 39.9 min per 5 s video, first second 18.0 min)
text(s, M, 2.3, 4.1, 0.65, ["**Best of 16 costs 10.6 A100 hours per scenario**"], size=17)
x0, xe = M + 1.05, M + 4.1
x1 = x0 + (xe - x0) * 18.0 / 39.9
text(s, x0 - 0.1, 3.0, 2.0, 0.35, [("**1 s at 18 min**", 15, ORANGE)], size=15)
text(s, xe - 2.0, 3.0, 2.0, 0.35, ["**5 s at 39.9 min**"], size=15, align=PP_ALIGN.RIGHT)
for k, (name, kept) in enumerate([("Seed 1", True), ("Seed 2", False), ("Seed 3", False), ("Seed 16", False)]):
    yy = 3.55 + k * 0.75
    text(s, M, yy, x0 - M - 0.08, 0.42, [name], size=15, align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
    box(s, x0, yy, x1 - x0, 0.42, fill=GREENBAR, shape=MSO_SHAPE.RECTANGLE)
    box(s, x1, yy, xe - x1, 0.42, fill=BLUE if kept else RGBColor(0xD9, 0xD9, 0xD9), shape=MSO_SHAPE.RECTANGLE)
    text(s, x1, yy, xe - x1, 0.42, ["kept" if kept else "stopped"], size=14, color=WHITE if kept else NAVY,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
d = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(3.4), Inches(x1), Inches(6.45))
d.line.color.rgb = NAVY; d.line.width = Pt(2.5); d.line.dash_style = 4
# middle: GeoPhys++ falls to a random pick when it sees only 1 s (MAGI-1 24B, 16 candidates, official scorer)
CX1, CW1 = M + 4.4, 4.45
text(s, CX1, 2.3, CW1, 0.4, ["**MAGI-1 24B, best of 16 (Physics-IQ)**"], size=16, align=PP_ALIGN.CENTER)
ch = bar_chart(s, CX1, 2.75, CW1, 2.95, ["Oracle", "GeoPhys++\n5 s", "GeoPhys++\n1 s", "MAGI-1 24B\nno verifier"], [65.13, 59.79, 50.23, 50.71],
               [HEADBAND, BLUE, GREY, RGBColor(0x7F, 0x7F, 0x7F)], fmt="0.0", size=14)
ch.value_axis.minimum_scale, ch.value_axis.maximum_scale = 40, 70
text(s, CX1, 6.2, CW1, 0.4, ["At 1 s GeoPhys++ is no better than no verifier."], size=16, align=PP_ALIGN.CENTER)
# right: related work
RX1 = CX1 + CW1 + 0.3
box(s, RX1, 2.3, W - M - RX1, 4.3, fill=CARD)
text(s, RX1 + 0.15, 2.35, W - M - RX1 - 0.3, 4.2,
     [("**Related work**", 18, NAVY),
      ("Physics verifiers GeoPhys++, V\u2011JEPA 2, VideoScore2 and TRAJAN all score the finished video.", 16, NAVY),
      ("Best-of-N with a verifier helps, but pays for every candidate in full.", 16, NAVY),
      ("**We judge from the first second instead.**", 16, NAVY)], space=10, anchor=MSO_ANCHOR.MIDDLE)
box(s, M, 6.95, W - 2 * M, 0.95, fill=GREEN)
text(s, M + 0.2, 6.95, W - 2 * M - 0.4, 0.95, ["**Our goal is to pick the best video after 1 s and stop the rest.**",
                                               ("MAGI-1 makes video one chunk (about 1 s) at a time, so the first second exists early.", 17, NAVY)],
     size=24, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space=2)

# ------------------------------------------------------------------ 2
# Methodology. Top row chooses the judge on the public MAGI-1 24B videos, bottom row tests the frozen judge on
# our MAGI-1 4.5B videos. Same column = same step. True scores always come from the full 5 s video.
s = new_slide(dy=DY)
title(s, 2, "Methodology", Y0 + DY)
BW, BG, BH = 1.86, 0.25, 1.7
XC = [M + 0.05 + k * (BW + BG) for k in range(6)]


def flow(y, label, cells, color):
    text(s, M, y, W - 2 * M, 0.42, [(f"**{label}**", 20, color)], size=20)
    for k, (head, sub, fill) in enumerate(cells):
        box(s, XC[k], y + 0.48, BW, BH, fill=fill)
        text(s, XC[k] + 0.06, y + 0.48, BW - 0.12, BH, [(f"**{head}**", 16.5, NAVY), (sub, 15.2, NAVY)],
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space=3)
        if k:
            arrow(s, XC[k] - BG + 0.02, y + 0.48 + BH / 2, XC[k] - 0.02, y + 0.48 + BH / 2)


flow(2.25, "Choose the judge on MAGI-1 24B (public videos)",
     [("3,168 videos", "198 scenarios × 16 seeds", CARD), ("First 24 frames", "the first second only", CARD),
      ("Motion masks", "frames 1 to 23", CARD), ("11 motion signals", "area, timing, agreement", CARD),
      ("Greedy search", "best Spearman with the true 5 s score", CARD), ("Freeze", "area + overlap + correlation", GREEN)], HEADBAND)
flow(4.85, "Test the frozen judge on MAGI-1 4.5B (our videos)",
     [("528 test videos", "66 center scenarios × 8 seeds", CARD), ("Stop at 1 s", "24 frames per candidate", CARD),
      ("Motion masks", "the same steps", CARD), ("Frozen judge", "sum of the 3 signals", GREEN),
      ("Keep the top one", "stop the others", CARD), ("Physics-IQ", "true 5 s score of the pick", CARD)], ORANGE)
arrow(s, XC[5] + BW / 2, 2.25 + 0.48 + BH, XC[3] + BW / 2 + 0.3, 4.85 + 0.48, GREENBAR)
text(s, M, 7.0, W - 2 * M, 0.9, ["**Task.** Physics-IQ gives the model 3 s of a real video, the model makes the next 5 s, and the score compares its motion with the real 5 s.",
                                 "The judge never sees past 1 s. We finished every test video only to grade the pick."],
     size=15, space=4, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.BOTTOM)
def tint(v):
    return RGBColor(*[round(255 + (c - 255) * v) for c in (0x44, 0x72, 0xC4)])


# ------------------------------------------------------------------ 3
# Slide 3 does the motion-mask recipe by hand on a toy ball falling down the middle column. Slide 4 runs the same steps
# on one real MAGI-1 4.5B candidate (ball in sand, seed 1), images from poster/make_mask_images.py. Recipe as in
# external/physics-IQ-benchmark/physiq/binary_mask_generator.py and prune_early/early_signals.py (motion_grid).
s = new_slide(dy=DY)
title(s, 3, "How we understand motion in videos", Y0 + DY)
CELL = 0.36


def toy_grid(s, cx, y, cells, label, R=3, C=3, scale=1):
    x = cx - C / 2 * CELL
    for r in range(R):
        for c in range(C):
            v = cells.get((r, c), 0)
            box(s, x + c * CELL, y + r * CELL, CELL, CELL, fill=tint(min(v / scale, 1)), line=GREY, shape=MSO_SHAPE.RECTANGLE)
            if v:
                tb = text(s, x + c * CELL, y + r * CELL, CELL, CELL, [f"{v:g}"], size=14, color=WHITE if v / scale > 0.45 else NAVY,
                          align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space=0)
                tb.text_frame.word_wrap = False
                tb.text_frame.margin_left = tb.text_frame.margin_right = tb.text_frame.margin_top = tb.text_frame.margin_bottom = 0
    tb = text(s, cx - 0.72, y + R * CELL + 0.02, 1.44, 0.3, [label], size=14, align=PP_ALIGN.CENTER, space=0)
    tb.text_frame.word_wrap = False


gx = [1.95, 3.4, 4.85, 6.3]
for k, lab in enumerate(["Frame 1", "Frame 2", "Frame 3"]):
    toy_grid(s, gx[k], 2.27, {(k, 1): 1}, lab)
steps = [("Frame 2", 4.3, [({(0, 1): 0.7, (1, 1): 0.3}, "bg = .7 f1 + .3 f2"), ({(0, 1): 0.7, (1, 1): 0.7}, "|f2 − bg|"),
                            ({(0, 1): 1, (1, 1): 1}, "mask 2"),
                            ({(0, 1): 2, (1, 1): 2, (2, 1): 1}, "motion map", 2)]),
         ("Frame 3", 5.95, [({(0, 1): 0.49, (1, 1): 0.21, (2, 1): 0.3}, "bg = .7 bg + .3 f3"),
                           ({(0, 1): 0.49, (1, 1): 0.21, (2, 1): 0.7}, "|f3 − bg|"),
                           ({(0, 1): 1, (1, 1): 1, (2, 1): 1}, "mask 3"),
                           ({(0, 1): 1, (1, 1): 1, (2, 1): 1}, "OR = area mask")])]
for name, y, grids in steps:
    text(s, M, y, gx[0] - 1.5 * CELL - M - 0.05, 3 * CELL, ["**" + name + "**"], size=14.5, anchor=MSO_ANCHOR.MIDDLE)
    for k, (cells, lab, *sc) in enumerate(grids):
        toy_grid(s, gx[k], y, cells, lab, scale=sc[0] if sc else 1)
        if k:
            arrow(s, gx[k - 1] + 0.56, y + 1.5 * CELL, gx[k] - 0.56, y + 1.5 * CELL, color=GREENBAR if k == 3 else NAVY)
arrow(s, gx[2] + 0.5, 5.95 + 0.05, gx[3] - 0.5, 4.3 + 3 * CELL - 0.05, color=GREENBAR)   # mask 3 also feeds the sum
arrow(s, gx[2] + 0.5, 4.3 + 3 * CELL - 0.05, gx[3] - 0.5, 5.95 + 0.05, color=GREENBAR)   # and mask 2 feeds the OR
tb = text(s, gx[3] - 1.0, 3.93, 2.0, 0.32, [("**Step 6. Over frames**", 14.2, GREENBAR)], align=PP_ALIGN.CENTER, space=0)
tb.text_frame.word_wrap = False
for cx_, lab_ in ((gx[0], "Step 2. Background"), ((gx[1] + gx[2]) / 2, "Step 3. Difference, threshold")):
    tb = text(s, cx_ - 1.3, 3.93, 2.6, 0.32, [("**" + lab_ + "**", 14.2, HEADBAND)], align=PP_ALIGN.CENTER, space=0)
    tb.text_frame.word_wrap = False
# right: the blur kernel and opening / closing on a grid
RX = 7.25
text(s, RX, 2.3, W - M - RX, 0.4, ["**Step 1. Gray + blur**"], size=15)
bw = (W - M - RX - 0.55) / 2
box(s, RX, 2.8, bw, 0.95, fill=CARD)
text(s, RX, 2.8, bw, 0.95, [("**Frame**", 16, NAVY), ("colour pixels", 15.2, NAVY)], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space=0)
arrow(s, RX + bw + 0.08, 3.27, RX + bw + 0.47, 3.27)
box(s, RX + bw + 0.55, 2.8, bw, 0.95, fill=GREEN)
text(s, RX + bw + 0.55, 2.8, bw, 0.95, [("**Gray + blur**", 16, NAVY), ("5 × 5 Gaussian convolution", 15.2, NAVY)],
     align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space=0)
text(s, RX, 3.8, W - M - RX, 0.4, ["Averages each pixel with its neighbours, so noise is not motion."], size=14)
text(s, RX, 4.6, W - M - RX, 0.4, ["**Step 4. Open, then close**"], size=15)
MORPH = [["00000000000000", "00000000000000", "00111111100100", "00111111100000", "00111111100000", "00111011100100",
          "00111111100100", "00111111100100", "00111111100100", "00000000000000", "00000000000000"],
         ["00000000000000", "00000000000000", "00000000000000", "00011111000000", "00010001000000", "00010001000000",
          "00010001000000", "00011111000000", "00000000000000", "00000000000000", "00000000000000"],
         ["00000000000000", "00000000000000", "00111111100000", "00111111100000", "00111111100000", "00111011100000",
          "00111111100000", "00111111100000", "00111111100000", "00000000000000", "00000000000000"],
         ["00000000000000", "01111111110000", "01111111110000", "01111111110000", "01111111110000", "01111111110000",
          "01111111110000", "01111111110000", "01111111110000", "01111111110000", "00000000000000"],
         ["00000000000000", "00000000000000", "00111111100000", "00111111100000", "00111111100000", "00111111100000",
          "00111111100000", "00111111100000", "00111111100000", "00000000000000", "00000000000000"]]
MC2 = 0.1
for k, (idx, lab) in enumerate([(0, "Mask"), (2, "Open"), (4, "Close")]):
    x = RX + k * (14 * MC2 + 0.45)
    box(s, x, 5.05, 14 * MC2, 11 * MC2, fill=WHITE, line=GREY, shape=MSO_SHAPE.RECTANGLE)
    for r, row in enumerate(MORPH[idx]):
        for c, ch_ in enumerate(row):
            if ch_ == "1":
                box(s, x + c * MC2, 5.05 + r * MC2, MC2, MC2, fill=BLUE, line=WHITE, shape=MSO_SHAPE.RECTANGLE)
    text(s, x - 0.1, 5.05 + 11 * MC2 + 0.02, 14 * MC2 + 0.2, 0.3, [lab], size=14, align=PP_ALIGN.CENTER, space=0)
    if k:
        arrow(s, x - 0.4, 5.05 + 5.5 * MC2, x - 0.06, 5.05 + 5.5 * MC2)
text(s, RX, 6.55, W - M - RX, 1.2, ["**Open** = erode (min), then dilate (max). Removes specks and thin lines.",
                                    "**Close** = dilate, then erode. Fills small holes. (3 × 3 window shown, 5 × 5 used.)"], size=14, space=2)
text(s, M, 7.55, 6.6, 0.55, ["Toy ball falls down the middle column. Ball = 1, wall = 0, moving if the difference is > 0.04 (10 of 255)."],
     size=14, color=MUTED, anchor=MSO_ANCHOR.BOTTOM)

# ------------------------------------------------------------------ 3b
s = new_slide()
title(s, 4, "From a falling ball to a motion mask", Y0)
IW, GAPX = 2.2, 0.3
XS = [M + k * (IW + GAPX) for k in range(5)]


def shot(s, name, x, y, lines):
    _, h = picture(s, "mm/" + name, x, y, w=IW)
    text(s, x - 0.1, y + h + 0.03, IW + 0.2, 0.5, lines, size=15.2, align=PP_ALIGN.CENTER, space=0)
    return h


rows = [[("frame4.png", ["**Frame 4**, ball falling"]), ("blur.png", ["**1. Gray + blur**"]),
         ("background.png", ["**2. Background**"]), ("diff.png", ["**|frame − bg|**, × 4 to show"]),
         ("threshold.png", ["**3. Threshold**, > 10"])],
        [("clean.png", ["**4. Open, then close**"]), ("pooled.png", ["**5. Pool to 18 × 32**"])]]
for i, row in enumerate(rows):
    y = 1.3 + i * 2.0
    for k, (name, lines) in enumerate(row):
        h = shot(s, name, XS[k], y, lines)
        if k:
            arrow(s, XS[k] - GAPX + 0.04, y + h / 2, XS[k] - 0.04, y + h / 2)
# step 6 branches: the per-frame pooled grids are combined over frames 1 to 23 in two ways
BX, BW = XS[2] + 0.55, 1.75
py = 3.3 + IW * 540 / 960 / 2
for j, (name, head, sub) in enumerate([("area.png", "6a. OR over frames → area mask", "moved in any frame, used by area and overlap"),
                                       ("motion.png", "6b. Sum over frames → motion map", "how much each cell moved, used by correlation")]):
    yy = 3.0 + j * 1.25
    _, hh = picture(s, "mm/" + name, BX, yy, w=BW)
    arrow(s, XS[1] + IW + 0.05, py, BX - 0.06, yy + hh / 2, color=GREENBAR)
    text(s, BX + BW + 0.15, yy, W - M - BX - BW - 0.15, hh, [("**" + head + "**", 15, NAVY), (sub, 14, NAVY)],
         anchor=MSO_ANCHOR.MIDDLE, space=1)
mw = (W - 2 * M - 3 * 0.2) / 4
for k, (name, what) in enumerate([("Spatial IoU", "right places, any time?"), ("Spatiotemporal IoU", "right places and moments?"),
                                  ("Weighted spatial IoU", "moving for the right time?"), ("MSE", "how close are the pixels?")]):
    x = M + k * (mw + 0.2)
    box(s, x, 5.55, mw, 0.9, fill=GREEN if k < 3 else CARD)
    text(s, x + 0.08, 5.55, mw - 0.16, 0.9, [("**" + name + "**", 17, NAVY), (what, 14, NAVY)], font=HEAD, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE, space=0)
text(s, M, 6.45, W - 2 * M, 0.8, ["Steps 1 to 4 run on every frame (frame 4 shown). Physics-IQ scores those masks, and our judge adds steps 5 and 6."],
     size=15, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.BOTTOM)

# ------------------------------------------------------------------ 4
# Toy example: 4 candidates of a falling ball, motion on a 4 x 5 grid. The numbers are the
# frozen judge's own signals on these toy grids (prune_early/frozen_judge.py, signals_from_grids).
s = new_slide()
title(s, 4, "Our judge asks if the candidates agree on motion", Y0)
sigs = [("Area", "how much of the frame moves"), ("Overlap", "moves where the others move"),
        ("Correlation", "motion map like the others'")]
for k, (t, sub) in enumerate(sigs):
    yy = 1.4 + k * 1.15
    box(s, M, yy, 3.7, 0.95, fill=CARD if k == 2 else GREEN)
    text(s, M + 0.15, yy + 0.03, 3.4, 0.9, [("**" + t + "**", 21, NAVY), (sub, 17, NAVY)], anchor=MSO_ANCHOR.MIDDLE, space=1)
text(s, M, 4.95, 3.7, 1.2, [("Each signal is rescaled among the candidates, then the three are added.", 17, MUTED)])
# motion maps = how many frames each cell moved (B bounces back through two cells, D flickers in two corners)
toy = [("A falls", {(0, 1): 1, (1, 1): 1, (2, 1): 1, (3, 1): 1}, ("0.20", "0.27", "0.18"), "2nd"),
       ("B bounces", {(0, 1): 1, (1, 1): 1, (2, 1): 2, (3, 1): 2, (3, 2): 1}, ("0.25", "0.27", "0.17"), "kept"),
       ("C is frozen", {}, ("0", "0", "0"), "dropped"),
       ("D flickers", {(0, 3): 1, (0, 4): 2, (1, 4): 1, (2, 4): 1, (3, 3): 1, (3, 4): 2, (1, 0): 1}, ("0.35", "0", "−0.23"), "dropped")]
cell, gx0, gap = 0.22, 5.85, 0.5
gw = 5 * cell
VY = [3.95, 4.32, 4.69]
for lab, yy, col in (("Area mask", 1.8, GREENBAR), ("Motion map", 2.9, BLUE)):
    text(s, 4.3, yy, 1.45, 4 * cell, [("**" + lab + "**", 15, col)], align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
for r, lab in enumerate(["Area", "Overlap", "Corr."]):
    text(s, 4.45, VY[r], 1.3, 0.36, [lab], size=16, color=NAVY, align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
for k, (lab, mp, vals, verdict) in enumerate(toy):
    x = gx0 + k * (gw + gap)
    kept = verdict == "kept"
    text(s, x - 0.3, 1.3, gw + 0.6, 0.45, [("**" + lab + "**" if kept else lab, 15, NAVY)], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    for yy, motion in ((1.8, False), (2.9, True)):
        frame = box(s, x - 0.06, yy - 0.06, gw + 0.12, 4 * cell + 0.12, fill=WHITE, line=GREENBAR if kept else GREY, shape=MSO_SHAPE.RECTANGLE)
        if kept:
            frame.line.width = Pt(3)
        for rr in range(4):
            for cc in range(5):
                v = mp.get((rr, cc), 0)
                fill = (tint(v / 2) if v else RGBColor(0xED, 0xED, 0xED)) if motion else (BLUE if v else RGBColor(0xED, 0xED, 0xED))
                box(s, x + cc * cell, yy + rr * cell, cell - 0.02, cell - 0.02, fill=fill, shape=MSO_SHAPE.RECTANGLE)
                if motion and v:
                    tb = text(s, x + cc * cell, yy + rr * cell, cell - 0.02, cell - 0.02, [f"**{v}**"], size=12,
                              color=WHITE if v > 1 else NAVY, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space=0)
                    tb.text_frame.word_wrap = False
                    tb.text_frame.margin_left = tb.text_frame.margin_right = tb.text_frame.margin_top = tb.text_frame.margin_bottom = 0
    for r, v in enumerate(vals):
        text(s, x - 0.2, VY[r], gw + 0.4, 0.36, [v], size=16, color=(BLUE if r == 2 else GREENBAR) if kept else NAVY, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    vb = box(s, x - 0.1, 5.15, gw + 0.2, 0.45, fill=GREENBAR if kept else RGBColor(0xD9, 0xD9, 0xD9))
    text(s, x - 0.1, 5.15, gw + 0.2, 0.45, [("**" + verdict + "**", 16, WHITE if kept else NAVY)], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
text(s, 4.45, 5.7, W - M - 4.45, 0.7, ["**Toy ball drop**, one candidate per column after step 6. **B** moves where the others move and covers the most. **D** moves most, but alone. **C** never moves."],
     size=15, space=0)
text(s, M, 6.45, W - 2 * M, 0.8, ["**No training.** Every candidate continues the same real video, so shared motion is likely right, while errors differ by seed."],
     size=17, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.BOTTOM)

# ------------------------------------------------------------------ 5
s = new_slide()
title(s, 5, "Beats every baseline at 1 s", Y0)
# pick quality at 1 s on both models (final/main.tex Table 1, official Physics-IQ Verified scorer, center camera of 4.5B)
rows = [("TRAJAN", 49.92, 40.71), ("V-JEPA 2", 49.68, 43.99), ("VideoScore2", 49.38, 44.45),
        ("Random", 50.71, 44.51), ("GeoPhys++", 50.23, 45.29), ("Area only", 51.29, 46.26), ("Overlap", 52.51, 47.44),
        ("Corr.", 52.60, 47.87), ("Our judge", 53.48, 48.97), ("Oracle", 65.13, 58.76)]
cw = (W - 2 * M - 0.4) / 2
for k, (lab, lo, hi) in enumerate([("MAGI-1 24B, 16 candidates (judge chosen here)", 45, 68),
                                   ("MAGI-1 4.5B, 8 candidates, 66 scenarios (test)", 38, 62)]):
    cats = [r[0] for r in rows if r[1 + k] is not None]
    vals = [r[1 + k] for r in rows if r[1 + k] is not None]
    cols = [GREENBAR if c == "Our judge" else BLUE if c == "Oracle" else RGBColor(0x7F, 0x7F, 0x7F) if c == "Random" else GREY for c in cats]
    x = M + k * (cw + 0.4)
    text(s, x, 1.25, cw, 0.45, [f"**{lab}**"], size=19, align=PP_ALIGN.CENTER)
    ch = bar_chart(s, x, 1.7, cw, 4.75, cats, vals, cols, fmt="0.00", horizontal=True, size=14)
    ch.plots[0].gap_width = 35
    pa = ch._chartSpace.chart.plotArea          # fixed plot area so long labels such as VideoScore2 are not cut
    pa.insert(0, pa.makeelement(qn("c:layout"), {}))
    ml = pa[0].makeelement(qn("c:manualLayout"), {}); pa[0].append(ml)
    for tag, v in (("layoutTarget", "inner"), ("xMode", "edge"), ("yMode", "edge"), ("x", "0.2"), ("y", "0.02"), ("w", "0.68"), ("h", "0.96")):
        ml.append(ml.makeelement(qn("c:" + tag), {"val": v}))
    ch.value_axis.minimum_scale, ch.value_axis.maximum_scale = lo, hi
text(s, M, 6.45, W - 2 * M, 0.8, ["On 4.5B our judge gains **+4.46** over random (95% CI +2.49 to +6.61) and is the best 1 s pick on both models.",
                                 "Published verifiers favour still videos. Correlation with first-second motion is −0.60 for TRAJAN, −0.48 for GeoPhys++, +0.44 for ours."],
     size=15, space=3, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.BOTTOM)

# ------------------------------------------------------------------ 8
# Pruning curve (final/main.tex Figure 2 and Table 3, analysis/compare_main.py) and, beside it, the mean score of the
# judge's top K against the rest (poster/make_kept_dropped.py). Costs are A100 GPU time in full videos, 4.5B, 8 candidates.
s = new_slide()
title(s, 8, "Stopping early saves GPU time and keeps the quality", Y0)
col = (W - 2 * M - 0.4) / 2                      # two equal columns, a chart and a box in each
for k, (img, head) in enumerate((("curve_poster.png", "All videos finished, our judge beats GeoPhys++"),
                                 ("kept_dropped.png", "Passing more candidates at 1 s lowers the gain"))):
    cx = M + k * (col + 0.4)
    text(s, cx, 1.28, col, 0.42, [f"**{head}**"], size=19, align=PP_ALIGN.CENTER)
    pw, ph = picture(s, img, cx + (col - 5.05) / 2, 1.72, w=5.05)
box(s, M, 5.5, col, 1.0, fill=CARD)
text(s, M + 0.15, 5.5, col - 0.3, 1.0, [("**Best-of-M, M full videos**", 17, RGBColor(0xC5, 0x5A, 0x11)),
     ("Our judge is ahead from M = 4 on. At M = 8 it scores 48.97 against 46.00 for GeoPhys++.", 15, NAVY)],
     anchor=MSO_ANCHOR.MIDDLE, space=2)
stat(s, M + col + 0.4, 5.5, col, 1.0, "48% GPU time saved at K = 1",
     "Keeping only the top 1 gives the same 48.97 for 4.15 videos. Each extra one kept is weaker.", NAVY, 20, 15, fill=GREEN)
text(s, M, 6.6, W - 2 * M, 0.7, ["4.15 = 8 × 0.45 (first second of all 8) + 1 × 0.55 (rest of the kept one) full videos. Means over 66 scenarios, 8 candidates.",
                                 "Includes the judge, 1.4 s per scenario on a laptop CPU. Projected from timed full runs. GPU time, not wall-clock."], size=14, color=MUTED, align=PP_ALIGN.CENTER, space=2, anchor=MSO_ANCHOR.BOTTOM)

# ------------------------------------------------------------------ 8
# Two test scenarios (poster/make_example_images.py). Top row of each is the real video, the end of the 3 s given
# and the first 1.5 s that follow. Below, the same moments of our judge's pick and of GeoPhys++'s pick (full 5 s).
# Scores from outputs/magi_4.5B/distill_4.5B_main/per_video_scores.csv, 8 candidates, center camera, 4.5B.
s = new_slide()
title(s, 8, "Our judge picks the video that moves like the real one", Y0)
LW, FW, GAP = 1.75, 1.05, 0.04
FH = FW * 9 / 16
OFF8 = (W - 2 * M - (LW + 8 * FW + 7 * GAP + 0.22)) / 2      # centre the block
X0 = M + OFF8 + LW
XS8 = [X0 + k * (FW + GAP) + (0.22 if k >= 3 else 0) for k in range(8)]
for k, lab in enumerate(["2 s", "2.5 s", "3 s", "+0.25 s", "+0.5 s", "+0.75 s", "+1 s", "+1.5 s"]):
    text(s, XS8[k], 1.43, FW, 0.3, [lab], size=14, color=MUTED, align=PP_ALIGN.CENTER)
text(s, XS8[0], 1.18, 3 * FW + 2 * GAP, 0.28, ["**end of the 3 s given**"], size=14, color=MUTED, align=PP_ALIGN.CENTER)
text(s, XS8[3], 1.18, 5 * FW + 4 * GAP, 0.28, ["**what follows, real and generated**"], size=14, color=MUTED, align=PP_ALIGN.CENTER)
for e, (sid, name, cat, js, gs, jt, gt) in enumerate([("0134", "Paper falls into a bowl", "Fluid dynamics", "57.5", "45.5", "drops into the bowl", "hangs in the air, then fades"),
                                              ("0155", "Ball rolls to a kettlebell beside a mirror", "Optics", "63.6", "50.1", "rolls to the kettlebell", "rolls a little, then stops")]):
    y0 = 1.68 + e * 2.4
    text(s, M + OFF8, y0, W - 2 * M, 0.32, [f"**{name}** ({cat})"], size=15)
    for r, (kind, lab, col, score, what) in enumerate([("real", "Real video", NAVY, None, None), ("judge", "Our judge", GREENBAR, js, jt),
                                                 ("geophys", "GeoPhys++", RED, gs, gt)]):
        y = y0 + 0.36 + r * (FH + 0.06)
        text(s, M + OFF8, y, LW - 0.1, FH, [(f"**{lab}**", 14, col)] + ([(score, 18, col)] if score else []),
             align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE, space=0)
        if what:
            text(s, XS8[0] - 0.4, y, 3 * FW + 2 * GAP + 0.5, FH, [(f"Its {'paper' if sid == '0134' else 'ball'} {what}", 15, col)],
                 align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
        frames = ([f"ex{sid}_input_{t}.png" for t in range(3)] if kind == "real" else [None] * 3) + \
                 [f"ex{sid}_{kind}_{t}.png" for t in range(5)]
        for k, f in enumerate(frames):
            if f is None:
                continue
            if kind != "real":
                box(s, XS8[k] - 0.025, y - 0.025, FW + 0.05, FH + 0.05, fill=col, shape=MSO_SHAPE.RECTANGLE)
            s.shapes.add_picture(str(HERE / "mm" / f), Inches(XS8[k]), Inches(y), width=Inches(FW))
text(s, M, 6.4, W - 2 * M, 0.85, ["Physics-IQ score of each pick out of 8. GeoPhys++ sees the full 5 s, our judge only the first 1 s.",
                                 "**Where it fails.** Our pick is below random in 19 of 66 scenarios. When a duck drops into a box, no candidate drops it in early, "
                                 "and the judge keeps one where it keeps moving, the worst of the 8 (5.0, best 31.1)."],
     size=15.2, color=NAVY, align=PP_ALIGN.CENTER, space=2, anchor=MSO_ANCHOR.BOTTOM)

# ------------------------------------------------------------------ 9
s = new_slide()
title(s, 9, "Positive in every physics category, and grows with N", Y0)
cw9 = (W - 2 * M - 0.5) / 2
for k, (cats, vals, mx, col, lab, note) in enumerate([
        (["Solid (38)", "Fluids (15)", "Optics (8)", "Thermo (3)", "Magnet. (2)"], [3.81, 3.72, 4.55, 12.44, 10.24], 14.5, GREENBAR,
         "Gain by physics category (scenarios)", "Over a random pick, seeds 0–7. CI above 0 for Solid and Optics."),
        (["2", "4", "8", "12", "16"], [1.35, 1.63, 2.48, 2.79, 3.29], 4, BLUE,
         "Gain by number of candidates N", "Over a random pick, 16 center seeds, 200 random sets per N.")]):
    x = M + k * (cw9 + 0.5)
    text(s, x, 1.15, cw9, 0.4, [f"**{lab}**"], size=18, align=PP_ALIGN.CENTER)
    bar_chart(s, x, 1.5, cw9, 2.55, cats, vals, [col] * 5, fmt="+0.00", size=14, maxv=mx)
    text(s, x, 4.05, cw9, 0.35, [note], size=15.2, color=MUTED, align=PP_ALIGN.CENTER)
box(s, M, 4.5, W - 2 * M, 1.45, fill=CARD)
text(s, M + 0.2, 4.5, 2.1, 1.45, [("+2.60", 30, NAVY), ("**Wan 2.2**", 14, NAVY), ("16 seeds", 14, NAVY)], font=HEAD, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space=0)
text(s, M + 2.3, 4.5, 2.1, 1.45, [("+0.78", 30, NAVY), ("**Cosmos3**", 14, NAVY), ("4 seeds", 14, NAVY)], font=HEAD, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space=0)
text(s, M + 4.6, 4.5, W - 2 * M - 4.8, 1.45,
     [("**Beyond MAGI-1, selection only.** Signals re-chosen by the same search. Both models denoise the whole clip at once "
       "(Wan 2.2 by flow matching), so stopping early saves no compute there.", 15.5, NAVY),
      ("**Future work.** Measure the compute gain on more public autoregressive video models.", 15.5, NAVY)],
     anchor=MSO_ANCHOR.MIDDLE, space=4)
text(s, M, 6.05, W - 2 * M, 1.2,
     [("**AI use.** Claude (Claude Code) helped write code, search related work and draft text and figures. "
       "**Humans** chose the question, benchmark, baselines and test rules, ran the GPU jobs and reviewed every result. "
       "**Checks.** Reproduced GeoPhys++ (59.8 vs 59.90), froze the judge before testing, removed a future-frame leak. "
       "Savings are measured on complete runs.", 14, NAVY)], anchor=MSO_ANCHOR.BOTTOM)

if SINGLE:      # thin grey lines between the panels
    for k in (1, 2):
        for (x1, y1, x2, y2) in ((k * W, HB, k * W, HB + 3 * H), (0, HB + k * H, 3 * W, HB + k * H)):
            ln = _board.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
            ln.line.color.rgb = RGBColor(0xBF, 0xBF, 0xBF); ln.line.width = Pt(1.5)
out = HERE / ("poster_single.pptx" if SINGLE else "poster.pptx")
prs.save(out)
print("wrote", out)
