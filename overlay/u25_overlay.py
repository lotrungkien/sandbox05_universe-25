"""Universe 25 – 2D overlay layer ("Lab Log" look, warm to match the film).

Every element is a function draw_<name>(img, t, **data) that paints on a transparent RGBA canvas.
t = 0..1 animation progress of the element (in/out handled by the caller). Coordinates are written for a
3840x2160 canvas and scaled, so the same code makes 4K frames and small preview stills.
"""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# palette (warm, matches the film's AgX amber grade)
CREAM = (242, 230, 208)
CREAM_DIM = (196, 182, 160)
AMBER = (232, 163, 61)
RED = (222, 92, 70)
TEAL = (88, 184, 170)
VIOLET = (164, 128, 222)
INK = (22, 15, 10)
TAG = {"amber": AMBER, "teal": TEAL, "violet": VIOLET, "red": RED}

import os
FONT_DIRS = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts"), "/usr/share/fonts"]


def _font(name, size):
    import glob
    hits = [h for d in FONT_DIRS for h in glob.glob(f"{d}/**/{name}", recursive=True)]
    return ImageFont.truetype(hits[0], size) if hits else ImageFont.load_default()


class Canvas:
    """RGBA canvas drawn at 2x then downsampled for clean anti-aliased lines."""

    def __init__(self, w=3840, h=2160, ss=2):
        self.W, self.H, self.ss = w, h, ss
        self.k = w / 3840 * ss
        self.img = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.img)
        self._fonts = {}

    def s(self, v):
        return v * self.k

    def P(self, x, y):
        return (x * self.k, y * self.k)

    def font(self, kind, size):
        key = (kind, size)
        if key not in self._fonts:
            fname = {"display": "InterDisplay-SemiBold.otf", "display_bold": "InterDisplay-Bold.otf",
                     "label": "Inter-Medium.otf", "body": "Inter-Regular.otf",
                     "mono": "DejaVuSansMono.ttf"}[kind]
            f = _font(fname, int(size * self.k))
            if f is None or isinstance(f, ImageFont.ImageFont):
                f = _font("DejaVuSans.ttf", int(size * self.k))
            self._fonts[key] = f
        return self._fonts[key]

    def text(self, x, y, s, kind="label", size=40, fill=CREAM, alpha=1.0, track=0, anchor="la"):
        f = self.font(kind, size)
        col = (*fill, int(255 * alpha))
        if not track:
            self.d.text(self.P(x, y), s, font=f, fill=col, anchor=anchor)
            return self.d.textlength(s, font=f) / self.k
        # letter-spaced caps
        cx = x
        if anchor[0] in "mr":
            total = sum(self.d.textlength(c, font=f) / self.k + track for c in s) - track
            cx = x - (total if anchor[0] == "r" else total / 2)
        for c in s:
            self.d.text(self.P(cx, y), c, font=f, fill=col, anchor="l" + anchor[1])
            cx += self.d.textlength(c, font=f) / self.k + track
        return cx - x

    def line(self, pts, fill=CREAM, width=3, alpha=1.0):
        self.d.line([self.P(*p) for p in pts], fill=(*fill, int(255 * alpha)), width=max(1, int(self.s(width))),
                    joint="curve")

    def rect(self, x0, y0, x1, y1, fill=None, outline=None, width=2, alpha=1.0, radius=0):
        f = (*fill, int(255 * alpha)) if fill else None
        o = (*outline, int(255 * alpha)) if outline else None
        self.d.rounded_rectangle([self.P(x0, y0), self.P(x1, y1)], radius=self.s(radius), fill=f, outline=o,
                                 width=max(1, int(self.s(width))))

    def dot(self, x, y, r, fill=CREAM, alpha=1.0):
        X, Y = self.P(x, y)
        R = self.s(r)
        self.d.ellipse([X - R, Y - R, X + R, Y + R], fill=(*fill, int(255 * alpha)))

    def _soft(self, box, pad, draw_fn, blur):
        """draw into a padded crop, blur it, composite back (fast: no full-canvas blur)."""
        X0, Y0 = [int(v - pad) for v in box[:2]]
        X1, Y1 = [int(v + pad) for v in box[2:]]
        X0, Y0 = max(0, X0), max(0, Y0)
        X1, Y1 = min(self.img.width, X1), min(self.img.height, Y1)
        if X1 <= X0 or Y1 <= Y0:
            return
        lay = Image.new("RGBA", (X1 - X0, Y1 - Y0), (0, 0, 0, 0))
        draw_fn(ImageDraw.Draw(lay), X0, Y0)
        lay = lay.filter(ImageFilter.GaussianBlur(blur))
        self.img.alpha_composite(lay, (X0, Y0))

    def panel(self, x0, y0, x1, y1, alpha=1.0):
        """soft dark warm scrim so text reads over any shot (blurred, no hard box)."""
        if alpha <= 0.01:
            return
        (X0, Y0), (X1, Y1) = self.P(x0, y0), self.P(x1, y1)
        r, b = self.s(28), self.s(40)
        self._soft((X0, Y0, X1, Y1), b * 3,
                   lambda d, ox, oy: d.rounded_rectangle([X0 - ox, Y0 - oy, X1 - ox, Y1 - oy], radius=r,
                                                         fill=(*INK, int(150 * alpha))), b)

    def glow(self, x, y, r, col, alpha=1.0):
        X, Y = self.P(x, y)
        R = self.s(r)
        self._soft((X - R, Y - R, X + R, Y + R), R * 2,
                   lambda d, ox, oy: d.ellipse([X - R - ox, Y - R - oy, X + R - ox, Y + R - oy],
                                               fill=(*col, int(200 * alpha))), R * 0.8)

    def result(self):
        return self.img.resize((self.W, self.H), Image.LANCZOS)


def ease(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ elements
def draw_daycounter(c, t, day, pop=None, x=170, y=150):
    """top-left lab log: DAY 329 · 1,989 MICE, plus a hairline 0-1800 timeline with a tick."""
    a = ease(t * 3)
    c.panel(x - 80, y - 70, x + 1050, y + 250, alpha=a)
    c.text(x, y, "DAY", "label", 34, CREAM_DIM, a, track=10)
    c.text(x, y + 40, f"{int(day):,}", "display", 150, CREAM, a)
    if pop is not None:
        c.text(x + 470, y, "MICE", "label", 34, CREAM_DIM, a, track=10)
        c.text(x + 470, y + 40, f"{int(pop):,}", "display", 150, AMBER, a)
    ly = y + 225
    L = 900
    c.line([(x, ly), (x + L, ly)], CREAM_DIM, 2, a * 0.6)
    for d in (0, 600, 1200, 1800):
        c.line([(x + L * d / 1800, ly - 10), (x + L * d / 1800, ly + 10)], CREAM_DIM, 2, a * 0.6)
    px = x + L * min(day, 1800) / 1800
    c.dot(px, ly, 9, AMBER, a)


def draw_nametag(c, t, anchor, name, sub, tag="amber", side=1, rise=1, card=None):
    """leader line from the mouse (anchor, follows it each frame) to a name card that stays put.
    card = (x, y) elbow point; default is offset from the anchor."""
    col = TAG.get(tag, CREAM)
    a1, a2, a3 = ease(t * 4), ease(t * 4 - 0.6), ease(t * 4 - 1.2)
    ax, ay = anchor
    ex, ey = card if card else (ax + side * 380, ay - 300 * rise)
    hx = ex + side * 120
    c.dot(ax, ay, 10, col, a1)
    c.line([(ax, ay), (ax + (ex - ax) * a1, ay + (ey - ay) * a1)], col, 3, a1)
    if a2 > 0:
        c.line([(ex, ey), (ex + (hx - ex) * a2, ey)], col, 3, a2)
    if a3 > 0:
        tx = hx + side * 30
        anc = "ls" if side > 0 else "rs"
        c.panel(min(tx, tx + side * 950) - 60, ey - 170, max(tx, tx + side * 950) + 60, ey + 120, alpha=a3)
        c.text(tx, ey - 20, name.upper(), "display_bold", 110, CREAM, a3, track=14, anchor=anc)
        c.text(tx, ey + 60, sub, "body", 44, CREAM_DIM, a3, anchor=anc)


def draw_popgraph(c, t, days, pop, upto_day, refs=(), title="POPULATION · MEDIAN OF MY 200 WORLDS",
                  x0=420, y0=1660, w=3000, h=400, ymax=2500, notes=()):
    """lower-third population curve drawn up to `upto_day`; refs = Calhoun's counts as hollow dots
    [(day, n)], notes = [(day, n, text, colour)] labels pinned to the curve."""
    a = ease(t * 3)
    c.panel(x0 - 160, y0 - h - 130, x0 + w + 160, y0 + 150, alpha=a)
    c.text(x0, y0 - h - 70, title, "label", 34, CREAM_DIM, a, track=8)
    lx = x0 + w - 900
    c.line([(lx, y0 - h - 82), (lx + 60, y0 - h - 82)], AMBER, 6, a)
    c.text(lx + 80, y0 - h - 70, "MINE", "label", 30, CREAM_DIM, a, track=6)
    c.dot(lx + 330, y0 - h - 82, 12, CREAM, a)
    c.dot(lx + 330, y0 - h - 82, 7, INK, a)
    c.text(lx + 360, y0 - h - 70, "CALHOUN 1973", "label", 30, CREAM_DIM, a, track=6)
    c.line([(x0, y0), (x0 + w, y0)], CREAM_DIM, 2, a * 0.7)
    for d in (0, 300, 600, 900, 1200, 1500, 1800):
        X = x0 + w * d / 1800
        c.line([(X, y0), (X, y0 + 14)], CREAM_DIM, 2, a * 0.7)
        c.text(X, y0 + 34, f"{d}", "mono", 30, CREAM_DIM, a * 0.8, anchor="mt")
    c.text(x0 + w, y0 + 80, "DAYS", "label", 26, CREAM_DIM, a * 0.7, track=6, anchor="rt")
    for v in (1000, 2000):
        Y = y0 - h * v / ymax
        c.line([(x0, Y), (x0 + w, Y)], CREAM_DIM, 1, a * 0.25)
        c.text(x0 - 24, Y, f"{v:,}", "mono", 28, CREAM_DIM, a * 0.7, anchor="rm")
    pts = [(x0 + w * d / 1800, y0 - h * p / ymax) for d, p in zip(days, pop) if d <= upto_day]
    if len(pts) > 1:
        c.line(pts, AMBER, 6, a)
        hx, hy = pts[-1]
        c.glow(hx, hy, 40, AMBER, a)
        c.dot(hx, hy, 12, CREAM, a)
    for d, n in refs:
        if d <= upto_day:
            X, Y = x0 + w * d / 1800, y0 - h * n / ymax
            c.dot(X, Y, 14, CREAM, a)
            c.dot(X, Y, 8, INK, a)
    for d, n, txt, col in notes:
        if d <= upto_day:
            X, Y = x0 + w * d / 1800, y0 - h * n / ymax
            c.line([(X, Y - 24), (X, Y - 110)], col, 2, a)
            c.text(X, Y - 130, txt, "label", 36, col, a, anchor="ms")


def draw_statcard(c, t, big, big_col, line1, line2, grid=None, x=300, y=560):
    """hero number card with an optional 200-square grid (one square per simulated world)."""
    a = ease(t * 3)
    c.panel(x - 120, y - 120, x + 1650, y + 1100, alpha=a)
    c.text(x, y, big, "display_bold", 420, big_col, a, anchor="lt")
    c.text(x + 10, y + 470, line1, "display", 96, CREAM, a)
    c.text(x + 10, y + 590, line2, "body", 56, CREAM_DIM, a)
    if grid:
        # grid = list of (count, colour), drawn in order, one square per world
        cols, sz, gap = 25, 46, 12
        colours = [col for n, col in grid for _ in range(n)]
        shown = int(len(colours) * ease(t * 1.2 - 0.3))
        for i in range(shown):
            r, q = divmod(i, cols)
            gx, gy = x + 10 + q * (sz + gap), y + 730 + r * (sz + gap)
            c.rect(gx, gy, gx + sz, gy + sz, fill=colours[i], alpha=a, radius=6)


def draw_penlabel(c, t, x, y, title, sub, col, rule_w=700):
    """label floating above a pen: title in caps, a short rule, one line under it."""
    a = ease(t * 3)
    c.panel(x - rule_w / 2 - 80, y - 150, x + rule_w / 2 + 80, y + 150, alpha=a * 0.9)
    c.text(x, y - 30, title, "display_bold", 84, col, a, track=10, anchor="ms")
    w = rule_w * ease(t * 3 - 0.3)
    c.line([(x - w / 2, y + 10), (x + w / 2, y + 10)], col, 3, a)
    c.text(x, y + 80, sub, "body", 46, CREAM_DIM, a, anchor="ms")


def draw_callout(c, t, big, label, col=AMBER, x=300, y=1500, sub=None, size=300, anchor="l"):
    """compact hero number with a caps label (lower-left by default)."""
    a = ease(t * 3)
    f = c.font("display_bold", size)
    wbig = c.d.textlength(big, font=f) / c.k
    wlab = max(wbig, len(label) * 34, len(sub or "") * 26)
    x0 = x if anchor == "l" else x - wlab / 2
    c.panel(x0 - 100, y - 90, x0 + wlab + 100, y + size + (230 if sub else 150), alpha=a)
    c.text(x0, y, big, "display_bold", size, col, a, anchor="lt")
    c.text(x0 + 6, y + size + 40, label, "label", 52, CREAM, a, track=8, anchor="lt")
    if sub:
        c.text(x0 + 6, y + size + 120, sub, "body", 44, CREAM_DIM, a, anchor="lt")


def draw_title(c, t, title, sub):
    a = ease(t * 2)
    c.panel(1920 - 1300, 1080 - 330, 1920 + 1300, 1080 + 260, alpha=a)
    c.text(1920, 1080 - 30, title, "display_bold", 260, CREAM, a, track=40, anchor="ms")
    w = 1400 * ease(t * 2 - 0.4)
    c.line([(1920 - w / 2, 1080 + 40), (1920 + w / 2, 1080 + 40)], AMBER, 4, a)
    c.text(1920, 1080 + 150, sub, "label", 60, CREAM_DIM, ease(t * 2 - 0.6), track=12, anchor="ms")


def draw_speclist(c, t, title, rows, x=200, y=200, footer=None, step=0.9):
    """title + rows that appear one after another (t in seconds since start)."""
    a = ease(t * 2)
    n_vis = sum(1 for k in range(len(rows)) if t >= 0.4 + k * step)
    c.panel(x - 90, y - 80, x + 1500, y + 190 + 130 * len(rows) + (90 if footer else 0), alpha=a)
    c.text(x, y, title, "label", 40, AMBER, a, track=12)
    for k, (big, small) in enumerate(rows[:n_vis]):
        ak = ease((t - 0.4 - k * step) * 3)
        yy = y + 110 + 130 * k
        w = c.text(x, yy, big, "display", 92, CREAM, ak)
        c.text(x + w + 30, yy + 34, small, "body", 48, CREAM_DIM, ak)
    if footer:
        c.text(x, y + 150 + 130 * len(rows), footer, "body", 34, CREAM_DIM, a * 0.8)


def draw_compare(c, t, title, rows, x=2260, y=360):
    """two-column comparison card, e.g. Calhoun vs mine. rows = [(label, value, colour)]."""
    a = ease(t * 3)
    c.panel(x - 100, y - 90, x + 1500, y + 170 + 190 * len(rows), alpha=a)
    c.text(x, y, title, "label", 40, CREAM_DIM, a, track=10)
    for k, (lab, val, col) in enumerate(rows):
        ak = ease(t * 3 - 0.5 - 0.6 * k)
        yy = y + 90 + 190 * k
        c.text(x, yy, val, "display_bold", 130, col, ak)
        c.text(x, yy + 150, lab, "label", 38, CREAM_DIM, ak, track=6)


def draw_bars(c, t, title, bars, vmax, x=300, y=1180, w=1700, unit=""):
    """horizontal bars that grow; bars = [(label, value, colour, value_text)]."""
    a = ease(t * 3)
    c.panel(x - 100, y - 100, x + w + 520, y + 120 + 210 * len(bars), alpha=a)
    c.text(x, y, title, "label", 40, CREAM_DIM, a, track=10)
    for k, (lab, v, col, vt) in enumerate(bars):
        g = ease(t * 1.5 - 0.3 - 0.3 * k)
        yy = y + 90 + 210 * k
        c.text(x, yy, lab, "label", 44, CREAM, a, track=6)
        bw = max(8, w * v / vmax * g)
        c.rect(x, yy + 70, x + bw, yy + 140, fill=col, alpha=a, radius=10)
        c.text(x + bw + 30, yy + 105, vt, "display_bold", 96, col, g, anchor="lm")


def draw_question(c, t, lines, cols):
    """centred lines that appear one after another (t in seconds)."""
    for k, (s_, col) in enumerate(zip(lines, cols)):
        ak = ease((t - k * 1.6) * 2)
        if ak <= 0:
            continue
        y = 1080 - 120 + 240 * k - 120 * (len(lines) - 1) / 2 * 2 / 2
        c.panel(1920 - 1350, y - 150, 1920 + 1350, y + 70, alpha=ak)
        c.text(1920, y, s_, "display", 140, col, ak, anchor="ms")


def draw_chip(c, t, text, col=AMBER, sub=None, x=3640, y=170, anchor="r"):
    """small corner chip: coloured dot + caps text (+ optional second line)."""
    a = ease(t * 3)
    f = c.font("label", 46)
    w = max(sum(c.d.textlength(ch, font=f) / c.k + 8 for ch in text) + 70, len(sub or "") * 24)
    x0 = x - w if anchor == "r" else x
    c.panel(x0 - 70, y - 70, x0 + w + 50, y + (130 if sub else 60), alpha=a)
    c.dot(x0 + 16, y - 16, 14, col, a)
    c.text(x0 + 54, y, text, "label", 46, CREAM, a, track=8)
    if sub:
        c.text(x0 + 54, y + 80, sub, "body", 40, CREAM_DIM, a)


def draw_note(c, t, text, x=1920, y=1960):
    a = ease(t * 2)
    f = c.font("body", 46)
    w = c.d.textlength(text, font=f) / c.k
    c.panel(x - w / 2 - 80, y - 90, x + w / 2 + 80, y + 50, alpha=a)
    c.text(x, y, text, "body", 46, CREAM_DIM, a, anchor="ms")


def draw_endscreen(c, t, left, right):
    """two video frames (where the YouTube end-screen elements go) with titles under them."""
    a = ease(t * 1.5)
    for k, title in enumerate((left, right)):
        cx = 1920 + (-1)**(k + 1) * 820
        x0, y0, x1, y1 = cx - 640, 620, cx + 640, 620 + 720
        c.panel(x0 - 40, y0 - 40, x1 + 40, y1 + 200, alpha=a * 0.8)
        c.rect(x0, y0, x1, y1, outline=CREAM_DIM, width=3, alpha=a * 0.8, radius=18)
        c.text(cx, y1 + 120, title, "display", 72, CREAM, a, anchor="ms")
    c.text(1920, 470, "MORE EXPERIMENTS", "label", 46, AMBER, a, track=14, anchor="ms")


def draw_lines(c, t, series, upto_day, title, notes=(), refs=(), x0=420, y0=1660, w=3000, h=400, ymax=2500,
               day0=0):
    """lower-third line chart with several worlds.
    series = [(days, values, colour, width, label)] drawn up to `upto_day` (from day0);
    label is written at the line's current end. notes/refs as in draw_popgraph."""
    a = ease(t * 3)
    c.panel(x0 - 160, y0 - h - 130, x0 + w + 160, y0 + 150, alpha=a)
    c.text(x0, y0 - h - 70, title, "label", 34, CREAM_DIM, a, track=8)
    c.line([(x0, y0), (x0 + w, y0)], CREAM_DIM, 2, a * 0.7)
    for d in (0, 300, 600, 900, 1200, 1500, 1800):
        X = x0 + w * d / 1800
        c.line([(X, y0), (X, y0 + 14)], CREAM_DIM, 2, a * 0.7)
        c.text(X, y0 + 34, f"{d}", "mono", 30, CREAM_DIM, a * 0.8, anchor="mt")
    c.text(x0 + w, y0 + 80, "DAYS", "label", 26, CREAM_DIM, a * 0.7, track=6, anchor="rt")
    for v in (1000, 2000):
        Y = y0 - h * v / ymax
        c.line([(x0, Y), (x0 + w, Y)], CREAM_DIM, 1, a * 0.25)
        c.text(x0 - 24, Y, f"{v:,}", "mono", 28, CREAM_DIM, a * 0.7, anchor="rm")
    labels = []
    for days, vals, col, wd, lab in series:
        pts = [(x0 + w * d / 1800, y0 - h * min(v, ymax) / ymax) for d, v in zip(days, vals) if d <= upto_day]
        if len(pts) < 2:
            continue
        c.line(pts, col, wd, a)
        hx, hy = pts[-1]
        if wd >= 5:
            c.glow(hx, hy, 30, col, a * 0.8)
            c.dot(hx, hy, 10, CREAM, a)
        if lab:
            labels.append([hy - 10, hx, lab, col])
    # end labels never overlap: push them apart vertically (46 px at 4K)
    labels.sort()
    for i in range(1, len(labels)):
        if labels[i][0] - labels[i - 1][0] < 46:
            labels[i][0] = labels[i - 1][0] + 46
    for y, x, lab, col in labels:
        c.text(x + 24, y, lab, "label", 34, col, a, anchor="lm")
    for d, n in refs:
        if d <= upto_day:
            X, Y = x0 + w * d / 1800, y0 - h * n / ymax
            c.dot(X, Y, 14, CREAM, a)
            c.dot(X, Y, 8, INK, a)
    for d, n, txt, col in notes:
        if d <= upto_day:
            X, Y = x0 + w * d / 1800, y0 - h * n / ymax
            c.dot(X, Y, 9, col, a)
            c.line([(X, Y - 20), (X, Y - 100)], col, 2, a)
            c.text(X, Y - 120, txt, "label", 34, col, a, anchor="ms")


def draw_columns(c, t, title, cols, vmax=100, x0=520, y0=1760, w=2800, h=640, unit="%", sub=None):
    """column chart; cols = [(label, value, colour, highlight)] grows left to right."""
    a = ease(t * 3)
    c.panel(x0 - 200, y0 - h - 330, x0 + w + 160, y0 + 200, alpha=a)
    c.text(x0, y0 - h - 260, title, "label", 38, CREAM, a, track=8)
    if sub:
        c.text(x0, y0 - h - 190, sub, "body", 36, CREAM_DIM, a)
    c.line([(x0, y0), (x0 + w, y0)], CREAM_DIM, 2, a * 0.7)
    for v in (50, 100):
        Y = y0 - h * v / vmax
        c.line([(x0, Y), (x0 + w, Y)], CREAM_DIM, 1, a * 0.25)
        c.text(x0 - 24, Y, f"{v}{unit}", "mono", 28, CREAM_DIM, a * 0.7, anchor="rm")
    n = len(cols)
    slot = w / n
    bw = slot * 0.56
    for k, (lab, v, col, hi) in enumerate(cols):
        g = ease(t * 1.6 - 0.3 - 0.12 * k)
        cx = x0 + slot * (k + 0.5)
        top = y0 - h * v / vmax * g
        c.rect(cx - bw / 2, top, cx + bw / 2, y0, fill=col, alpha=a * (1.0 if hi else 0.55), radius=8)
        if g > 0.05:
            c.text(cx, top - 24, f"{v:g}{unit}", "display_bold" if hi else "display", 52 if hi else 42,
                   col if hi else CREAM, g, anchor="ms")
        c.text(cx, y0 + 40, lab, "label", 32, CREAM if hi else CREAM_DIM, a, anchor="mt")
