"""Automatic gauge placement on a binary target (any raster: synthetic clip, GDS window, .glp).

Run-length medial axis for Manhattan layouts. For every row (and, transposed, every column)
the midpoint of each run is a centerline point of an elongated shape when the perpendicular
run through it is at least `elongation` times longer. Points are chained into polylines:
  printed runs  -> break  gauges (+1), trimmed by one feature width at line ends, where
                   corner rounding is pull-back (an EPE effect), not a break
  space runs    -> bridge gauges (-1)
  compact printed shapes (no elongated run, e.g. vias) -> one missing gauge (+1) at the centroid
Run midpoints of pixel centers are what the hand-placed clip gauges use, so on Manhattan
targets this recovers them exactly. The tile is periodic like the FFT optics; for a window cut
from a layout pass `margin` (px) to drop gauges near the artificial wrap seam.

shortcut: compact shapes crossing the tile edge are split by the non-periodic labeling, and
compact spaces (pillars) get no gauge; fine for trench/via layers, revisit for dark-field pillars.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from anamorph.resist.rice_pfail import Gauge


def _runs(row):
    """Periodic runs of a 1-D bool array: [(start, length, value)]; [] if constant."""
    starts = np.flatnonzero(row != np.roll(row, 1))
    if not len(starts):
        return []
    return [(int(s), int(n), bool(row[s])) for s, n in zip(starts, np.diff(np.r_[starts, starts[0] + len(row)]))]


def _run_length(b):
    """Length of the run through each pixel along the last axis (periodic); inf for constant rows."""
    out = np.full(b.shape, np.inf)
    for i, row in enumerate(b):
        for s, n, _ in _runs(row):
            out[i, (s + np.arange(n)) % len(row)] = n
    return out


def _chains(b, perp, elongation, margin):
    """Centerline chains along axis 0 from runs along axis 1: [(value, [(y, x_mid)], width)]."""
    h, w = b.shape
    pts = {}  # y -> [(x_mid, width, value)]
    for y in range(margin, h - margin):
        for s, n, v in _runs(b[y]):
            m = s + (n - 1) / 2
            cols = {math.floor(m) % w, math.ceil(m) % w}
            if min(perp[y, c] for c in cols) >= elongation * n and margin <= m % w < w - margin:
                pts.setdefault(y, []).append((m % w, n, v))
    near = lambda a, b_: min(abs(a - b_), w - abs(a - b_)) <= 1.0
    done, open_ = [], []
    for y in range(h):
        nxt = []
        for x, n, v in pts.get(y, []):
            c = next((c for c in open_ if c[0] == v and c[1][-1][0] == y - 1 and near(c[1][-1][1], x)), None)
            if c is None:
                c = [v, [], n]
            else:
                open_.remove(c)
            c[1].append((y, x))
            nxt.append(c)
        done += open_
        open_ = nxt
    done += open_
    # periodic seam: a chain ending on the last row continues the matching chain on row 0
    for c in [c for c in done if c[1][-1][0] == h - 1]:
        d = next((d for d in done if d is not c and d[0] == c[0] and d[1][0][0] == 0 and near(d[1][0][1], c[1][-1][1])), None)
        if d is not None:
            c[1] += [(y + h, x) for y, x in d[1]]
            done.remove(d)
    return [(v, p, n) for v, p, n in done]


def _polyline(chain, closed_len, trim):
    """Collinear-simplified (y, x) vertices, trimmed by `trim` rows at both ends unless closed."""
    p = chain
    if len(p) >= closed_len:            # spans the whole periodic tile: no ends to trim
        p = p + [(p[0][0] + closed_len, p[0][1])]
    elif trim:
        p = p[trim:-trim]
    if len(p) < 2:
        return None
    keep = [p[0]] + [q for a, q, b in zip(p, p[1:], p[2:]) if q[1] != a[1] or q[1] != b[1]] + [p[-1]]
    return keep


def auto_gauges(target, elongation: float = 2.0, margin: int = 0) -> list[Gauge]:
    b = np.asarray(target) > 0.5
    gauges, covered = [], np.zeros(b.shape, bool)
    for t in (False, True):              # rows (centerlines along y), then transposed (along x)
        bb = b.T if t else b
        perp = _run_length(bb.T).T
        for v, chain, width in _chains(bb, perp, elongation, margin):
            for y, x in chain:
                if v:
                    yy, xx = (int(round(x)) % bb.shape[1], y % bb.shape[0]) if t else (y % bb.shape[0], int(round(x)) % bb.shape[1])
                    covered[yy, xx] = True
            poly = _polyline(chain, bb.shape[0], width if v else 0)
            if poly:
                xy = [(y, x) if t else (x, y) for y, x in poly]
                gauges.append(Gauge(xy, +1 if v else -1, "break" if v else "bridge"))
    lab, k = ndimage.label(b)
    for i in range(1, k + 1):
        sel = lab == i
        if not covered[sel].any():
            yc, xc = np.argwhere(sel).mean(0)
            if margin <= yc < b.shape[0] - margin and margin <= xc < b.shape[1] - margin:
                gauges.append(Gauge([(float(xc), float(yc))], +1, "missing"))
    return gauges
