"""Tier-A/B metrics: L2, PVBand, EPE violations (ICCAD-13 rules), shots, ILS, MRC.

EPE follows the ICCAD-13 / OpenILT convention: sample target edges (center only if the
edge is <= 80 nm, else every 40 nm from 40 nm inside each end) and flag a violation when
the printed image is off by more than 15 nm inward or outward. Tiles are treated as
periodic (no edges at the tile border). The rule is a parameter: 15 nm is meaningless
at a 12 nm CD, so Tier-B uses HIGHNA. Shot count is a greedy
row-run merge, NOT OpenILT's adabox cover, so only compare shots within this engine.
"""
from __future__ import annotations

import numpy as np
import torch

# (threshold, sample step, single-sample max edge length, first-sample inset) in nm
ICCAD13 = (15, 40, 80, 40)
HIGHNA = (3, 10, 20, 5)   # anamorph Tier-B rule: 25% of a 12 nm CD


def _runs(mask1d: np.ndarray):
    d = np.diff(np.concatenate([[0], mask1d.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def epe_violations(printed: np.ndarray, target: np.ndarray, pixel_nm: float = 1.0, rule=ICCAD13) -> int:
    t = target > 0.5
    p = printed > 0.5
    h, w = t.shape
    th = int(round(rule[0] / pixel_nm))
    step, mn, st = (r / pixel_nm for r in rule[1:])
    pad = np.pad(t, 1, mode="wrap")  # periodic tile, like the optics
    count = 0
    # (edge map, inward direction (dy, dx), edges run along axis)
    edges = [(pad[1:-1, 1:-1] & ~pad[1:-1, :-2], (0, 1), 0), (pad[1:-1, 1:-1] & ~pad[1:-1, 2:], (0, -1), 0),
             (pad[1:-1, 1:-1] & ~pad[:-2, 1:-1], (1, 0), 1), (pad[1:-1, 1:-1] & ~pad[2:, 1:-1], (-1, 0), 1)]
    for emap, (dy, dx), along in edges:
        lines = emap.T if along == 0 else emap  # iterate over columns for vertical edges
        for i, line in enumerate(lines):
            for a, b in _runs(line):
                if b - a + 1 <= mn:
                    samples = [(a + b) // 2]
                else:
                    c = (a + b) / 2
                    samples = sorted(set(np.arange(a + st, c + 1, step).astype(int)) | set(np.arange(b - st, c, -step).astype(int)))
                for s in samples:
                    y, x = (s, i) if along == 0 else (i, s)
                    yi, xi = (y + dy * th) % h, (x + dx * th) % w
                    yo, xo = (y - dy * th) % h, (x - dx * th) % w
                    count += int(not p[yi, xi]) + int(p[yo, xo])
    return count


def rectangles(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Greedy cover: identical x-runs in consecutive rows merge. Returns (y0, x0, y1, x1), end-exclusive."""
    open_rects, out = {}, []
    rows = np.asarray(mask) > 0.5
    for y, row in enumerate(np.vstack([rows, np.zeros_like(rows[:1])])):
        cur = set(_runs(row))
        for (x0, x1), y0 in open_rects.items():
            if (x0, x1) not in cur:
                out.append((y0, x0, y, x1 + 1))
        open_rects = {r: open_rects.get(r, y) for r in cur}
    return out


def shot_count(mask: np.ndarray) -> int:
    return len(rectangles(mask))


def _run(vals: np.ndarray, i: int) -> tuple[int, int]:
    """(dist_l, dist_r) of the unit-step run around index i of a sorted 1D array (adabox get_dist_*)."""
    lo = i
    while lo > 0 and vals[lo] - vals[lo - 1] == 1:
        lo -= 1
    hi = i
    while hi < len(vals) - 1 and vals[hi + 1] - vals[hi] == 1:
        hi += 1
    return i - lo, hi + 1 - i


def _adabox_rect(free: np.ndarray, x0: int, y0: int) -> tuple[int, int, int, int]:
    """adabox find_rectangle on a boolean grid; x = row, y = column, as OpenILT lists pixels."""
    col = np.flatnonzero(free[:, y0])
    dl, dr = _run(col, int(np.searchsorted(col, x0)))
    row = np.flatnonzero(free[x0, :])
    i = int(np.searchsorted(row, y0))
    dd, du = _run(row, i)
    ys = row[i - dd:i + du]

    def window(y):
        xs = np.flatnonzero(free[:, y])
        j = int(np.searchsorted(xs, x0))
        return xs[max(j - dl, 0):min(j + dr, len(xs))]

    def walk(order):
        last = order[0]
        for y in order:
            if np.any(np.diff(window(y)) != 1):
                break
            last = y
        w = window(last)
        return w.min(), w.max(), last

    k = dd
    lo_d, hi_d, y_d = walk(ys[k::-1])
    lo_u, hi_u, y_u = walk(ys[k:])
    return max(lo_d, lo_u), min(hi_d, hi_u), y_d, y_u


def adabox_shots(mask: np.ndarray, seed: int = 0, searches: int = 4, shape=None) -> int:
    """Shot count by adaptive-boxes (adabox, MIT, (c) 2019 J. F. Chango Perugachi), the decomposition
    OpenILT and LithoBench report; ported so counts are comparable, seeded so they are reproducible.
    Per 8-connected component: grow rectangles from `searches` random uncovered pixels, keep the one
    with the largest (x2 - x1) * (y2 - y1), mark it covered, repeat. shape: nearest-resize first, as
    OpenILT's ShotCounter does (512 x 512). The RNG stream matches np.random.seed(seed) in the original.
    shortcut: separation value fixed at 1 (always 1 on a pixel grid); its 200 draws are still consumed."""
    from scipy import ndimage
    m = np.asarray(mask) > 0.5
    if shape is not None:
        m = m[np.arange(shape[0]) * m.shape[0] // shape[0]][:, np.arange(shape[1]) * m.shape[1] // shape[1]]
    labels, n = ndimage.label(m, np.ones((3, 3), bool))
    rng = np.random.RandomState(seed)
    shots = 0
    for lab in range(1, n + 1):
        comp = labels == lab
        rows, cols = np.nonzero(comp)
        if len(np.unique(rows)) == 1 or len(np.unique(cols)) == 1:
            shots += 1
            continue
        rng.rand(200)                                   # get_separation_value's draws
        free = comp.copy()
        while free.any():
            pts = np.argwhere(free)                     # raster order, as the original's pixel list
            best, area = None, -1
            for _ in range(searches):
                x0, y0 = pts[int(rng.rand() * len(pts))]
                r = _adabox_rect(free, int(x0), int(y0))
                a = (r[1] - r[0]) * (r[3] - r[2])
                if a > area:
                    best, area = r, a
            x1, x2, y1, y2 = best
            free[x1:x2 + 1, y1:y2 + 1] = False
            shots += 1
    return shots


def ils_at_edges(aerial: torch.Tensor, target: np.ndarray, pixel_nm: float) -> torch.Tensor:
    """Image log-slope |grad I| / I (1/nm) at target boundary pixels (differentiable)."""
    t = torch.as_tensor(target > 0.5)
    edge = t & ~(torch.roll(t, 1, 0) & torch.roll(t, -1, 0) & torch.roll(t, 1, 1) & torch.roll(t, -1, 1))
    gy = (torch.roll(aerial, -1, 0) - torch.roll(aerial, 1, 0)) / (2 * pixel_nm)
    gx = (torch.roll(aerial, -1, 1) - torch.roll(aerial, 1, 1)) / (2 * pixel_nm)
    return (torch.sqrt(gx**2 + gy**2 + 1e-20) / aerial.clamp(min=1e-6))[edge]
