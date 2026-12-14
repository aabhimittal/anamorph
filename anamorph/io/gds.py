"""GDSII/OASIS in (rasterize a window) and out via gdstk.

Out formats: "rects" (pixel-exact Manhattan cover, for VSB writers) or "multigon"
(curvilinear 0.5-contour polygons of the continuous mask, for multi-beam writers);
write_spline stores each contour as a periodic cubic B-spline (JSON).
"""
from __future__ import annotations

import json

import gdstk
import numpy as np
from scipy.interpolate import splev, splprep

from anamorph.opt.metrics import rectangles


def read_raster(path: str, layer: int, datatype: int, bbox_nm, pixel_nm: float, cell: str | None = None) -> np.ndarray:
    """Rasterize polygons on (layer, datatype) inside bbox (x0, y0, x1, y1) nm; row = y."""
    lib = gdstk.read_oas(path) if str(path).endswith((".oas", ".oasis")) else gdstk.read_gds(path)
    top = next(c for c in lib.cells if c.name == cell) if cell else lib.top_level()[0]
    to_nm = lib.unit / 1e-9
    polys = [p.points * to_nm for p in top.get_polygons(layer=layer, datatype=datatype)]
    x0, y0, x1, y1 = bbox_nm
    # inside() costs points x polygons: keep only polygons whose bbox meets the window
    polys = [p for p in polys if p[:, 0].max() > x0 and p[:, 0].min() < x1 and p[:, 1].max() > y0 and p[:, 1].min() < y1]
    xs = x0 + (np.arange(int(round((x1 - x0) / pixel_nm))) + 0.5) * pixel_nm
    ys = y0 + (np.arange(int(round((y1 - y0) / pixel_nm))) + 0.5) * pixel_nm
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx.ravel(), gy.ravel()], 1)
    if not polys:
        return np.zeros(gx.shape)
    return np.asarray(gdstk.inside(pts, polys), dtype=float).reshape(gx.shape)


def write_mask(mask: np.ndarray, path: str, pixel_nm: float, origin_nm=(0.0, 0.0), layer: int = 1,
               magnification=(1.0, 1.0), cell: str = "ANAMORPH_MASK", fmt: str = "rects"):
    """Write the mask as rectangles (binarized) or multigons (contour of a continuous mask).
    magnification=(4, 8) writes reticle coordinates; .oas/.oasis paths write OASIS."""
    lib = gdstk.Library(unit=1e-9, precision=1e-12)  # 1 user unit = 1 nm
    c = lib.new_cell(cell)
    for poly in polygons(mask, pixel_nm, origin_nm, magnification, fmt):
        c.add(gdstk.Polygon(poly, layer=layer))
    (lib.write_oas if str(path).endswith((".oas", ".oasis")) else lib.write_gds)(path)


def polygons(mask, pixel_nm, origin_nm=(0.0, 0.0), magnification=(1.0, 1.0), fmt="rects"):
    """(N, 2) nm vertex arrays for the mask; x = column, y = row."""
    m = np.asarray(mask, float)
    if fmt == "rects":
        edges = [np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float) for y0, x0, y1, x1 in rectangles(m > 0.5)]
    elif fmt == "multigon":
        # pad so shapes touching the window edge close; contour vertex v sits at pixel edge v - 0.5
        edges = [p.points - 0.5 for p in gdstk.contour(np.pad(m, 1), 0.5, 1.0, precision=0.01)]
    else:
        raise ValueError(fmt)
    o, mag = np.asarray(origin_nm, float), np.asarray(magnification, float)
    return [(o + e * pixel_nm) * mag for e in edges]


def write_spline(mask, path, pixel_nm, origin_nm=(0.0, 0.0), magnification=(1.0, 1.0), smooth_nm=0.0):
    """Each multigon as a periodic cubic B-spline {t, c, k} (scipy splprep tck) in nm, JSON."""
    out = []
    for p in polygons(mask, pixel_nm, origin_nm, magnification, "multigon"):
        p = p[np.r_[True, np.any(np.diff(p, axis=0) != 0, axis=1)]]  # splprep rejects repeated points
        # densify to <= 1 pixel per segment: a spline through only the corners of a long edge bulges
        q = np.roll(p, -1, 0)
        n = np.maximum(1, np.ceil(np.hypot(*(q - p).T) / pixel_nm)).astype(int)
        p = np.concatenate([a + (b - a) * np.arange(k)[:, None] / k for a, b, k in zip(p, q, n)])
        tck, _ = splprep(p.T, s=len(p) * smooth_nm ** 2, per=1, k=3)
        out.append({"t": tck[0].tolist(), "c": [ci.tolist() for ci in tck[1]], "k": tck[2]})
    with open(path, "w") as f:
        json.dump({"unit": "nm", "splines": out}, f)


def read_spline(path, n=400):
    """Sample each spline at n points -> list of (n, 2) nm polygons."""
    with open(path) as f:
        sp = json.load(f)["splines"]
    u = np.linspace(0, 1, n, endpoint=False)
    return [np.stack(splev(u, (s["t"], [np.array(c) for c in s["c"]], s["k"])), 1) for s in sp]
