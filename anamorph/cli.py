"""Command line: Tier-A (ICCAD-13 parity), Tier-B (EUV clips), and P_fail validation.

  python -m anamorph tierb --clips ls,t2t,via --lambda 1.0 --iters 100 [--smo]
  python -m anamorph fronts --clips ls,t2t,via --mrc-grid 1,10,30
  python -m anamorph hotspots --gds chip.gds --layer 11 [--bbox x0,y0,x1,y1] [--iters 0]
  python -m anamorph tiera --openilt path/to/OpenILT --cases 1,2,3
  python -m anamorph tiera --openilt path/to/OpenILT --protocol simpleilt --gradient openilt
  python -m anamorph tiera --openilt path/to/lithobench --protocol curvmulti --gradient openilt-exact
  python -m anamorph validate --clip ls --dose 10 --threshold 0.2 --trials 20000
"""
from __future__ import annotations

import argparse
import itertools
import dataclasses as dc
import json

import numpy as np
import torch
import torch.nn.functional as F

from anamorph.bench import euv_clips
from anamorph.bench.gauges import auto_gauges
from anamorph.card import load_card
from anamorph.harness.mc_stochastic import mc_pfail, verdict
from anamorph.harness.run import record, set_determinism
from anamorph.opt.ilt import Knobs, Litho, evaluate, optimize
from anamorph.opt.metrics import HIGHNA

CLIPS = {"ls": lambda: euv_clips.line_space(24, 12), "ls28": lambda: euv_clips.line_space(28, 14),
         "t2t": lambda: euv_clips.tip_to_tip(24, 12, 16), "via": lambda: euv_clips.via_array(32, 16),
         "via36": lambda: euv_clips.via_array(36, 18)}


def _clips(a):
    """Synthetic clips from --clips plus GDS windows from --gds; gauges auto-placed unless --gauges hand."""
    out = [CLIPS[n]() for n in a.clips.split(",") if n]
    if a.gauges == "auto":
        for c in out:
            c.gauges = auto_gauges(c.target)
    if a.gds:
        from anamorph.io.gds import read_raster
        for w in a.windows.split(";"):
            x0, y0 = map(float, w.split(","))
            t = read_raster(a.gds, a.layer, a.datatype, (x0, y0, x0 + a.size_nm, y0 + a.size_nm), a.shrink)
            t = torch.from_numpy(t)  # one pixel = `shrink` layout nm = 1 wafer nm at the card pixel
            out.append(euv_clips.Clip(f"gds_{x0:g}_{y0:g}", t, auto_gauges(t, margin=a.margin), {"shrink": a.shrink}))
    return out


def _clip_args(p):
    p.add_argument("--gauges", choices=["auto", "hand"], default="auto",
                   help="auto: full-coverage gauges from the target (bench/gauges.py); hand: the clip's v0 gauges")
    p.add_argument("--gds", default="", help="GDS/OASIS file: add windows cut from it as clips")
    p.add_argument("--layer", type=int, default=11)
    p.add_argument("--datatype", type=int, default=0)
    p.add_argument("--windows", default="", help="x0,y0[;x0,y0...] lower-left corners in layout nm")
    p.add_argument("--size-nm", type=float, default=640.0, help="window size in layout nm")
    p.add_argument("--shrink", type=float, default=5.0, help="layout nm per wafer pixel (a shrink to High-NA scale)")
    p.add_argument("--margin", type=int, default=16, help="px near the periodic wrap seam without gauges (GDS windows)")


def _validate(litho, mask, clip, trials, seed=0):
    """MC-check the worst gauge's analytic P_fail; returns (log10 p_model, mc dict, verdict)."""
    i_nom = litho.aerials(mask.to(torch.float64))[0].detach()
    ev = evaluate(mask, clip.target, litho.card, litho, clip.gauges)
    worst = max(range(len(clip.gauges)), key=lambda i: ev["log10_pfail"][i])
    g = clip.gauges[worst]
    mc = mc_pfail(i_nom.numpy(), litho.card, g.points, g.sense, trials, seed)
    return g.kind, ev["log10_pfail"][worst], mc, verdict(10 ** ev["log10_pfail"][worst], mc)


def tierb(a):
    card = load_card(a.card)
    configs = {"epe_only": Knobs(iters=a.iters, w_mrc=a.w_mrc),
               "nils": Knobs(iters=a.iters, w_mrc=a.w_mrc, w_nils=a.w_nils),
               "stochastic": Knobs(iters=a.iters, w_mrc=a.w_mrc, lambda_pfail=a.lam)}
    if a.smo:
        configs["stochastic_smo"] = dc.replace(configs["stochastic"], smo=True)
    for clip in _clips(a):
        for cfg, knobs in configs.items():
            set_determinism(knobs.seed)
            r = optimize(clip.target, card, knobs, clip.gauges)
            ev = evaluate(r["mask"], clip.target, card, r["litho"], clip.gauges, epe_rule=HIGHNA,
                          yield_log10=a.yield_log10)
            row = {"clip": clip.name, "config": cfg, "seconds": round(r["seconds"], 1)}
            if knobs.smo:
                row["pfr"] = round(r["litho"].pfr().item(), 3)
            row |= {k: v for k, v in ev.items() if k != "log10_pfail"}
            if a.trials:
                kind, lp, mc, v = _validate(r["litho"], r["mask"], clip, a.trials)
                row |= {"mc_gauge": kind, "mc_p": mc["p"], "mc_ci": [mc["ci_lo"], mc["ci_hi"]], "verdict": v}
            if a.out:
                row["run_dir"] = str(record(a.out, knobs.seed, {"mask": r["mask"], **row}, target=clip.target,
                                            card=dc.asdict(card), knobs=dc.asdict(knobs)))
            print(json.dumps(row), flush=True)


def fronts(a):
    """Equal-budget weight sweeps: same iters, same grid size, shared w=0 endpoint (EPE-only).
    The headline per method and seed is the lowest dose-to-yield among manufacturable points
    (EPE <= budget, 0 MRC violations). Seeds only differ through --init-noise."""
    card = load_card(a.card)
    sweeps = {"nils": ("w_nils", a.nils_grid, {}), "stochastic": ("lambda_pfail", a.lam_grid, {}),
              "smo": ("lambda_pfail", a.lam_grid, {"smo": True}),
              "stochastic_pw": ("lambda_pfail", a.lam_grid, {"pw_pfail": True}),
              "smo_pw": ("lambda_pfail", a.lam_grid, {"smo": True, "pw_pfail": True})}
    score = "dose_to_yield_pw" if a.score == "pw" else "dose_to_yield"
    sweeps = {k: sweeps[k] for k in a.methods.split(",")}
    for clip in _clips(a):
        best = {}
        for (method, (knob, grid, extra)), seed in itertools.product(sweeps.items(), map(int, a.seeds.split(","))):
            for w, w_mrc in itertools.product(map(float, grid.split(",")), map(float, a.mrc_grid.split(","))):
                w_l2 = 1 + a.l2_per_lambda * w if knob == "lambda_pfail" else 1.0
                knobs = Knobs(iters=a.iters, w_mrc=w_mrc, seed=seed, init_noise=a.init_noise, mrc_project=a.mrc_project,
                              w_l2=w_l2, **{knob: w}, **extra)
                set_determinism(knobs.seed)
                r = optimize(clip.target, card, knobs, clip.gauges)
                ev = evaluate(r["mask"], clip.target, card, r["litho"], clip.gauges, epe_rule=HIGHNA,
                              yield_log10=a.yield_log10)
                row = {"clip": clip.name, "method": method, "seed": seed, knob: w, "w_mrc": w_mrc, "w_l2": w_l2, "epe": ev["epe"],
                       "pvb": ev["pvb"], "l2": ev["l2"], "mrc": ev["mrc"],
                       "worst_log10_pfail": round(max(ev["log10_pfail"]), 2), "dose_to_yield": round(ev["dose_to_yield"], 2),
                       "dose_to_yield_pw": round(ev["dose_to_yield_pw"], 2)}
                print(json.dumps(row), flush=True)
                key = f"{method}/{seed}"
                if row["epe"] <= a.epe_budget and row["mrc"] == 0 and row[score] < best.get(key, {}).get(score, 1e9):
                    best[key] = row
        print(json.dumps({"clip": clip.name, "summary": best}), flush=True)


def hotspots(a):
    """Stochastic hotspot map: dose-to-yield (best focus and process window) of every window
    of a layout, on auto gauges. --iters 0 scores the drawn layout as the mask (no OPC); >0 runs
    EPE-only ILT + MRC projection per window first. Windows with EPE > 0 are counted as
    misprints; the ranked top list holds only windows that print. Windows step by size - 2*margin, so their
    gauge interiors tile the layout without overlap."""
    import gdstk
    from anamorph.io.gds import read_raster
    card = load_card(a.card)
    lib = gdstk.read_gds(a.gds)
    (bx0, by0), (bx1, by1) = (xy * lib.unit / 1e-9 for xy in map(np.array, lib.top_level()[0].bounding_box()))
    if a.bbox:
        bx0, by0, bx1, by1 = map(float, a.bbox.split(","))
    step = a.size_nm - 2 * a.margin * a.shrink
    litho, rows = None, []
    m = a.margin * a.shrink   # windows are placed so their gauge interiors start on the bbox grid
    for y0, x0 in itertools.product(np.arange(by0, by1, step) - m, np.arange(bx0, bx1, step) - m):
        t = torch.from_numpy(read_raster(a.gds, a.layer, a.datatype, (x0, y0, x0 + a.size_nm, y0 + a.size_nm), a.shrink))
        gauges = auto_gauges(t, margin=a.margin)
        if not gauges:
            continue
        litho = litho or Litho(card, t.shape)
        mask = t
        if a.iters:
            mask = optimize(t, card, Knobs(iters=a.iters, w_mrc=10, mrc_project=True), gauges, litho=litho)["mask"]
        ev = evaluate(mask, t, card, litho, gauges, epe_rule=HIGHNA, yield_log10=a.yield_log10)
        w = max(range(len(gauges)), key=lambda i: ev["log10_pfail"][i])
        px, py = np.mean(gauges[w].points, 0)
        row = {"x0": round(float(x0), 1), "y0": round(float(y0), 1), "gauges": len(gauges), "epe": ev["epe"],
               "dose_to_yield": round(ev["dose_to_yield"], 2), "dose_to_yield_pw": round(ev["dose_to_yield_pw"], 2),
               "worst": gauges[w].kind, "worst_nm": [round(float(x0 + (px + 0.5) * a.shrink)), round(float(y0 + (py + 0.5) * a.shrink))]}
        rows.append(row)
        print(json.dumps(row), flush=True)
    # EPE > 0 is a deterministic misprint (fix it first); rank stochastic hotspots among the rest
    ok = sorted((r for r in rows if r["epe"] == 0), key=lambda r: -r["dose_to_yield_pw"])
    print(json.dumps({"summary": {"windows": len(rows), "misprints": len(rows) - len(ok), "top": ok[:a.top]}}), flush=True)


def tiera(a):
    """--protocol simpleilt / curvmulti reproduce OpenILT's SimpleILT and LithoBench's CurvMulti
    (use --gradient openilt / openilt-exact to match their hand-written backward passes) and
    report the deviation from the published per-case numbers."""
    import time
    from anamorph.bench.iccad13 import (ICCAD13_CARD, PUBLISHED_CURVMULTI, PUBLISHED_SIMPLEILT, ICCAD13Litho,
                                        curv_multi, glp_target, simple_ilt)
    kdir, bdir = f"{a.openilt}/kernel", f"{a.openilt}/benchmark/ICCAD2013"
    full = ICCAD13Litho(kdir, (2048, 2048), gradient=a.gradient)
    if a.protocol == "anamorph":
        n = 2048 // a.scale
        coarse = ICCAD13Litho(kdir, (n, n), gradient=a.gradient)
    for case in a.cases.split(","):
        t = glp_target(f"{bdir}/M1_test{case}.glp", inclusive=True)  # cv2.fillPoly-identical target
        t0 = time.time()
        if a.protocol == "simpleilt":
            m = (simple_ilt(t.float(), full) >= 0.5).double()
        elif a.protocol == "curvmulti":
            scale, m = list(curv_multi(f"{bdir}/M1_test{case}.glp", kdir, a.gradient))[-1]
            m = F.interpolate(m[None, None].double(), scale_factor=scale, mode="nearest")[0, 0]
        else:
            tc = F.avg_pool2d(t[None, None], a.scale)[0, 0].round()
            r = optimize(tc, ICCAD13_CARD, Knobs(iters=a.iters, lr=a.lr), litho=coarse)
            m = F.interpolate(r["mask"][None, None], scale_factor=a.scale, mode="nearest")[0, 0]
        ev = evaluate(m, t, ICCAD13_CARD, full)
        row = {"case": int(case), "seconds": round(time.time() - t0, 1)} | ev
        l2, pvb, epe = (PUBLISHED_CURVMULTI if a.protocol == "curvmulti" else PUBLISHED_SIMPLEILT)[int(case)]
        row |= {"l2_vs_pub_pct": round(100 * (ev["l2"] / l2 - 1), 2), "pvb_vs_pub_pct": round(100 * (ev["pvb"] / pvb - 1), 2)}
        print(json.dumps(row), flush=True)


def validate(a):
    card = load_card(a.card)
    card = card.replace(**{k: v for k, v in (("dose_mj_cm2", a.dose), ("threshold", a.threshold)) if v is not None})
    clip = CLIPS[a.clip]()
    litho = Litho(card, clip.target.shape)
    i_nom = litho.aerials(clip.target)[0]
    from anamorph.resist.rice_pfail import log_pfail
    lp = {t: log_pfail(litho.resist, i_nom, clip.gauges, t).exp() for t in ("gaussian", "saddlepoint")}
    for i, g in enumerate(clip.gauges):
        mc = mc_pfail(i_nom.numpy(), card, g.points, g.sense, a.trials, seed=i)
        print(json.dumps({"gauge": i, "kind": g.kind, "p_gauss": float(lp["gaussian"][i]),
                          "p_saddle": float(lp["saddlepoint"][i]), "p_mc": mc["p"],
                          "mc_ci": [mc["ci_lo"], mc["ci_hi"]], "verdict": verdict(float(lp["saddlepoint"][i]), mc)}))


def main(argv=None):
    p = argparse.ArgumentParser("anamorph")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("tierb")
    b.add_argument("--card", default="cards/highna_euv.yaml")
    b.add_argument("--clips", default="ls,t2t,via")
    b.add_argument("--iters", type=int, default=100)
    b.add_argument("--lambda", dest="lam", type=float, default=1.0)
    b.add_argument("--w-nils", type=float, default=0.5)
    b.add_argument("--w-mrc", type=float, default=1.0)
    b.add_argument("--trials", type=int, default=0, help="MC trials for the worst gauge (0 = skip)")
    b.add_argument("--out", default="")
    b.add_argument("--smo", action="store_true", help="add a stochastic config that also learns the source")
    _clip_args(b)
    b.add_argument("--yield-log10", type=float, default=-9.0, help="clip P_fail target for dose_to_yield")
    f = sub.add_parser("fronts")
    f.add_argument("--card", default="cards/highna_euv.yaml")
    f.add_argument("--clips", default="ls,t2t,via")
    f.add_argument("--iters", type=int, default=100)
    f.add_argument("--mrc-grid", default="1,10")
    f.add_argument("--nils-grid", default="0,0.5,2,8,32")
    f.add_argument("--lam-grid", default="0,0.1,0.3,1,3")
    f.add_argument("--yield-log10", type=float, default=-9.0, help="clip P_fail target for dose_to_yield")
    f.add_argument("--epe-budget", type=int, default=0)
    f.add_argument("--methods", default="nils,stochastic", help="comma list of nils, stochastic, smo, stochastic_pw, smo_pw")
    f.add_argument("--seeds", default="0")
    f.add_argument("--init-noise", type=float, default=0.0, help="seeded jitter on the initial mask (0: seeds are identical)")
    f.add_argument("--l2-per-lambda", type=float, default=0.0, help="w_l2 = 1 + this * lambda_pfail (fidelity that keeps up with the P_fail pull)")
    f.add_argument("--mrc-project", action="store_true", help="snap each final mask to MRC (hard open, then close)")
    f.add_argument("--score", choices=["nominal", "pw"], default="nominal",
                   help="headline D*: best focus, or the worst focus corner of the process window")
    _clip_args(f)
    h = sub.add_parser("hotspots")
    h.add_argument("--card", default="cards/highna_euv.yaml")
    h.add_argument("--bbox", default="", help="x0,y0,x1,y1 layout nm (default: the top cell's bbox)")
    h.add_argument("--iters", type=int, default=0, help="0: score the drawn layout; >0: EPE-only ILT per window")
    h.add_argument("--top", type=int, default=20)
    h.add_argument("--yield-log10", type=float, default=-9.0)
    _clip_args(h)
    a_ = sub.add_parser("tiera")
    a_.add_argument("--openilt", required=True, help="path to an OpenILT checkout (kernels + ICCAD2013 glp)")
    a_.add_argument("--cases", default="1,2,3,4,5,6,7,8,9,10")
    a_.add_argument("--scale", type=int, default=4)
    a_.add_argument("--iters", type=int, default=80)
    a_.add_argument("--lr", type=float, default=0.1)
    a_.add_argument("--protocol", choices=["anamorph", "simpleilt", "curvmulti"], default="anamorph")
    a_.add_argument("--gradient", choices=["exact", "openilt", "openilt-exact"], default="exact")
    v = sub.add_parser("validate")
    v.add_argument("--card", default="cards/highna_euv.yaml")
    v.add_argument("--clip", default="ls")
    v.add_argument("--dose", type=float)
    v.add_argument("--threshold", type=float)
    v.add_argument("--trials", type=int, default=20000)
    a = p.parse_args(argv)
    {"tierb": tierb, "fronts": fronts, "hotspots": hotspots, "tiera": tiera, "validate": validate}[a.cmd](a)


if __name__ == "__main__":
    main()
