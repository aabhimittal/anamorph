import dataclasses as dc
import json
import math
from pathlib import Path

import gdstk
import numpy as np
import pytest
import torch

from anamorph.agent.boundary import SCHEMA, check_evolve_edit, check_paths, load_knobs
from anamorph.bench.euv_clips import line_space, suite
from anamorph.card import load_card
from anamorph.fullchip.tiling import run_tiled
from anamorph.harness.run import record, set_determinism
from anamorph.io.gds import read_raster, write_mask
from anamorph.mask.mrc_morph import mrc_project, mrc_violations, se_size
from anamorph.opt.ilt import Knobs, evaluate, optimize
from anamorph.opt.metrics import HIGHNA, epe_violations, rectangles

ROOT = Path(__file__).resolve().parents[1]
CARD = load_card(ROOT / "cards/highna_euv.yaml")


def test_anamorphic_mrc_is_anisotropic():
    ky, kx = se_size(32, CARD)  # 32 nm at the reticle -> 8 nm (x), 4 nm (y) at the wafer
    assert (ky, kx) == (3, 7)
    m = np.zeros((64, 64))
    m[:, 30:35] = 1             # 5 px wide in x: violates the 7 px x-rule
    assert mrc_violations(m, CARD) > 0
    assert mrc_violations(m.T.copy(), CARD) == 0   # 5 px tall in y: fine under the 3 px y-rule


def test_mrc_project_removes_slivers_and_notches_and_keeps_clean_masks():
    clean = np.zeros((64, 64))
    clean[:, 20:40] = 1                         # a 20 px line, wrapping in y
    m = clean.copy()
    m[10:20, 50:53] = 1                         # 3 px sliver (< 7 px x-rule)
    m[30, 20:40] = 0                            # 1 px notch across the line (< 3 px y space rule)
    assert mrc_violations(m, CARD) > 0
    assert mrc_violations(mrc_project(m, CARD), CARD) == 0
    assert (mrc_project(m, CARD) == clean).all()
    assert (mrc_project(clean, CARD) == clean).all()


def test_epe_and_shots():
    t = np.zeros((128, 128))
    t[30:90, 40:52] = 1
    assert epe_violations(t, t, 1.0, HIGHNA) == 0
    shifted = np.roll(t, 5, axis=1)
    assert epe_violations(shifted, t, 1.0, HIGHNA) > 0
    assert len(rectangles(t)) == 1
    t[60:70, 52:60] = 1
    assert len(rectangles(t)) == 3


def test_ilt_improves_and_is_deterministic():
    clip = line_space(24, 12, periods=2)
    k = Knobs(iters=60)
    a = optimize(clip.target, CARD, k, clip.gauges)
    b = optimize(clip.target, CARD, k, clip.gauges)
    assert torch.equal(a["mask"], b["mask"])
    base = evaluate(clip.target, clip.target, CARD, a["litho"])
    assert evaluate(a["mask"], clip.target, CARD, a["litho"])["l2"] < base["l2"]


def test_stochastic_term_moves_worst_gauge():
    clip = line_space(24, 12, periods=2)
    ev = []
    for lam in (0.0, 1.0):
        r = optimize(clip.target, CARD, Knobs(iters=60, lambda_pfail=lam), clip.gauges)
        ev.append(max(evaluate(r["mask"], clip.target, CARD, r["litho"], clip.gauges)["log10_pfail"]))
    assert ev[1] < ev[0] - 0.3


def test_knob_schema_matches_dataclass_and_rejects_junk():
    assert set(SCHEMA["properties"]) == {f.name for f in dc.fields(Knobs)}
    assert load_knobs({"lambda_pfail": 2.0}).lambda_pfail == 2.0
    for bad in ({"lambda_pfail": -1}, {"threshold": 0.3}, {"mask": "spline"}):
        with pytest.raises(Exception):
            load_knobs(bad)


def test_evolve_gate():
    src = (ROOT / "anamorph/opt/ilt.py").read_text()
    inside = src.replace("    hard = it >= start\n", "    hard = it >= start - 1\n")
    outside = src.replace("self.nom = SOCS.build", "self.nom = SOCS.build  # tweak\n        self.nom = SOCS.build")
    assert inside != src and check_evolve_edit(src, inside) == []
    assert check_evolve_edit(src, outside)
    assert check_evolve_edit(src, src.replace("# EVOLVE-BLOCK-END", "")) != []
    assert check_paths(["anamorph/resist/rice_pfail.py"]) and not check_paths(["anamorph/opt/ilt.py"])


def test_tiling_identity_and_healing():
    t = (torch.rand(100, 140, generator=torch.Generator().manual_seed(0)) > 0.5).double()
    assert torch.equal(run_tiled(t, lambda w, init: w.clone(), tile=32, halo=8), t)
    assert torch.equal(run_tiled(t, lambda w, init: init.clone(), tile=32, halo=8, heal=True), t)


def test_gds_roundtrip(tmp_path):
    m = np.zeros((40, 50))
    m[5:20, 10:30] = 1
    m[25:35, 5:45] = 1
    write_mask(m, tmp_path / "m.gds", pixel_nm=2.0)
    back = read_raster(str(tmp_path / "m.gds"), 1, 0, (0, 0, 100, 80), 2.0)
    assert np.array_equal(back, m)


def test_run_record_is_content_addressed(tmp_path):
    set_determinism(0)
    clip = suite()[0]
    d1 = record(tmp_path, 0, {"x": torch.ones(3), "score": 1.0}, target=clip.target, knobs={"a": 1})
    d2 = record(tmp_path, 0, {"x": torch.ones(3), "score": 1.0}, target=clip.target, knobs={"a": 1})
    d3 = record(tmp_path, 1, {"x": torch.ones(3), "score": 1.0}, target=clip.target, knobs={"a": 1})
    assert d1 == d2 != d3 and (d1 / "manifest.json").exists()


def test_smo_learns_the_source_within_the_fill_limit():
    clip = line_space(24, 12, periods=2)
    k = Knobs(iters=20, lambda_pfail=1.0, smo=True, pfr_min=0.3)
    r = optimize(clip.target, CARD, k, clip.gauges)
    lit = r["litho"]
    w0 = torch.softmax(type(lit)(CARD, clip.target.shape).logits, 0)
    assert (lit.weights() - w0).abs().sum() > 0.05
    assert float(lit.pfr()) > 0.3 - 0.02
    assert evaluate(r["mask"], clip.target, CARD, lit, clip.gauges)["l2"] >= 0


def _max_gap(hand, autos, n):
    """Largest distance from a hand-gauge sample to the nearest same-sense auto-gauge sample (periodic)."""
    from anamorph.resist.rice_pfail import sample_path
    a = [(g.sense, sample_path(g.points, 0.25)[0].numpy()) for g in autos]
    worst = 0.0
    for g in hand:
        xy = sample_path(g.points, 0.5)[0].numpy()
        d = np.full(len(xy), np.inf)
        for s, axy in a:
            if s == g.sense:
                dd = np.abs(xy[:, None] - axy[None]) % n
                d = np.minimum(d, np.hypot(*np.minimum(dd, n - dd).transpose(2, 0, 1)).min(1))
        worst = max(worst, float(d.max()))
    return worst


def test_auto_gauges_recover_the_hand_gauges():
    from anamorph.bench.gauges import auto_gauges
    for clip in suite():
        auto = auto_gauges(clip.target)
        gap = _max_gap(clip.gauges, auto, clip.target.shape[0])
        # t2t: auto stops one line width (12 px) before the tip, at y=27; the hand gauge at y=32
        assert gap <= (5.0 if clip.name.startswith("t2t") else 1e-9), (clip.name, gap)
        assert len(auto) >= len(clip.gauges)


def test_auto_gauges_on_a_gds_window(tmp_path):
    """A line and a pad drawn in GDS: the line gets a trimmed break gauge, the pad a missing
    gauge, the space between them a bridge gauge, and nothing within the seam margin."""
    import gdstk
    from anamorph.bench.gauges import auto_gauges
    lib = gdstk.Library(unit=1e-9, precision=1e-12)
    c = lib.new_cell("TOP")
    c.add(gdstk.rectangle((100, 50), (160, 590), layer=11))     # 60 nm x 540 nm line
    c.add(gdstk.rectangle((240, 250), (320, 330), layer=11))    # 80 nm pad, 80 nm away
    lib.write_gds(tmp_path / "w.gds")
    t = read_raster(tmp_path / "w.gds", 11, 0, (0, 0, 640, 640), 5.0)   # 5x shrink -> 128 px
    g = auto_gauges(t, margin=16)
    kinds = sorted(x.kind for x in g)
    assert kinds.count("break") == 1 and kinds.count("missing") == 1 and "bridge" in kinds, kinds
    brk = next(x for x in g if x.kind == "break")
    assert brk.points[0][0] == 25.5 and brk.points[0][1] >= 16 + 12   # line center, trimmed
    assert all(16 <= p <= 111 for x in g for q in x.points for p in q)


def test_hotspots_tile_a_layout_and_rank_by_process_window_dose(tmp_path, capsys):
    """Window interiors start on the bbox grid, D*_PW >= D* everywhere, the summary is ranked."""
    import gdstk
    from anamorph.cli import main
    lib = gdstk.Library(unit=1e-9, precision=1e-12)
    c = lib.new_cell("TOP")
    c.add(gdstk.rectangle((100, 50), (160, 590), layer=11), gdstk.rectangle((240, 250), (320, 330), layer=11))
    lib.write_gds(tmp_path / "w.gds")
    main(["hotspots", "--gds", str(tmp_path / "w.gds"), "--bbox", "0,0,960,640", "--top", "9"])
    out = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    rows, top = out[:-1], out[-1]["summary"]["top"]
    assert rows and all((r["x0"] + 80) % 480 == 0 and (r["y0"] + 80) % 480 == 0 for r in rows)
    assert all(r["dose_to_yield_pw"] >= r["dose_to_yield"] for r in rows)
    ok = [r["dose_to_yield_pw"] for r in rows if r["epe"] == 0]
    assert [r["dose_to_yield_pw"] for r in top] == sorted(ok, reverse=True)
    assert out[-1]["summary"]["misprints"] == len(rows) - len(ok)


def test_pw_pfail_adds_the_defocus_corner_to_the_loss():
    clip = line_space(24, 12, periods=2)
    h = lambda pw: optimize(clip.target, CARD, Knobs(iters=2, lambda_pfail=1.0, pw_pfail=pw), clip.gauges)["history"][0]
    assert h(True)["log10_pfail"] > h(False)["log10_pfail"]   # same mask at it 0: max over corners >= nominal


def test_init_noise_makes_the_seed_matter_and_stays_deterministic():
    clip = line_space(24, 12, periods=2)
    run = lambda s: optimize(clip.target, CARD, Knobs(iters=10, init_noise=0.5, seed=s), clip.gauges)["mask_soft"]
    assert torch.equal(run(1), run(1)) and not torch.equal(run(1), run(2))


def test_fronts_auto_fidelity_climbs_the_ladder_until_the_mask_prints(monkeypatch, capsys):
    """--l2-per-lambda auto: lambda>0 points refit with c = 0, 10, 30, ... and stop at the first EPE 0;
    lambda=0 and NILS points fit once with w_l2 = 1."""
    import anamorph.cli as cli
    seen = []
    def fake_opt(target, card, knobs, gauges, **kw):
        seen.append(knobs.w_l2)
        return {"mask": target, "litho": None, "w_l2": knobs.w_l2}
    def fake_eval(mask, target, card, litho, gauges, **kw):
        w_l2 = seen[-1]
        return {"epe": 0 if w_l2 >= 1 + 30 * 0.3 else 2, "pvb": 0, "l2": 0, "mrc": 0, "log10_pfail": [-9.0],
                "dose_to_yield": 1.0, "dose_to_yield_pw": 1.0}
    monkeypatch.setattr(cli, "optimize", fake_opt)
    monkeypatch.setattr(cli, "evaluate", fake_eval)
    cli.main(["fronts", "--clips", "ls", "--methods", "smo_pw,nils", "--lam-grid", "0,0.3", "--nils-grid", "0",
              "--mrc-grid", "10", "--l2-per-lambda", "auto"])
    rows = [r for r in map(json.loads, capsys.readouterr().out.splitlines()) if "method" in r]
    by = {(r["method"], r.get("lambda_pfail", r.get("w_nils"))): r for r in rows}
    assert (by["smo_pw", 0.3]["fits"], by["smo_pw", 0.3]["w_l2"], by["smo_pw", 0.3]["epe"]) == (3, 1 + 30 * 0.3, 0)
    assert (by["smo_pw", 0.0]["fits"], by["smo_pw", 0.0]["w_l2"]) == (1, 1.0)
    assert (by["nils", 0.0]["fits"], by["nils", 0.0]["w_l2"]) == (1, 1.0)
    assert seen == [1.0, 1.0, 1 + 10 * 0.3, 1 + 30 * 0.3, 1.0]


def test_adabox_shots_reproduce_the_original_adaptive_boxes():
    """Counts and RNG stream match OpenILT's adaptive-boxes (run on these masks with np.random.seed);
    the greedy cover differs, which is why it was not comparable."""
    from anamorph.opt.metrics import adabox_shots, shot_count
    rng = np.random.default_rng(7)
    ms = []
    for _ in range(6):
        m = np.zeros((48, 48), np.uint8)
        for _ in range(6):
            y, x = rng.integers(0, 40, 2)
            h, w = rng.integers(3, 14, 2)
            m[y:y + h, x:x + w] = 1
        ms.append(m)
    yy, xx = np.mgrid[:48, :48]
    ms.append(((yy - 24) ** 2 + (xx - 20) ** 2 < 150).astype(np.uint8))
    assert [adabox_shots(m, seed=s) for m in ms for s in (0, 1)] == [6, 6, 7, 7, 6, 6, 7, 7, 8, 8, 6, 6, 22, 23]
    assert shot_count(ms[-1]) == 15
    plus = np.zeros((21, 21))
    plus[8:13, 2:19] = plus[2:19, 8:13] = 1
    assert adabox_shots(plus) == 3


def test_bspline_mask_has_16x_fewer_variables_and_rounds_only_corners():
    from anamorph.mask.levelset import MaskParam
    from anamorph.bench.euv_clips import via_array
    ls = line_space(24, 12, periods=4).target.double()
    p = MaskParam(ls, "bspline")
    assert p.theta.numel() * 16 == ls.numel() and torch.equal(p.binary(), ls)   # interpolating init
    via = via_array(32, 16).target.double()
    b = MaskParam(via, "bspline").binary()
    inner = torch.from_numpy(np.array(via.numpy(), bool))
    # rounded corners only: every via keeps its 8 x 8 core, and nothing appears far from a via
    core = -torch.nn.functional.max_pool2d(-via[None, None], 9, 1, 4)[0, 0] > 0.5   # erosion
    near = torch.nn.functional.max_pool2d(via[None, None], 5, 1, 2)[0, 0] > 0.5
    assert bool((b[core] == 1).all()) and bool((b[~near] == 0).all()) and not torch.equal(b, via)
    m = p()
    m.sum().backward()
    assert p.theta.grad is not None and p.theta.grad.abs().sum() > 0


def test_multigon_and_spline_export_round_trip_to_the_same_pixels(tmp_path):
    from anamorph.io.gds import read_spline, write_spline
    yy, xx = np.mgrid[:64, :64] + 0.5
    m = 1 / (1 + np.exp((np.hypot(xx - 30, yy - 34) - 13.3) / 1.5))     # soft disk, touches nothing
    m += (np.abs(xx - 56) < 4) & (yy > 40)                                 # a bar cut by the window edge
    ref = m > 0.5
    for fmt, ext in [("rects", ".gds"), ("multigon", ".gds"), ("multigon", ".oas")]:
        write_mask(m, tmp_path / f"{fmt}{ext}", pixel_nm=2.0, origin_nm=(10, 20), fmt=fmt)
        back = read_raster(str(tmp_path / f"{fmt}{ext}"), 1, 0, (10, 20, 138, 148), 2.0) > 0.5
        assert (back != ref).sum() <= (0 if fmt == "rects" else 4), fmt
    write_spline(m, tmp_path / "m.json", pixel_nm=2.0, origin_nm=(10, 20))
    polys = read_spline(tmp_path / "m.json")
    assert len(polys) == 2
    pts = np.stack([10 + xx.ravel() * 2, 20 + yy.ravel() * 2], 1)
    back = np.asarray(gdstk.inside(pts, polys)).reshape(64, 64)
    assert (back != ref).sum() <= 8


def test_m3d_adds_the_minus_focus_corner_and_the_window_takes_the_worst():
    from anamorph.opt.ilt import Litho, focus_corners
    from anamorph.optics.m3d import BoundaryLayerM3D
    clip = line_space(24, 12, periods=4)
    m = clip.target.double()
    thin = Litho(CARD, m.shape)
    i_min = thin.aerials(m)[2]
    assert len(focus_corners(thin, m, i_min, CARD)) == 1
    zero = Litho(CARD, m.shape, m3d=BoundaryLayerM3D().double())      # zero kernels: still symmetric
    pos, neg = focus_corners(zero, m, zero.aerials(m)[2], CARD)
    assert torch.allclose(pos, neg, atol=1e-6)
    k = BoundaryLayerM3D().double()
    with torch.no_grad():
        k.kernel.normal_(0, 0.05)
    lit = Litho(CARD, m.shape, m3d=k)
    pos, neg = focus_corners(lit, m, lit.aerials(m)[2], CARD)
    assert (pos - neg).abs().max() > 1e-3
    ev = evaluate(m, clip.target, CARD, lit, clip.gauges, yield_log10=-6)
    from anamorph.resist.dose import dose_to_yield
    worst = max(dose_to_yield(lit.resist, i, clip.gauges, -6, "saddlepoint") for i in (lit.aerials(m)[0], pos, neg))
    assert ev["dose_to_yield_pw"] == pytest.approx(worst, rel=1e-3)


def _tiled_rank(rank, world, port, t, q):
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    q.put((rank, run_tiled(t, lambda w, init: (w + 0.5 * init + w.sum() * 1e-3) % 1.0, tile=32, halo=8).numpy()))  # numpy: a shared-memory tensor dies with its process
    dist.destroy_process_group()


def test_distributed_tiling_matches_one_process():
    import socket
    import torch.multiprocessing as mp
    t = torch.rand(100, 140, generator=torch.Generator().manual_seed(0)).double()
    ref = run_tiled(t, lambda w, init: (w + 0.5 * init + w.sum() * 1e-3) % 1.0, tile=32, halo=8)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=_tiled_rank, args=(r, 3, port, t, q)) for r in range(3)]
    for p in ps:
        p.start()
    outs = [q.get(timeout=120) for _ in ps]
    for p in ps:
        p.join()
    assert all(np.array_equal(o, ref.numpy()) for _, o in outs)


def test_llm_driver_validates_proposals_and_stops_at_the_token_budget():
    from types import SimpleNamespace as NS
    from anamorph.agent.llm import llm_search
    props = iter([{"lambda_pfail": 0.3, "w_mrc": 10.0}, {"lambda_pfail": -1.0, "w_mrc": 10.0},   # 2nd: below schema min
                  {"lambda_pfail": 1.0, "w_mrc": 30.0}] + [{"lambda_pfail": 2.0, "w_mrc": 1.0}] * 10)
    seen = []

    class Msgs:
        def create(self, **kw):
            seen.append(kw)
            text = json.dumps({"reason": "r", "knobs": next(props)})
            return NS(content=[NS(type="text", text=text)], stop_reason="end_turn",
                      usage=NS(input_tokens=900, output_tokens=100))

    best, trials, spend = llm_search(lambda k: abs(k.lambda_pfail - 1) + k.w_mrc / 100, {"lambda_pfail": (0, 3), "w_mrc": (1, 100)},
                                     budget_s=60, task="t", fixed={"iters": 5}, client=NS(beta=NS(messages=Msgs())),
                                     max_tokens_total=4000)
    assert spend["calls"] == 4 and spend["stop"] == "token_budget" and spend["usd"] == pytest.approx(4 * (900 * 4 + 100 * 20) / 1e6)
    assert trials[1][0] == math.inf and trials[1][2].startswith("rejected")
    assert best[1] == {"lambda_pfail": 1.0, "w_mrc": 30.0, "iters": 5}
    assert "rejected" in seen[2]["messages"][0]["content"]                     # the model sees why
    assert seen[0]["output_config"]["format"]["schema"]["properties"]["knobs"]["required"] == ["lambda_pfail", "w_mrc"]
