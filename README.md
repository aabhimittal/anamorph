# anamorph

A differentiable inverse-lithography (ILT) engine for High-NA EUV that is aware of
stochastics and anamorphic optics. It optimizes curvilinear masks to minimize **stochastic
failure probability**, not just EPE, under (4×, 8×) anamorphic, polarization-aware imaging
at NA 0.55. Every probability it reports is checked against an independent Monte-Carlo
photon/acid simulator.

> **Status:** M0–M1 core, CPU-verified. See the milestone table. All physical parameters
> in `cards/` are illustrative, not calibrated, so P_fail is **model-relative**, not a
> yield prediction.

## Pipeline

```
mask θ ──► MaskParam (pixel | level set) ──► m ∈ [0,1]
          └─ MRC: soft open/close with reticle-space (anamorphic) boxes
m ──► thin mask (+ boundary-layer M3D operator, zero until fitted to a rigorous ref)
  ──► SOCS (vector, anamorphic radiometry, obscuration, defocus)   ◄─ checked vs full Abbe
  ──► aerial I (nominal / +dose / defocus−dose)
  ──► resist: Gaussian acid blur → latent R → soft threshold
  ──► GRF moments of R + exact compound-Poisson CGF
  ──► per-gauge log P_fail: Rice upcrossing bound, saddlepoint (r*) tail  ◄─ checked vs MC
loss = L2 + PVB + λ·log10(Σ_g P_fail) + MRC + binarization  (− NILS for the baseline)
```

| Module | What it does |
|---|---|
| `optics/pupil.py` | Source sampling (conventional/annular/dipole/quasar); vector unpolarized pupil (6 components), anamorphic radiometric factor, central obscuration, defocus, immersion index |
| `optics/abbe.py`, `optics/socs.py` | Abbe reference. SOCS kernels come from an SVD of the source×pupil matrix, so the TCC is never formed and full rank reproduces Abbe to 1e-15. Also wraps external (ICCAD-13) kernels |
| `optics/anamorphic.py` | Wafer↔reticle geometry |
| `optics/m3d.py` | Thin mask + learnable edge-direction-resolved boundary-layer M3D operator and its fitting loop |
| `resist/compact.py`, `resist/grf_stochastic.py` | Blur/threshold resist; per-pixel mean, gradient, variance and derivative-covariance maps |
| `resist/rice_pfail.py` | Differentiable P_fail per gauge: Rice formula for a non-stationary process crossing a moving level, with Gaussian or saddlepoint tails |
| `resist/dose.py` | Dose-to-yield: the dose at which the clip's union-bound P_fail meets a target (∞ for a deterministic misprint) |
| `mask/` | Pixel and level-set parameterizations; differentiable and hard MRC |
| `opt/ilt.py` | Optimizer, process window (`pw_pfail` adds the defocus corner's P_fail to the loss; D\*_PW scores it), straight-through binarized phase, `EVOLVE-BLOCK` step policy |
| `opt/smo.py` | Source-mask optimization: Abbe sum with learnable (softmax) source weights and a pupil-fill-ratio floor |
| `opt/metrics.py` | L2, PVBand, EPE (ICCAD-13 rule or High-NA rule), shots, ILS, MRC |
| `fullchip/tiling.py` | Halo tiling with a half-tile-shifted healing pass |
| `harness/` | MC stochastic checker + verdict, Abbe-vs-SOCS check, deterministic content-addressed run records |
| `agent/` | Knob schema, EVOLVE-BLOCK diff gate, read-only path gate, random-search baseline |
| `bench/` | EUV clip benchmark v0 (L/S, tip-to-tip, vias with gauges), automatic break/bridge/missing gauges on any raster target (`gauges.py`), ICCAD-13 `.glp` + contest-kernel adapter, LithoBench/MaskOpt `.npy/.png` loader |
| `io/gds.py` | GDS/OASIS window rasterization in, rectangle-cover mask out (wafer or reticle coordinates) |

## Demo

[**anamorph playground**](https://aabhimittal.github.io/anamorph/) is a static page in `demo/`.
Paint a mask on the L/S, tip-to-tip or via clip and watch the High-NA aerial image and the
printed contour update live in the browser:
- **Forward model:** `demo/litho.js` is a port of the SOCS + resist path using the engine's 24
  strongest kernels. On load, the page checks itself against engine values exported by
  `demo/build_data.py`.
- **From the engine:** the ILT masks (edge-placement vs stochastic-aware), their P_fail,
  PV band and MRC, and the Gaussian vs saddlepoint vs Monte-Carlo tail sweep.

```bash
python demo/build_data.py                  # regenerate demo/data.json (~2 min CPU)
node demo/check.js                         # browser model vs engine, max |err| ~1e-6
python -m http.server -d demo 8000         # open http://localhost:8000
```

`.github/workflows/pages.yml` deploys it on every push to `main` that touches `demo/`.
Pages must be enabled once under *Settings → Pages → Source: GitHub Actions*.

## Quickstart

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch   # or a CUDA build
pip install -e ".[test]" mpmath
pytest -q                                                            # ~5 min on 4 CPU cores

# Tier B: EPE-only vs NILS-proxy vs stochastic-aware ILT, MC-checking the worst gauge
python -m anamorph tierb --clips ls,t2t,via --lambda 1.0 --iters 100 --trials 20000 --out runs
python -m anamorph tierb --clips t2t --lambda 0.3 --w-mrc 30 --smo      # + learnable source

# Equal-budget fronts: NILS vs stochastic vs SMO weights x MRC weights x 3 jittered seeds,
# scored by dose-to-yield on automatic gauges (--gauges hand for the old hand gauges)
python -m anamorph fronts --clips ls --methods nils,stochastic,smo --seeds 0,1,2 \
    --init-noise 0.5 --mrc-grid 1,10,30 --mrc-project                    # ~1 h per clip, 1 thread
# + the defocus corner in the loss, best point picked by process-window dose-to-yield
python -m anamorph fronts --clips via --methods smo,smo_pw --seeds 0,1,2 --init-noise 0.5 --mrc-project --score pw
# + fidelity that scales with lambda (w_l2 = 1 + 30*lambda): fixes the real window (finding 17)
python -m anamorph fronts --clips "" --gds gcd_45nm.gds --windows "7060,1635" --methods smo_pw --seeds 0,1,2 \
    --init-noise 0.5 --lam-grid 0.1,0.3,1,3 --mrc-grid 1,10,30 --mrc-project --score pw --l2-per-lambda 30
# Same, on 640 nm windows of a real layout (layer 11/0, 5 nm pixels)
python -m anamorph fronts --clips "" --gds gcd_45nm.gds --windows "7060,1635" --seeds 0,1,2 --init-noise 0.5 --mrc-project
# Stochastic hotspot map: ILT + MRC projection per 640 nm window, printing windows ranked by
# process-window dose-to-yield, misprints listed apart (~18 s/window, 1 thread)
python -m anamorph hotspots --gds gcd_45nm.gds --bbox 7060,1635,16660,11235 --iters 100

# Analytic (Gaussian and saddlepoint) vs Monte-Carlo P_fail on every gauge of a clip
python -m anamorph validate --clip ls --dose 10 --threshold 0.2 --trials 20000

# Tier A: ICCAD-13 with the contest kernels from an OpenILT checkout (MIT)
git clone --depth 1 https://github.com/OpenOPC/OpenILT
python -m anamorph tiera --openilt OpenILT --cases 1,2,3
# M0 parity: OpenILT's SimpleILT protocol + its approximate gradient, vs its README table
python -m anamorph tiera --openilt OpenILT --protocol simpleilt --gradient openilt
# M0 parity: LithoBench's CurvMulti protocol + its 24-kernel hand gradient (~8 min/case on CPU)
git clone https://github.com/shelljane/lithobench
python -m anamorph tiera --openilt lithobench --protocol curvmulti --gradient openilt-exact
```

## Findings so far

These come from runs in this repo, on CPU only, with illustrative parameters. Reproduce
them with the commands above.

1. **The Gaussian GRF tail is not good enough.** On a 16 nm-trench L/S at low dose, the
   Gaussian approximation was off by 4–13× against Monte Carlo at P ≈ 1e-3 to 1e-4. Its
   errors have opposite signs for the two failure types:
   - **Breaks** (lower tail of the acid count): it over-predicts, which is conservative.
   - **Bridges** (upper tail): it under-predicts by about 10×, which is anti-conservative.

   This follows from Poisson skew. The saddlepoint tail built on the exact
   compound-Poisson CGF matched MC to within 1.5× in every resolvable case.
2. **The aggregate is `log Σ P`, not `Σ log P`.** A sum of per-gauge logs rewards pushing
   already-negligible gauges lower. The log of the union bound concentrates the
   gradient on the worst gauge.
3. **Grey-level cheating.** A pixel ILT lowers its loss with partially transmitting pixels
   that binarization then erases. On L/S, the soft mask reached log10 P ≈ −9.4, but its
   binarized version only reached −7.9. A straight-through binarized phase, with a
   warm-restarted step size, closes the gap.
4. **Tier-B v0** (`tierb --iters 100 --lambda 1.0`, single seed, CPU). These are fixed-λ
   points, not equal-EPE Pareto fronts.

   | clip | config | L2 | PVB | EPE (3 nm) | MRC viol. | worst log10 P_fail |
   |---|---|---|---|---|---|---|
   | L/S p24 | EPE-only | 0 | 768 | 0 | 0 | −7.66 (break) |
   | L/S p24 | stochastic | 512 | 296 | 0 | 192 | −9.16 (bridge) |
   | T2T p24 g16 | EPE-only | 128 | 352 | 0 | 96 | −5.27 (break) |
   | T2T p24 g16 | stochastic | 1040 | 216 | 8 | 0 | −14.77 (break) |
   | via p32 | EPE-only | 768 | 768 | 0 | 0 | −11.62 (bridge) |
   | via p32 | stochastic | 704 | 768 | 0 | 352 | −13.02 (bridge) |

   The two stochastic rows changed after a bug fix. The Gaussian moment maps were sampled
   with zero padding, not periodically. A bridge gauge whose centerline falls between the
   last pixel and the tile edge (x = N − 0.5, on L/S and vias) therefore saw a wrong
   P_fail, and the optimizer pushed on it. `test_pfail_is_translation_invariant_across_the_tile_edge`
   now guards this. The saddlepoint lattice and the MC checker were already periodic.

   At the card dose, every P_fail lands in the MC **model-only** regime (no failures in
   20k trials). That agrees with the model but does not confirm it. The quantitative
   model-vs-MC agreement comes from the low-dose cases in `tests/test_stochastic.py`. The
   NILS baseline (`w_nils=0.5`) barely moved away from EPE-only. Finding 8 replaces this
   table with equal-budget fronts. Note that the L/S and via stochastic rows here break MRC
   (192 and 352 violations), so they are not manufacturable.

   Tier-A on all 10 ICCAD-13 cases, with the contest kernels, 4 nm optimization grid,
   80 iterations and evaluation at 1 nm: mean L2 31.8k, mean PVB 44.3k, 1–3 min per case
   on CPU. These used the pixel-center target and are not comparable to OpenILT's table
   (see finding 6).
5. **On thin-mask optics, anamorphism is nearly invisible.** In wafer coordinates, (4×, 8×)
   only changes the radiometric factor, by less than 1e-2 in intensity. The real anamorphic
   effects live in reticle-space MRC (a 32 nm rule becomes 8 nm in x and 4 nm in y) and in
   M3D shadowing. The engine models MRC; M3D still needs a rigorous reference.
6. **M0 parity: anamorph reproduces OpenILT exactly, but OpenILT's README table does not
   reproduce.** Run the SimpleILT protocol on all 10 ICCAD-13 cases at 2048² (20 SGD steps,
   lr 0.5, center 1024² window, OpenILT's approximate combo-kernel gradient). OpenILT's own
   code at commit `dabb97c` and anamorph give the same final mask (≤ 1 pixel different),
   L2/PVB within 3e-5 relative, and identical EPE. Both land at **+5.9% mean L2 and +7.5% mean
   PVB versus the README table**, up to +20% on a single case:

   | case | README L2 / PVB / EPE | OpenILT @dabb97c | anamorph | L2 vs README | PVB vs README |
   |---|---|---|---|---|---|
   | 1 | 43408 / 52281 / 3 | 48898 / 55022 / 8 | 48898 / 55022 / 8 | +12.6% | +5.2% |
   | 2 | 35326 / 41865 / 2 | 37327 / 46019 / 4 | 37327 / 46019 / 4 | +5.7% | +9.9% |
   | 3 | 75428 / 78805 / 43 | 81325 / 86683 / 47 | 81325 / 86684 / 47 | +7.8% | +10.0% |
   | 4 | 13649 / 22112 / 2 | 16409 / 26358 / 2 | 16409 / 26358 / 2 | +20.2% | +19.2% |
   | 5 | 37330 / 54977 / 2 | 37810 / 57472 / 0 | 37810 / 57472 / 0 | +1.3% | +4.5% |
   | 6 | 35711 / 51036 / 0 | 36710 / 52566 / 0 | 36710 / 52566 / 0 | +2.8% | +3.0% |
   | 7 | 29566 / 44576 / 0 | 29520 / 47599 / 2 | 29520 / 47599 / 2 | −0.2% | +6.8% |
   | 8 | 14327 / 20727 / 0 | 14291 / 24268 / 1 | 14291 / 24268 / 1 | −0.3% | +17.1% |
   | 9 | 45347 / 64063 / 0 | 47368 / 64929 / 2 | 47367 / 64927 / 2 | +4.5% | +1.3% |
   | 10 | 8404 / 16685 / 0 | 8951 / 19874 / 0 | 8951 / 19874 / 0 | +6.5% | +19.1% |
   | mean | 33850 / 44713 / 5.2 | 35861 / 48079 / 6.6 | 35861 / 48079 / 6.6 | +5.9% | +7.5% |

   Supporting checks, run in isolation:
   - our target raster equals `cv2.fillPoly` on all 10 clips (0 pixels different);
   - on the same mask our forward model and metrics equal OpenILT's simulator, pixel for pixel;
   - our compat gradient equals theirs to 6e-7 relative.

   OpenILT's code also reproduces the masks it ships in `tmp/MOSAIC_test*.png`, so the
   README table most likely comes from an earlier code version or a GPU run. That cannot
   be checked from the repository. CPU-only; OpenILT's numbers were measured on an RTX 3090.
7. **M0 parity, LithoBench: the published CurvMulti numbers reproduce, and so does
   anamorph.** We ran LithoBench's multi-level CurvMulti (256/512/1024 with 200/100/100 SGD
   steps, curvature weight 2e2, its all-kernel hand-written gradient) on all 10 ICCAD-13
   cases. Both runs used the same evaluation (nearest upsampling to 2048², the ICCAD-13
   EPE rule). Every case is within **0.03%** of the per-case numbers in
   `pyilt/curvmulti.py` at commit `9c74e82`:

   | case | published L2 / PVB / EPE | LithoBench @9c74e82 | anamorph | final mask px diff | L2 vs pub | PVB vs pub |
   |---|---|---|---|---|---|---|
   | 1 | 39112 / 48831 / 3 | 39112 / 48831 / 3 | 39112 / 48831 / 3 | 0 | +0.00% | +0.00% |
   | 2 | 31082 / 39102 / 0 | 31082 / 39102 / 0 | 31082 / 39100 / 0 | 1 | +0.00% | −0.01% |
   | 3 | 63569 / 76183 / 17 | 63561 / 76204 / 17 | 63569 / 76183 / 17 | 7 | +0.00% | +0.00% |
   | 4 | 8844 / 23986 / 0 | 8844 / 23986 / 0 | 8844 / 23986 / 0 | 0 | +0.00% | +0.00% |
   | 5 | 28721 / 53856 / 0 | 28721 / 53855 / 0 | 28721 / 53856 / 0 | 0 | +0.00% | +0.00% |
   | 6 | 29981 / 49084 / 0 | 29981 / 49084 / 0 | 29981 / 49084 / 0 | 0 | +0.00% | +0.00% |
   | 7 | 14813 / 42364 / 0 | 14812 / 42364 / 0 | 14813 / 42364 / 0 | 0 | +0.00% | +0.00% |
   | 8 | 10937 / 21210 / 0 | 10938 / 21209 / 0 | 10938 / 21209 / 0 | 0 | +0.01% | −0.00% |
   | 9 | 34791 / 62161 / 0 | 34791 / 62161 / 0 | 34791 / 62161 / 0 | 0 | +0.00% | +0.00% |
   | 10 | 7558 / 17393 / 0 | 7556 / 17392 / 0 | 7556 / 17390 / 0 | 32 | −0.03% | −0.02% |
   | mean | 26941 / 43417 / 2.0 | 26940 / 43419 / 2.0 | 26941 / 43416 / 2.0 | | | |

   At the intermediate levels, anamorph's masks differ from LithoBench's by 0–8 pixels,
   and L2/PVB differ by at most 65 px.

   LithoBench's hand-written gradient is not the true adjoint:
   - it applies K(f) where the adjoint needs K(−f);
   - on the contest kernels it is 9.5% off the autograd gradient.

   Reproducing the table therefore needs `--gradient openilt-exact`; `--gradient exact` is
   the correct gradient but gives a different trajectory.

   **Shipped litho labels match pixel for pixel.** LithoBench commits its CurvMulti outputs
   as `pyilt/CurvILT_{mask,target,resist}N.png` (2048², written by `Basic.sim`), and we
   compared them with anamorph's forward model on all 10 cases:
   - nominal resist printed from their mask vs their resist PNG: **0 pixels different**
     (80k–313k printed pixels per case);
   - their target PNG vs `glp_target(inclusive=True)`: **0 pixels different**;
   - their shipped masks scored by anamorph vs the published numbers: identical on 8
     cases, ±1 px on cases 8 and 10.

   So the published numbers come from exactly these masks, and our simulator and metrics
   are an independent re-implementation of that pipeline. This tests the same 24-kernel
   simulator as the rest of M0. It does not test physics.

   **Not checked:**
   - **LithoBench dataset labels** (the MetalSet/ViaSet/StdMetal/StdContact tiles in
     `lithodata.tar.gz`): the 14.7 GB Google Drive archive was still over its download
     quota on retry. The other Drive files (code bundle, pretrained models) download fine.
     Hugging Face has no mirror: `LithoBench/LithoBench` is an unrelated geology QA set,
     and `LithoBench-PDE` reuses LithoBench masks but labels them with Maxwell/PEB
     solutions, not LithoBench's aerial/resist images.
   - **LithoBench's SimpleILT comment numbers**: they come from `parallel()`, which needs
     `config/simpleilt512.txt`, and that file is not in the repository.
   - **MaskOpt**: there is no public data or code link, and its tables contain only
     deep-learning models.
8. **Dose-to-yield is the figure of merit; P_fail at the card dose is not.**
   `resist/dose.py` solves for D\*, the dose (mJ/cm²) at which the clip's union-bound
   P_fail meets a target (`evaluate(..., yield_log10=-9)`).
   - **Dose only moves the noise.** The aerial image is clear-field normalized and the
     threshold is relative to it, so dose changes the photon count and nothing else.
   - **log P_fail is affine in dose.** The compound-Poisson CGF scales as
     K_D(θ) = D·K₁(θ/D), so the large-deviation exponent is proportional to D. On the
     L/S target, log10 ΣP = −0.38, −1.51, −3.75, −8.23 at 10, 20, 40 and 80 mJ/cm²: a
     slope of 0.112 decades per mJ/cm² to three digits. D\* for targets 1e-3, 1e-6 and
     1e-9 is 33.3, 60.1 and 86.9, in equal steps of 26.8. A bracketed Illinois secant
     solves it in about 0.2 s.
   - **Checked against MC.** At D\* for a 1e-2 target, the sum of per-gauge MC
     probabilities (20k trials each) is 0.0118 (L/S), 0.0092 (T2T) and 0.0092 (vias).
     The worst gauge is within 10% of MC on all three.
     `test_dose_to_yield_meets_target_and_matches_monte_carlo` is the gate.
   - **Why it is better than P_fail at 40 mJ/cm².** Those values span 1e-5 to 1e-15, sit
     partly below the 1e-12 floor, and cannot be compared across clips. D\* is one
     number in the units that set scanner throughput.
   - Absolute D\* is model-relative (uncalibrated resist). Only ratios mean anything.

   **Tried and removed: optimizing at D\* instead of the card dose.** At 40 mJ/cm² the
   T2T gauges fall below the 1e-12 floor and the P_fail gradient flattens. Re-solving D\*
   every 10 iterations and evaluating the loss there avoids that. On the front (finding 9
   protocol, λ ∈ {0, 0.01, 0.03, 0.1, 0.3}), its best manufacturable T2T point needed
   28.9 mJ/cm², against 26.8 for the plain stochastic loss. It reached 15–21 mJ/cm² only
   with 8–36 EPE violations. On L/S and vias it made no difference. The knob was removed.
9. **Equal-budget fronts on hand gauges: the stochastic loss lowers dose-to-yield by 6–40%
   against a tuned NILS baseline. Overstated: see findings 11 and 12.** These masks were
   optimized and scored on the same partial hand gauges. Re-scored on automatic gauges, the
   L/S winner needs 182 mJ/cm², not 42. Run `fronts --clips ls,t2t,via --mrc-grid 1,10,30`. Each method gets
   5 weights × 3 MRC weights = 15 points, 100 iterations each, with a shared EPE-only
   endpoint (weight 0). The headline is the lowest D\* (target 1e-9) among
   manufacturable points: EPE 0 and 0 MRC violations. Single seed, CPU.

   | clip | EPE-only | tuned NILS | stochastic | stochastic vs NILS |
   |---|---|---|---|---|
   | L/S p24 | 49.6 (PVB 768) | 49.6 (any w) | **42.1** (λ 0.3, w_mrc 10; PVB 208) | −15% |
   | T2T p24 g16 | 61.3 (w_mrc 30) | 44.6 (w 8, w_mrc 30; PVB 464) | **26.8** (λ 0.3, w_mrc 30; PVB 160) | −40% |
   | via p32 | 34.8 | 33.7 (w 2, w_mrc 1; PVB 704) | **31.8** (λ 0.1, w_mrc 1; PVB 768) | −6% |

   - **MRC is the binding constraint, not EPE.** At `w_mrc=1`, every stochastic L/S point
     with λ > 0 and most via points with λ ≥ 0.3 break MRC. The manufacturable winners
     need `w_mrc` 10–30 on L/S and T2T.
   - **NILS is inert on L/S.** At all 15 settings the printed result is identical to
     EPE-only. The NILS term raises mean ILS on the soft mask (0.160 → 0.172), but the
     gain is grey-level and binarization removes it (finding 3).
   - **Tuning the baseline mattered.** On T2T, tuned NILS beats EPE-only by 27%, which
     the old fixed `w_nils=0.5` point did not show. Its front is noisy, though: on T2T,
     w 8 gives 75.8 at `w_mrc` 10 and 44.6 at `w_mrc` 30. A single seed makes the
     best-of-15 baseline partly luck. That favours the baseline, not the stochastic loss.
   - **The stochastic masks buy dose with area.** L2 grows (T2T: 1032 vs 464 px; L/S: 680
     vs 0) while EPE stays 0. The features widen inside the 3 nm EPE tolerance, which
     raises the margin to threshold and hence D\*. A tighter EPE rule would shrink this gain.
10. **SMO lowers dose-to-yield by 6–25% on hand gauges, and the gain is not just a narrower
    pupil. Only the via gain survives automatic gauges and 3 seeds (finding 12).**
    `Knobs(smo=True)` / `tierb --smo` learns softmax weights over every source point with
    σ ≤ 0.9, starting from the card dipole, under a pupil-fill-ratio floor of 0.2.
    - The forward model is checked against Abbe. With the off-card points switched off,
      it equals the card's Abbe image to 2.6e-7 (`test_source_litho_equals_abbe_on_the_card_source`).
    - Settings: 100 iterations, the best fixed-source λ and `w_mrc` per clip from finding 9,
      single seed.

    D\* (mJ/cm², target 1e-9), every entry with EPE 0:

    | clip | card dipole (PFR 0.35) | best parametric dipole at PFR 0.18–0.24 | **SMO** | card + stochastic | SMO + stochastic |
    |---|---|---|---|---|---|
    | L/S p24 | 49.6 | 52.4 | **46.6** (−6%) | 42.1 | 39.1, MRC 280 ✗ |
    | T2T p24 g16 | 61.3 | 49.0 (σ 0.7–0.9, 120°) | **46.1** (−25%) | 26.8 | 26.7 |
    | via p32 | 34.8 | 39.5 | **26.4** (−24%) | 31.8 | 27.0 |

    The parametric control used four variants: opening 50° or 70°, and σ_in 0.5, 0.6 or 0.7.
    Every SMO and parametric entry passes MRC except the one marked ✗.
    - **The control matters.** Every learned source ends at the fill floor (PFR
      0.20–0.23), so the obvious suspicion is that SMO just narrowed the pupil. It did more
      than that. The parametric dipoles at the same fill are worse than the card dipole on
      L/S and vias, and SMO beats the best of them on all three clips. The gain comes from
      re-weighting within the dipole, specific to each clip.
    - **It is free-form only in name here.** At most 0.2% of the weight left the card
      dipole's support. The off-card points start at logit −8 and never turned on within
      100 iterations. That might be a real optimum or the initialization; it was not tested.
    - **Gains don't compound with the stochastic loss.** Joint SMO + stochastic is no
      better than either alone on T2T and vias, and on L/S it breaks MRC. Its λ and `w_mrc`
      were tuned for a fixed source, so this is untuned, not a negative result. The best
      manufacturable results so far are L/S 42.1 (fixed + stochastic), T2T about 26
      (stochastic, either source) and vias 26.4 (SMO alone).
    - **Cost.** SMO took 10–40× the wall-clock of a fixed-source run when this table was
      made. The fields are now computed on the band-limited grid, i.e. only the
      frequencies the pupil can pass (NA(1+σ)/λ), and then Fourier-upsampled. That is exact
      to 1e-7 against Abbe and brings SMO to 1.1–1.5× a fixed-source run (T2T 42 vs 28 s,
      vias 45 vs 40 s, 1 thread). The table above is still an equal-iteration comparison.
    - **Not modelled.** The light cost of a low-fill illuminator, and source smoothness or
      manufacturability beyond the fill floor. The gain depends on `pfr_min=0.2`.
11. **Optimizing on partial gauges games them (Goodhart).** The hand gauges cover a few
    centerlines per clip. `bench/gauges.py` places gauges automatically on any raster target:
    - a break gauge along every printed centerline, trimmed by the line width at the ends;
    - a bridge gauge along every space centerline;
    - a "missing" gauge on compact printed shapes such as vias.
    Centerlines come from a run-length medial axis, row by row and then column by column.
    On the synthetic clips the automatic gauges contain the hand gauges (`test_auto_gauges_recover_the_hand_gauges`).
    `tierb` and `fronts` use them by default.

    D\* (mJ/cm², target 1e-9), with each finding 9 winner re-run at its own setting and
    scored both ways:

    | clip | EPE-only, auto score | stochastic on hand gauges: hand score → **auto score** | stochastic on auto gauges: auto score (hand score) |
    |---|---|---|---|
    | L/S p24 | 51.1 | 42.1 → **181.9** | 49.5 (43.2) |
    | T2T p24 g16 | 63.1 | 26.8 → **89.4** | 43.9 (67.9) |
    | via p32 | 45.2 | 31.8 → **49.6** | 33.9 (33.6) |

    - **The optimizer moved the risk to unmonitored centerlines.** On L/S, the
      hand-optimized mask's worst automatic gauge is a break at log10 P = −2.2. No hand
      gauge sits there. Every hand-gauge result in findings 4, 9 and 10 is therefore an
      optimistic score on a gamed metric.
    - **Optimized on automatic gauges, the stochastic loss still helps:** −3% (L/S),
      −31% (T2T) and −25% (vias) against EPE-only, in a single run each. Finding 12
      checks how robust that is.
12. **Equal-budget fronts on automatic gauges, 3 seeds: the dose gains are real, but MRC
    decides who is manufacturable, and on most clips the stochastic and SMO masks are not.**
    Run `fronts --methods nils,stochastic,smo --seeds 0,1,2 --init-noise 0.5 --mrc-grid 1,10,30`.
    - Before this change, seeds were a no-op because the initialization is deterministic.
      `Knobs.init_noise` adds seeded Gaussian jitter to the level-set initialization.
    - Each run used 5 weights × 3 `w_mrc` × 3 seeds = 45 points per method, at 100 iterations each.
    - `gds_7060_1635` is a 640 nm window of OpenILT's `gcd_45nm.gds` (layer 11). It has one
      break, seven bridge and one missing gauge.

    The best manufacturable D\* (EPE 0, 0 MRC violations) per seed. ✗ means no manufacturable
    point; ᵉ means the winner is the shared EPE-only endpoint (weight 0).

    | clip | NILS | stochastic | SMO (+ stochastic) | lowest D\* at EPE 0, any MRC: NILS / stoch / SMO |
    |---|---|---|---|---|
    | L/S p24 | 78.2, 71.2, 77.1 | ✗, ✗, **43.6** | ✗, ✗, ✗ | 45.7 / 43.0 / 40.0 |
    | T2T p24 g16 | 54.5ᵉ, 49.4ᵉ, 55.7 | 54.5ᵉ, 49.4ᵉ, ✗ | ✗, ✗, ✗ | 47.0 / 41.2 / 38.6 |
    | via p32 | 38.0, 38.3, 53.8 | 38.6ᵉ, 41.3ᵉ, ✗ | **28.5**, ✗, **27.3** | 35.2 / 33.7 / 25.7 |
    | gds_7060_1635 | ✗, 69.5, 66.4 | ✗, ✗, ✗ | ✗, ✗, ✗ | 50.2 / 33.3 / 27.5 |

    - **The dose gain is consistent, but it only shows when MRC is ignored.** Ignoring MRC,
      stochastic beats NILS by 4–34% on every clip and SMO beats it by 13–45%. SMO is
      lowest everywhere. On the real window the stochastic and SMO masks reach D\* 33 and 28,
      against 50 for NILS, about a 2× dose cut.
    - **They miss MRC by a handful of violations.** Outside the two clean wins, the cleanest
      EPE-0 stochastic and SMO points break 1–3 MRC rules on L/S, T2T and vias, and 22 on the
      window. On T2T, raising `w_mrc` from 10 to 30 cuts the count from 17 to 2 at λ 0.1,
      but it never reaches 0. The NILS masks do reach MRC 0, at 1.3–2× the dose.
    - **The init jitter exposes this.** With the deterministic initialization (finding 11),
      the stochastic loss gave manufacturable masks on all three clips. With
      `init_noise=0.5`, 8 of 9 synthetic-clip seeds have no manufacturable point with λ > 0.
      The finding 9 and 10 headlines were single-seed points on a knife edge.
    - **The robust win is SMO on vias:** 27.3–28.5 mJ/cm² manufacturable on 2 of 3 seeds,
      against 38.0–38.3 for the best NILS seeds: −27%. This is the only "winner" in findings
      9 and 10 that survives.
    - **On the real layout, EPE bites as well.** At λ ≥ 0.3, the stochastic masks on the
      window break 5–25 EPE rules. At λ 0.1 they break 0–4. The P_fail gradient probably
      outweighs the EPE term at that scale (one missing and seven bridge gauges), so the
      useful λ range is narrower on real layouts than on the synthetic clips.
    - **The open problem was a manufacturability step that keeps the dose gain.**
      Finding 13 solves it.
13. **A hard MRC projection makes the dose gains manufacturable: SMO −14% to −48% and
    stochastic −6% to −15% against NILS, with a seed spread of at most 0.5 mJ/cm² on the synthetic clips.**
    `mask/mrc_morph.py: mrc_project` applies a hard opening at the width rule, then a hard
    closing at the space rule, both periodic, and repeats until the mask stops changing.
    `Knobs(mrc_project=True)` / `fronts --mrc-project` applies it to the final mask of every
    method, NILS included, so the baseline gets the same help.
    - Protocol: the finding 12 sweep rerun with `--mrc-project` and the same seeds.
      The pre-projection masks reproduce the finding 12 runs (checked on one T2T point:
      D\* 42.34, MRC 2 in both).

    The best manufacturable D\* (mJ/cm², EPE 0 and 0 MRC violations) for seeds 0, 1 and 2:

    | clip | NILS | stochastic | SMO (+ stochastic) | stochastic / SMO vs NILS (mean) |
    |---|---|---|---|---|
    | L/S p24 | 49.7, 46.0, 46.7 | 43.6, 43.8, 43.5 | **40.8, 40.7, 41.0** | −8% / −14% |
    | T2T p24 g16 | 50.3, 49.4, 47.3 | 41.8, 41.7, 41.7 | **39.7, 39.3, 39.3** | −15% / −20% |
    | via p32 | 35.9, 36.2, 36.0 | 33.9, 33.9, 33.9 | **26.2, 26.3, 25.8** | −6% / −28% |
    | gds_7060_1635 | 56.5, 50.3, 55.3 | 34.1, 69.8ᵉ, 35.7 | **26.7, 29.3, 27.6** | −14%ᵉ / −48% |

    ᵉ is the EPE-only endpoint. The window's stochastic mean includes that seed.

    - **It is nearly free when the mask is nearly clean.** All 249 points with at most 30
      raw violations reach MRC 0. EPE gets worse on 3 of them, all on the real window, and
      D\* moves by a median of 0–0.8% per clip (range −3.5% to +8.1%). On the synthetic
      clips, opening and closing only remove slivers a few pixels wide that do not print.
    - **It is not a fix for messy masks.** With more than 30 raw violations, 41 of 291
      points still fail MRC after four rounds. On the real window, 41 of 87 such points lose
      EPE, because the projection removes whole features rather than moving edges. The
      sweep still finds clean winners at `w_mrc` 10–30, so the headline is unaffected. A projection inside the loop was tried later and made that corner worse (finding 16).
    - **The rankings were real, and the knife edge was MRC.** With MRC handled outside the
      gradient, the stochastic and SMO seed spread on the synthetic clips is at most
      0.5 mJ/cm². NILS still varies by up to 3.7, against up to 16 in finding 12. The
      order is SMO < stochastic < NILS on every clip and every seed, except one stochastic
      seed on the window.
    - **Not tried:** a few EPE-only iterations after the projection (the original plan).
      The projection rarely costs EPE on the points that win, so nothing was there to recover.

14. **A stochastic hotspot map of a 9.6 µm block: two thirds of the windows misprint before
    stochastics matter, and focus raises the dose about 1.5× without reordering the map much.**
    `hotspots` tiles a layout with 640 nm windows. The windows step 480 nm, so the gauge
    interiors (each window minus its 16 px seam margin) tile the block with no overlap.
    Each window gets 100 EPE-only ILT iterations with `w_mrc` 10 and the MRC projection.
    The map then reports the window's EPE, its D\* at best focus, and D\*_PW: the larger of
    D\* at best focus and D\* at the 20 nm defocus corner, since each focus must meet the
    yield target on its own. Printing windows are ranked by D\*_PW.
    - Protocol: gcd_45nm, layer 11/0, x 7060–16660 and y 1635–11235 layout nm, at shrink 5.
      That gives lines of 12–16 nm at a pitch of about 26–32 nm, near the High-NA limit.
      Of the 400 windows, 16 have no gauges, which leaves 384. Each window takes 15–22 s on
      one thread, so the block takes about 30 min on 4 cores. The full chip, about 3950
      windows and about 5 h, was not run.

    | windows | count | D\* median (p25–p75) | D\*_PW median (p25–p75) | D\* / D\*_PW unreachable |
    |---|---|---|---|---|
    | print (EPE 0) | 130 | 54 (42–94) | 81 (68–113) | 3 / 7 |
    | misprint (EPE > 0) | 254, of which 83 have EPE ≥ 10 | — | — | — |

    - **Most of this block is a deterministic problem first.**
      - Six sampled misprints keep the same EPE without the projection, so MRC is not the cause.
      - At shrink 4 (larger features), 3 of the 6 print and 3 get worse.
      - So 100 EPE-only iterations cannot print these 2D shapes at this pitch.
      - The map lists misprints separately and gives them no dose.
    - **Stochastic hotspots have a heavy tail.** 25 printing windows need more than twice
      the median D\*_PW, up to 2.7×10⁵ mJ/cm², which is unprintable at a 1e-9 target.
      The worst gauge is a bridge in 83 of the 130 windows, a break in 45, and a missing
      feature in 2.
    - **Focus raises the dose but barely reorders the map.**
      - D\*_PW / D\* has a median of 1.48 (p10 1.01, p90 1.94).
      - The best-focus and process-window rankings have a Spearman correlation of 0.96.
      - They share 18 of their top 20 windows, but only 7 of their top 10.
      - So a best-focus map finds the right neighbourhoods. The order of the very worst windows still needs the focus corner.
    - **Scoring the drawn layout (`--iters 0`, the default) is useless at this shrink:**
      every window had EPE 21–42. The default suits layouts drawn at a printable scale.
    - **Solver bug found along the way.** When the secant step of `dose_to_yield` landed
      within tolerance on the safe side, it returned the far end of the bracket instead of
      the secant point. This hit 34 of the 768 map values and none of the finding 12–13
      runs. It is fixed and has a regression test, and the 27 affected windows were rerun.

15. **Training on the defocus corner lowers the process-window dose for SMO by 4–13% on
    the synthetic clips, but costs 24% on the real window, where it breaks manufacturability.**
    `Knobs(pw_pfail=True)` adds the log P_fail of the 20 nm defocus image to the loss,
    combined with the best-focus term by logsumexp, a smooth max. `fronts --score pw` picks
    each method's best point by D\*_PW. The ±20 nm images are identical to 1e-16 on the
    thin mask, so one corner covers the window until the M3D kernels are fitted.
    - Protocol: the finding 13 sweep (`--mrc-project`, seeds 0–2, `w_mrc` 1/10/30), with
      two more methods, `stochastic_pw` and `smo_pw`, and scored by D\*_PW.

    The mean over seeds of the best manufacturable D\*_PW (mJ/cm², EPE 0, MRC 0):

    | clip | NILS | stochastic | stochastic_pw | SMO | SMO_pw | SMO_pw vs SMO | SMO_pw vs NILS |
    |---|---|---|---|---|---|---|---|
    | L/S p24 | 62.2 | 60.2 | 58.8 | 45.2 | **43.6** | −3.5% | −30% |
    | T2T p24 g16 | 64.8 | 57.3 | 56.6 | 45.8 | **41.6** | −9.3% | −36% |
    | via p32 | 50.8 | 48.1 | 46.4 | 38.8 | **33.9** | −12.7% | −33% |
    | gds_7060_1635 | 88.1 | 73.9 | 74.9 | **51.1** | 63.5 | +24% | −28% |

    - **The focus corner widens the gap to NILS.** NILS loses the most at defocus: its
      D\*_PW / D\* has a median of 1.24–1.57. Against finding 13's best-focus gaps of
      −14% to −28% on the synthetic clips, SMO now leads NILS by 24–29%, and SMO_pw by
      30–36%.
    - **What training on the corner buys is focus insensitivity.** Over the manufacturable
      λ > 0 runs, the median D\*_PW / D\* drops:
      - SMO: 1.11 → 1.04 (L/S), 1.17 → 1.06 (T2T), 1.62 → 1.22 (via);
      - stochastic: 1.38 → 1.23 (L/S), 1.40 → 1.25 (T2T), 1.47 → 1.38 (via).

      For the stochastic loss alone that is worth only 1–4% of D\*_PW. With a learnable
      source it is worth 4–13%, because the source can trade some best-focus contrast for
      depth of focus.
    - **On the real window it backfires.** Only 1 of 36 SMO_pw λ > 0 runs is manufacturable,
      against 7 of 36 for SMO. For seeds 0 and 2, the best SMO_pw point is λ = 0, where the
      corner term has no effect. The failing runs miss on edge placement first: their median
      EPE is 12, and it grows with λ. 17 of the 36 also keep MRC violations after the
      projection. The EPE is there before any projection: on seed 0 at λ 0.3, `w_mrc` 10,
      it is 7 both with and without the projection. So the corner term outpulls fidelity on
      this window. MRC is not the cause, and an in-loop projection does not help
      (finding 16); finding 17 fixes it. Treat the −28% against NILS on that row as luck of the survivors: the
      seed spread is 35–79.
    - **The grid edge hid a little more:** see finding 16.

16. **Two follow-ups to finding 15: a larger λ buys SMO_pw another 4–5%, and an in-loop MRC
    projection makes the real window worse, so it was removed.**
    - **Extended grid.** The protocol is finding 15's, with SMO and SMO_pw only, λ 3/10/30,
      and `w_mrc` 30/100.
      - On L/S, T2T and via, the best SMO_pw D\*_PW (mean over seeds) drops from 43.6, 41.6
        and 33.9 to 41.7, 39.8 and 32.3 mJ/cm², that is −4.3%, −4.3% and −4.7%. All 54
        points are manufacturable.
      - The winners are λ 10 with `w_mrc` 100 on L/S and T2T, and λ 3 with `w_mrc` 100 on
        via. λ 30 never wins.
      - Plain SMO gains nothing (≤ 0.1%): its optimum was inside the old grid.
      - Against NILS, SMO_pw is now −33% (L/S), −39% (T2T) and −36% (via).
      - `w_mrc` 100 is the new grid edge, and the gain is shrinking. The sweep stops here.
    - **In-loop projection, measured and removed.** The tested variant ran the straight-through
      forward pass on the MRC-projected binary mask, so the loss scored the snapped mask while
      the gradient still went to the soft mask. On the real window's SMO_pw λ > 0 grid
      (36 runs), it scored worse on every count than the post-projection:
      - manufacturable runs: 0 against 1;
      - median EPE: 14 against 12;
      - runs with MRC violations left: 23 against 17.

      The likely mechanism: the straight-through gradient keeps feeding pixels that the
      projection erases on every step, so the edges churn instead of settling. Since the
      failures come from EPE (finding 15), not MRC, the next lever there is fidelity, for
      example raising `w_l2` together with λ (finding 17).

17. **Scaling fidelity with λ fixes the real window: SMO_pw goes from +24% to −30% against
    SMO there, and its seeds agree.**
    `fronts --l2-per-lambda c` sets `w_l2 = 1 + c·λ` on the λ sweeps, so pattern fidelity
    grows with the P_fail pull. The default, c = 0, leaves findings 12–16 unchanged.
    - Protocol: the finding 15 sweep on gds_7060_1635: λ 0.1/0.3/1/3, `w_mrc` 1/10/30,
      3 seeds, `--mrc-project`, scored by D\*_PW. The λ = 0 endpoint is shared with finding 15.

    | SMO_pw, λ > 0 (36 runs) | manufacturable | median EPE | best D\*_PW, seeds 0/1/2 | mean |
    |---|---|---|---|---|
    | c = 0 (finding 15) | 1 | 12 | 76.5, 34.8, 79.2 | 63.5 |
    | c = 10 | 4 | 4 | 32.8, 37.9, 33.1 | 34.6 |
    | c = 30 | 7 | 1 | 37.2, 35.3, 31.1 | **34.5** |

    - **It is a fair win.** Plain SMO at c = 30 (11 of 36 manufacturable) moves only from
      51.1 to 49.6 mJ/cm². So on the real window, SMO_pw beats SMO by 30% and NILS by 61%,
      with the same sign as on the synthetic clips. Finding 15's "backfire" was an
      under-weighted fidelity term, not a limit of focus-aware training.
    - **Small λ wins once fidelity holds.** The best points are at λ 0.1–1, and at λ 0.1 with
      `w_mrc` 30, all 3 runs are clean at c = 30 and 2 of 3 at c = 10. With fidelity scaled, a larger λ mainly buys
      MRC violations: stronger fidelity pulls the mask toward the target's sharp corners.
    - **The seeds agree.** The spread of the per-seed best drops from 35–79 to 31–37.
      With the terms balanced, the dominant term no longer leaves the result to the start.
    - **Not measured:** c > 0 on the synthetic clips, where nothing failed to rescue, and on
      NILS, whose sweep has no λ. A plain higher `w_l2` without scaling was not tried either.

18. **On six more real windows, finding 17's mechanism holds, but no single c works
    everywhere.** SMO_pw wins on 3 of the 5 informative windows, plain SMO rescues the
    worst hotspot, and NILS is the only method that prints one window.
    - Protocol: six EPE-0 windows from the finding 14 map, at the p10/p30/p50/p70/p90
      D\*_PW percentiles plus the worst finite one. Seed 0, λ 0/0.1/0.3/1, `w_mrc` 10/30,
      `--mrc-project`, scored by D\*_PW. NILS, SMO and SMO_pw at c = 30, and SMO_pw at
      c = 0. On the three windows SMO_pw lost, SMO_pw was rerun at c = 100.

    Best manufacturable D\*_PW (mJ/cm²):

    | window (map pct.) | NILS | SMO c30 | SMO_pw c0 | SMO_pw c30 | SMO_pw c100 |
    |---|---|---|---|---|---|
    | 16100,4915 (p10, 1 gauge) | 6.3 | 6.3 | 6.4 | 6.3 | — |
    | 7940,2515 (p30) | 59.8 | 38.8 | 79.0 | **25.5** | — |
    | 9860,6355 (p50) | 82.9 | 44.6 | **30.9** | 31.4 | — |
    | 13700,10675 (p70) | 90.9 | 52.2 | 117.5ᵒ | 117.5ᵒ | **31.0** |
    | 9860,10195 (p90) | **679** | 10283ᵒ | 10283ᵒ | 10283ᵒ | none |
    | 8900,7795 (worst) | 72675 | **52.5** | 34866ᵒ | 34866ᵒ | none |

    ᵒ: only the λ = 0 endpoint was manufacturable. "none" means no λ > 0 run was clean, so the
    λ = 0 endpoint applies.

    - **The mechanism generalizes.** On every window, SMO_pw at λ > 0 reaches a D\*_PW of
      23–44 mJ/cm², and what separates a win from a loss is an EPE of 1–3. A larger c always
      lowers that EPE: on p70, the median EPE is 8 at c = 0, 2 at c = 30 and 0 at c = 100.
    - **The right c depends on the window.**
      - c = 30 is enough on p30 (it rescues 1 → 5 of 8 runs).
      - p50 does not need it.
      - p70 needs c = 100 to win: −41% against SMO and −66% against NILS.
      - On the worst hotspot, c = 100 turns the EPE misses into MRC misses (EPE 0 but MRC
        1–6 on all six runs). Fidelity then fights the mask rules, as the probe in finding
        17 predicted.
    - **SMO rescues the worst hotspot.** At c = 30, plain SMO takes it from 72675 (NILS) to
      52.5 mJ/cm². The map's least printable printing window becomes an ordinary one.
    - **One window is beyond SMO here.** On p90, every SMO λ > 0 run, with or without
      focus, keeps EPE ≥ 2 whatever c is, while SMO at λ = 0 prints. So the P_fail-driven
      source change breaks a feature there, and fidelity weight cannot undo it.
    - **Fairness:** SMO_pw had up to three values of c and SMO only one, and each window
      has a single seed. A per-window c, for example raising `w_l2` until EPE reaches 0,
      would replace the hand-picked constant. That was not built.

19. **Per-window automatic fidelity replaces the hand-picked c: one setting matches or
    beats the best hand-tuned c on every window, at about the same cost.**
    `fronts --l2-per-lambda auto` refits each λ > 0 point with c = 0, 10, 30, 100, 300
    (w_l2 = 1 + c·λ) and keeps the first that prints (EPE 0). Rows record `fits` and `w_l2`.
    - Protocol: finding 18's seven windows (plus gds_7060_1635 from finding 17), seed 0,
      λ 0/0.1/0.3/1, `w_mrc` 10/30, `--mrc-project`, scored by D\*_PW. SMO and SMO_pw.

    Best manufacturable D\*_PW (mJ/cm²), auto against finding 18's best hand-picked c:

    | window | NILS | SMO auto | SMO_pw best hand c (f18) | SMO_pw auto | fits / 8 runs |
    |---|---|---|---|---|---|
    | 16100,4915 (p10) | 6.3 | 6.4 | 6.3 | 6.4 | 8 |
    | 7060,1635 (f17) | — | 48.1 | 32.8 (c10, seed 0) | 32.8 | 20 |
    | 7940,2515 (p30) | 59.8 | 38.8 | 25.5 (c30) | **23.6** | 22 |
    | 9860,6355 (p50) | 82.9 | 44.6 | 30.9 (c0) | **30.0** | 15 |
    | 13700,10675 (p70) | 90.9 | 58.8 | 31.0 (c100) | **30.5** | 26 |
    | 9860,10195 (p90) | **679** | none | none | none | 32 |
    | 8900,7795 (worst) | 72675 | **46.3** | none | none | 24 |

    - **No per-window tuning is needed any more.** SMO_pw auto lands 1.5–7% below the best
      hand-picked c on p30/p50/p70, and 60–66% below NILS there. The ladder spends 2.9×
      the fits of a fixed c (23 per 8-run sweep on average); finding 18's 2–3 c values cost 16–24.
    - **It optimizes "prints", not "lowest dose".** The ladder stops at the smallest c that
      prints, which is not always the best c: plain SMO on p70 gets 58.8 against 52.2 at c = 30.
    - **What is left is MRC, which fidelity cannot fix.** On the worst window, all six SMO_pw
      λ > 0 runs reach EPE 0 but keep 2–6 MRC violations after projection; on gds_7060_1635, 3 of 6 runs fail that way.
      A larger c pulls the mask toward the target's corners and makes MRC worse
      (finding 18), so the ladder deliberately gates on EPE only.

20. **The p90 failure is the P_fail term, not the source: a fixed source fails the same
    way, and only fixed-source focus-aware training rescues it (−93% against NILS, 1 of 6 runs).**
    Finding 18 suspected SMO's source change. To test that, the p90 window (9860,10195) was rerun with
    the card's fixed dipole (`stochastic`, `stochastic_pw`) under the same auto ladder.
    - **Fixed source fails too.** `stochastic` at λ > 0: 0 of 6 manufacturable, EPE 1–24,
      even at c = 300. SMO: 0 of 6, EPE 1–25. So the source is not the cause. The P_fail
      gradient moves an edge that fidelity cannot hold, on both sources.
    - **One run survives.** `stochastic_pw` at λ 0.1, `w_mrc` 30, c = 300 prints clean at
      47.5 mJ/cm², against 679 for NILS. The other five keep EPE 6–24.
    - **λ = 0 already separates the sources.** The EPE-only endpoint gives 1016 mJ/cm² on the
      fixed source and 10283 on the learned one: on this window the source SMO learns is worse
      for dose before P_fail enters.
    - Correction to finding 18: its "the P_fail-driven source change breaks a feature" is wrong.
      The P_fail term breaks it on either source.

21. **A rigorous thick-mask reference shows the absorber phase matters more than the fitted
    edge kernels, and it breaks the ±focus symmetry the engine used to assume.**
    `harness/rcwa.py` is an S-matrix RCWA reference for the stack: 60 nm absorber, Ru cap,
    40 Mo/Si pairs, and the chief ray at 5.355° in the y–z plane. It matches Parratt's
    blank and uniform-absorber reflectance to 1e-6 and conserves energy on a lossless grating
    to 1e-9. `anamorph m3d` fits the edge kernels to its near field on ls/t2t/via and scores
    held-out masks by the max |ΔI| of the Abbe image at best focus.
    - **The card's absorber is wrong in phase.** The rigorous absorber reflects |r| = 0.154 at
      −174°, against the card's 0.15 at 0°. The 60 nm film is close to an attenuated phase shifter.

    | image error (max \|ΔI\|) | ls24 | t2t24 | via32 | ls28ʰ | via36ʰ | gds 7060ʰ | gds 9860ʰ |
    |---|---|---|---|---|---|---|---|
    | thin mask, card absorber | 0.066 | 0.154 | 0.151 | 0.076 | 0.159 | 0.232 | 0.226 |
    | thin mask, rigorous absorber | 0.110 | 0.129 | 0.087 | 0.097 | 0.129 | 0.132 | 0.184 |
    | + fitted edge kernels | **0.015** | **0.025** | **0.036** | **0.033** | **0.084** | **0.093** | **0.108** |
    | rigorous \|I(+f) − I(−f)\| | 0.006 | 0.055 | 0.039 | 0.003 | 0.057 | 0.120 | 0.080 |

    ʰ held out of the fit.
    - **The surrogate generalizes, with a gap.** On held-out masks, the kernels cut the image
      error 1.9–2.5× against the card's thin mask and 1.4–2.9× against the rigorous-absorber
      thin mask, to 0.03–0.11. (PR #16's description said 2–4×; this is the corrected range.) The
      train-to-held-out gap is largest on the real windows.
    - **±focus is no longer symmetric.** The thin mask gives |I(+f) − I(−f)| = 0 by construction.
      The rigorous field gives up to 0.12 on the real windows, and the kernels reproduce it
      (0.116 and 0.074). So `focus_corners` now adds the −focus image whenever M3D is attached,
      and D\*_PW takes the worst of the three corners.
    - **Ablation 3, M3D in the loop.** `stochastic_pw`, λ 0/0.1/0.3, `w_mrc` 10, c = 30, seed 0.
      Every mask is evaluated through the fitted M3D. Best manufacturable D\*_PW (mJ/cm²):

    | optimized with | t2t | via | gds_7060_1635 |
    |---|---|---|---|
    | thin mask, card absorber (today's default) | 65.0 | 261.6 | none (EPE 45–61) |
    | thin mask, rigorous absorber | 65.3 | **61.2** | none (EPE 2–8) |
    | thin mask, rigorous absorber + kernels | **38.9** | 687.3 | none (EPE 9–21) |

    - **Get the absorber right first.** With only the rigorous absorber, via D\*_PW drops
      77% and the real window's EPE drops from 45–61 to 2–8. This costs nothing at run time.
    - **Kernels in the loop are not a reliable gain.** They lower t2t by 40% but make via 11×
      worse and the real window's EPE worse (9–21). The evaluator is the same surrogate, so
      the loss is in the optimization, not a model mismatch. Per the measure-first rule, the
      kernels stay an option (`fronts --m3d`) for evaluation, not a default for optimization.
    - **Not measured:** the masks were not re-imaged with RCWA itself. On real windows the
      surrogate still errs by 0.09–0.11 in intensity, and at seed 0 with a fixed c no
      condition prints the real window under M3D. The card's absorber was not changed, so
      findings 1–20 stay thin-mask results.

22. **Smoother mask parameterizations cut shots 19–42% at the same dose; the B-spline is
    the simplest to write, but its via start is imperfect.**
    `MaskParam(kind="bspline")` is a periodic cubic B-spline level set on a stride-4 control
    grid, with 16× fewer variables than pixels and an interpolating start.
    - Protocol: `stochastic`, λ 0/0.3, `w_mrc` 10, `--mrc-project`, seed 0, 100 iterations.
      Shots use the adabox count (finding 24). Vertices are those of the multigon export.
      All 18 runs print with EPE 0 and MRC 0.

    | λ = 0.3 | D\*_PW pixel / level set / B-spline | adabox shots | multigon vertices |
    |---|---|---|---|
    | ls24 | 64.8 / 62.4 / 61.4 | 20 / 4 / 12 | 192 / 56 / 64 |
    | t2t24 | 63.7 / **58.0** / 61.9 | 53 / 48 / **43** | 736 / 476 / **424** |
    | via32 | **47.6** / 48.9 / 53.4 | 166 / 112 / **96** | 1621 / **896** / 1088 |

    - **Dose barely changes, writing cost does.** D\*_PW stays within 12% across the three,
      but B-spline masks need 19% (t2t) to 42% (via) fewer shots than pixel masks.
    - **The B-spline's via start is imperfect.** Stride-4 control points round the drawn vias'
      corners, so the B-spline starts 656 pixels off the target and ends 12% worse on via
      D\*_PW. The level set is the safer default for contact layers.
    - Export: `write_mask(fmt="multigon")` writes the 0.5 contour as curvilinear polygons to
      GDS or OASIS, and `write_spline` writes periodic cubic B-splines as JSON. Both round-trip
      to within 4 (multigon) and 8 (spline) pixels of the mask in the tests.

23. **The neural initializer saves about 70% of the iterations: 30 iterations from its start
    print as often as 100 from the target.**
    `anamorph ninit` trains a 5-layer dilated CNN (`InitNet`, about 26k weights). Its labels
    are the EPE-only ILT masks of 48 GDS windows sampled so they don't overlap the evaluation
    windows. Binary cross-entropy against those labels falls from 0.235 (the identity start)
    to 0.055.
    - Protocol: the seven windows of findings 18–19, `stochastic`, λ 0/0.3, `w_mrc` 10,
      `--mrc-project`, seed 0. 14 runs per arm.

    | start, iterations | manufacturable (of 14) | total L2 (px) |
    |---|---|---|
    | target, 30 | 2 | 12443 |
    | **InitNet, 30** | **8** | **6283** |
    | target, 100 | 9 | 7129 |
    | InitNet, 100 | 9 | 5932 |

    - **The gain is in convergence, not in the end point.** At 100 iterations both starts
      print 9 of 14 runs. The net's masks are closer to target (−17% L2). At λ 0.3, D\*_PW moves
      −6% to +8% per window in both directions; at λ 0 two windows sit above 1000 mJ/cm² from
      either start.
    - **Not measured:** other seeds, and whether 48 windows from one layout generalize to
      another design. This completes ablation 3's learned components: with M3D (finding 21),
      the initializer pays for itself and the kernels do not.

24. **Shot counts are now comparable with OpenILT's code, but OpenILT's published shot
    table is not reproducible from its own shipped masks.** `adabox_shots` is a seeded port of
    adaptive-boxes, the counter OpenILT and LithoBench report. On 14 (mask, seed) pairs, and on
    OpenILT's shipped `MOSAIC_test10.png` for seeds 0–2 (161 / 158 / 169), it matches the original
    run through OpenILT's `ShotCounter` path exactly. With finding 6's protocol
    (`tiera --protocol simpleilt --gradient openilt --shots`), anamorph and OpenILT reproduce the
    same masks, so L2/PVB/EPE equal finding 6's, but the shots come out 21–80% below the README table.
    - **The gap is in the table.** Counting OpenILT's own shipped masks gives the same numbers,
      and no single resolution matches the table. Case 10 gives 161 / 359 / 714 at 512² / 1024² /
      2048² against a published 809. Case 1 gives 393 / 850 / 1768 against 723.
    - So M0's shot counts are comparable with OpenILT's code but not with its README, like L2
      and PVB in finding 6.

25. **Scale-out (M3): distributed tiling is bit-identical; the LLM driver and GPU paths
    are built but unmeasured here.**
    - **Tiling:** `run_tiled` under `torch.distributed` gives rank r windows r, r + world, …
      and reassembles each pass with one `all_reduce`. Across 3 gloo processes the result is
      bit-identical to one process. The NCCL path (`.cuda()` buffers) is untested: there is no GPU here.
    - **CPU throughput** (`anamorph bench`, 4 threads): 52 / 478 / 2162 ms per iteration at
      128² / 256² / 512², and 1327 ms at 256² with the P_fail term. The `--device cuda` path is
      untested.
    - **LLM driver:** `agent/llm.py` has Claude propose a knob setting each round through a
      JSON-schema structured output. `load_knobs` validates every proposal at the same boundary
      as the random baseline, and a rejected proposal goes back to the model with its reason.
      It stops on a wall-clock budget, a token budget or a refusal, and reports USD spend. It
      is mock-tested only, since no API key was available.
    - **Ablations 2 and 4, random side only** (`anamorph search`, t2t, 1 h each). Random search
      found D\*_PW 57.5 mJ/cm² in 56 trials. Without the ground-truth gate it found the same
      point, because 55 of 56 trials passed the gate anyway. t2t is too easy to show reward
      hacking, so ablation 4 needs a harder clip (the p90 window) and the LLM run.

## Milestones (honest status)

| | Scope | Status |
|---|---|---|
| M0 | OpenILT/LithoBench reproduction, deterministic CI | **OpenILT: done against its code, not against its README table** (finding 6). We match OpenILT @dabb97c within 3e-5 on all 10 cases, but the README table is +5.9% / +7.5% off even for OpenILT's own code, so a 5% gate against that table fails for both. **LithoBench CurvMulti: done**, within 0.03% of its published numbers on all 10 cases, and its shipped resist labels match with 0 pixels different (finding 7). Dataset-label parity and MaskOpt are blocked (no download / no public release). Shot counts use a seeded adabox port that matches OpenILT's counter exactly; its published shot table is not reproducible from its own masks (finding 24) |
| M1 | Anamorphic Abbe/SOCS + GRF P_fail + MC validation | **Done** on CPU, including vector, obscuration, the saddlepoint tail and the MC gate |
| M2 | Learned M3D vs rigorous reference; curvilinear MRC; EUV clips v0 | **Done on CPU.** An S-matrix RCWA reference (`harness/rcwa.py`, Parratt-checked) gives fitted M3D kernels that cut held-out image error 1.4–2.9×. In the loop they do not pay for themselves (finding 21) |
| M3 | Multi-GPU full chip, agentic layer, paper | Distributed tiling is bit-identical across 3 gloo ranks; the NCCL path, the LLM driver and the CUDA benchmark are built but **unmeasured** (no GPU or API key here). Paper not written (finding 25) |

Not measured: any GPU or NCCL run, a real LLM search run (ablation 2's LLM side and ablation 4 on a hard clip), and the neural initializer across designs.

## Caveats

- No calibrated EUV resist or stochastic data is public. The resist model is a compact
  blur/threshold with compound-Poisson shot noise, so it says nothing about absolute yield.
- The failure event is a centerline excursion. That is a necessary condition for a
  topological break or bridge, so the reported P_fail is an upper bound on those events,
  and the MC checker counts the same event.
- Cards contain generic, public-literature-style values and no vendor data. Check any
  post-employment IP obligations before adding calibrated models.

License: Apache-2.0. Shared engine/agent conventions: [HARNESS.md](HARNESS.md).
