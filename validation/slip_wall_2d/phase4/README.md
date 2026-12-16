# Phase 4 — What limits coupled free-slip convergence?

**Fixed sound speed limits the velocity accuracy even with fully periodic
boundaries.** Increasing `c` while matching diffusion and the Sun shift scale
reduces the error substantially. Peak pressure still converges more slowly
with walls than in the periodic reference.

[Outcomes and coefficients](results/outcomes.csv) ·
[Metrics](results/metrics.csv) · [Adjacent orders](results/orders.csv) ·
[Accepted fits](results/fits.csv) · [Control comparisons](results/budget.csv) ·
[Manufactured probes](results/operators.csv) · [Histories](results/histories.csv)

This study extends the [planar reflected-compression results](../phase2/README.md)
using the reference chosen in [Phase 3](../phase3/README.md): continuity density,
reflected viscosity and compression at stationary walls, fluid-only gradient
correction, and Adami pressure extrapolation. Each fully periodic run is a
companion control with virtual wall bands at the same locations.

## Mach and spatial refinement

The main comparison uses grid sizes 32², 64² and 128² through `t=0.1`. A separate
short-time comparison through `t=0.01` uses all four grids through 256². Within
each comparison all resolutions sample the same 11 times. The shorter horizon
is used for the finest moving runs because the smaller kernel and faster sound
speed together make the acoustic timestep scale like `Δx²`. It describes the
early transient; the two horizons are never combined in a convergence fit.

| Variant | Sound speed | Diffusivity at the same grid | Sun shift velocity scale |
| --- | --- | --- | --- |
| `fixed` | 10 | Reference | Reference |
| `standard` | 10, 20, 40, 80 | Keep `α=0.5` or `δ=0.1`; diffusivity grows by `c/10` relative to the reference | Scales with `c` |
| `matched` | 10, 20, 40, 80 | Multiply `α` or `δ` by `10/c` | Scales with `c` |
| `matched_shift` | 10, 20, 40, 80 | Multiply `α` or `δ` by `10/c` | Multiply the Sun sound-speed factor by `10/c` |

At a given resolution all four paths start on the same coordinates. WCSPH
initializes the linear Cole EOS with `ρ=1+p/c²` and `m=ρΔx²`. The equations for
the physical diffusion coefficients are `D_EDAC=αhc/8` and `D_WCSPH=δhc`.
The step cap is `min(h/[4(c+1)], h²/(8ν))` with `ν=0.01`. The `matched_shift`
path additionally holds the reference velocity of integrated Sun shifting
fixed (the default uses `0.1c`). This is necessary to distinguish a change in
sound speed from a change in the amount of particle regularization. On 32²
the matched settings coincide with the baseline, so a single run is shared.

## Operator and particle-layout controls

- `phase1`: retain reflected viscosity but use the stationary-dummy compression
  stencil. `exact_viscosity`: replace discrete viscosity with the analytical
  vortex acceleration evaluated at the current position and time.
- `reduced` and `no_diffusion`: half or zero pressure/density diffusion.
  `antuono` replaces Molteni–Colagrossi with Antuono at the same WCSPH `δ`.
- `no_shift`, `taper`: disable shifting or taper the normal shift at the wall,
  including the correction to the transported fields.
- `growing`: use `h/Δx=2.5(N/32)^(1/4)`, with layers and search padding resized.
  `growing_matched` also raises `c`, matching diffusivity to the growing-support
  run at fixed `c`. Changing support changes both kernel smoothing and the
  physical diffusivity at standard coefficients. The production neighbor
  count (including self) is measured in the fluid away from the wall band.
- The matched disorder checks use the same uniform perturbations bounded by
  `±0.1Δx` for seeds 1234, 5678 and 9012. The main sensitivity controls run on
  32²–128²; the paired jitter comparisons use 64² and 128². The taper jitter
  control runs at 64².
- Frozen manufactured probes measure divergence/compression, pure viscosity,
  numerical diffusion and pressure force. The pressure force is compared to
  `−∇p/ρ₀` and the compressible alternative `−∇p/ρ(x)` for WCSPH. These
  probes isolate operators; an error ratio in the moving simulation is a
  sensitivity, not an additive fraction of the coupled error.

## Measurements and artifacts

Use the analytical fields at current particle positions, with mass weights and
a single fluid pressure offset per snapshot. Use the regional vector speed
norm for normal and tangential error. Report the wall support band, its
complement, fixed strip `d<1/8`, fixed core `d≥3/8`, and whole fluid. Histories
record counts, masses, sample times and clearance. Plots give velocity time-RMS
and sampled peak wall pressure on the Mach paths, and error ratios for the
other controls.

The two finest grids of each main path have independent runs with half the
step cap and 10× tighter tolerances. The analysis checks step counts and the
5%-of-error and 10%-of-spatial-change limits from the
[development plan](../development_plan.md#measurement-and-decision-rules).
Signed adjacent orders are retained in both `Δx` and `h`. Fits require
positive adjacent orders agreeing to within 0.3 and a passing time check.
The supplemental controls without a tighter solve retain interval slopes with
an unchecked time flag. Failed and pending cases remain in the outcome ledger.

## Results

### Raising sound speed reduces bulk velocity error

Each pair below compares `c=10` with the increasing-`c` run at matched physical
diffusion and Sun shift scale. Errors are whole-fluid velocity time-RMS.

| Horizon and grid | EDAC, wall | EDAC, periodic | WCSPH, wall | WCSPH, periodic |
| --- | ---: | ---: | ---: | ---: |
| `t=0.1`, 128², `c=10 → 40` | 0.09283% → **0.01639%** | 0.09073% → **0.00958%** | 0.10253% → **0.01614%** | 0.10154% → **0.00942%** |
| `t=0.01`, 256², `c=10 → 80` | 0.05452% → **0.00167%** | 0.05454% → **0.00160%** | 0.05448% → **0.00163%** | 0.05449% → **0.00157%** |

On the short-time path, the fixed-`c` velocity rates on the last doubling
are 0.02 (EDAC) and 0.11 (WCSPH) with walls and nearly identical in the
periodic controls. With both coefficients matched, the last wall rates rise
to 2.03 and 2.24, respectively. Their preceding rates, 2.91 and 3.05, are
too different to justify a single fitted order. The trend shows why spatial
refinement at fixed artificial sound speed is insufficient for this
incompressible reference. The shorter horizon also separates this result from
any claims about a full vortex decay at 256².

The change incurs more acoustic steps: at 256² through `t=0.01`, the baseline
used 50 steps and the matched `c=80` run used 344 per solver. At equal elevated
`c` and diffusivity, matching the shift had little effect on whole-flow
velocity in this short run. At 128² through `t=0.1` it improved the periodic
velocity RMS by about 19–20% relative to the elevated-`c` run with default
shift, so holding it fixed matters for attribution.

### Pressure remains more sensitive to walls

With both coefficients matched, the *periodic* peak pressure in the virtual
wall band has resolved fitted orders of **1.97 (EDAC)** and **1.96 (WCSPH)**
over 32²–128² through `t=0.1`. The true-wall peak errors at 128² are 2.45%
and 1.90%, respectively, compared with 1.19% and 1.24% in periodic geometry.
The true-wall slopes change from 1.94 to 1.02 (EDAC) and 2.08 to 1.26
(WCSPH), failing the slope-agreement check. Through `t=0.01` at 256², the
true-wall peak errors are 0.672% and 0.556%, versus 0.419% and 0.415% in the
periodic controls. This motivates targeting wall pressure accuracy next.

The numerical probes show why the remaining wall error should not be attributed
to one term from the flow norms alone. At 256², corrected compression and
viscosity errors are about 0.0323% in the wall band. With standard diffusion
the corresponding relative diffusion errors are still 7.31% (EDAC) and
10.88% (WCSPH) at `c=10`, even though the absolute coefficient decreases with
`h`. Increasing `c` also reduces the WCSPH frozen wall-force error from 4.12%
to 0.552% at 256², including when evaluated against `−∇p/ρ(x)` rather than
the incompressible force. The corresponding EDAC force remains at 0.545%.

### Supplemental controls

- Keeping the standard dimensionless diffusion coefficients while raising `c`
  gives 0.00381% (EDAC) and 0.00623% (WCSPH) velocity RMS at 256² with walls
  through `t=0.01`, versus 0.00174% and 0.00170% with matched physical
  diffusion and the same default shift. At 128² through `t=0.1`, however,
  the stronger EDAC diffusion gives a lower wall-pressure peak (1.99% vs.
  2.48%). Prefer matched coefficients for the convergence comparison rather
  than interpreting these as universal optimum settings.
- At 128² and fixed `c`, half-strength WCSPH diffusion improves velocity RMS
  and peak wall pressure by about 10% and 13%; disabling diffusion raises
  wall pressure by 24% (WCSPH) and 43% (EDAC). The standard and Antuono
  WCSPH coefficients are nominally equal; Antuono raises peak wall pressure
  by 13% in this case.
- The real-fluid core neighbor counts are 69, 109 and 149 on the growing
  support path at 32², 64² and 128². The frozen corrected wall viscosity still
  converges at order 2 in `h` (about 1.5 in `Δx`). At 128² and fixed `c`, wider
  support raises wall-run velocity RMS by 9% (EDAC) and 27% (WCSPH) on the
  regular lattice. It reduces the *additional* velocity error from jitter to
  1–2%, versus about 6% at fixed support. The high-`c` improvement survives
  all three perturbation seeds. Tapering the shift increases the fixed-strip
  normal error by 9–20% on the perturbed 64² layouts.
- The Phase 1 compression stencil and the analytical-viscosity substitution
  both increase the 128² velocity RMS relative to the Phase 2 wall reference.
  The analytical substitution measures the response to a prescribed forcing,
  which lacks the smoothing of perturbations provided by the discrete operator;
  it does not bound the best achievable viscous discretization.

All **280 moving cases** and **340 frozen regional probes** completed. The
minimum sampled wall clearance was `0.245Δx`, with no rejected integration
steps. **1,839 of 1,920** metric/interval time checks passed, including all
480 on the fully matched path. The other 81 are marked unresolved (all on
the long-horizon paths with a sound-speed-scaled shift); their rates are not
used to claim convergence. The 20 matched-configuration tests and 29 existing
planar-wall assertions passed.

**Decision for Phase 5:** retain the Phase 2 wall treatment and use the fully
matched Mach path alongside the fixed-`c` reference. Measure wall-pressure and
normal-velocity errors separately in the rotated-channel and acoustic-wave
controls, so geometry error can be distinguished from the remaining planar-wall
error.

## Reproduce

With the [validation environment](../README.md#run-the-order-and-cost-study)
and the local checkout developed, select a fresh output directory and size each
campaign's `--jobs × --threads` to the available CPUs:

```bash
set -e
d=validation/slip_wall_2d/phase4
root=out/phase4_reproduce
export JULIA_PROJECT=/path/to/validation-env
for group in core fine controls fixed_shift; do
    python3 "$d/campaign.py" "$root" "$group" --jobs 4 --threads 2
done
OPENBLAS_NUM_THREADS=1 julia --startup-file=no -t1 "$d/probes.jl" "$root/operators.csv"
python3 "$d/analyze.py" "$root" --output "$root/report" --plots --require-complete
julia --startup-file=no -t1 --check-bounds=yes test/validation/slip_wall_phase4.jl
```

Each planned row is independent. A thread count of one selects `SerialBackend()`;
larger counts select `ThreadsStaticBackend()`. Integration times are diagnostic,
not an equal-accuracy performance ranking. The optional `full_fine` group
extends the three diffusion/sound-speed paths (`fixed`, `matched`, `standard`)
to 256² at `t=0.1`. To extend `matched_shift` to that horizon as well, use the
individual `run.jl` entry point. PDF rendering requires Matplotlib.
