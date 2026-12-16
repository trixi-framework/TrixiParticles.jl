# Phase 3 follow-up: Adami, direct affine and Marrone pressure reconstruction

**Marrone gives better-supported pressure reconstructions at the dummy layers,
but it does not materially improve the moving free-slip vortex.** With reflected
continuity at 128², peak wall-pressure error is 2.785% with Adami, 2.759% with
direct affine extrapolation and 2.791% with Marrone. Keep Adami as the reference
for this benchmark.

[Layer data](extrapolation/layers.csv) ·
[Frozen force](extrapolation/force.csv) · [Moving runs](extrapolation/moving.csv) ·
[Adjacent orders](extrapolation/orders.csv)

## What is compared

- **Adami:** kernel-weighted pressure average at the dummy location.
- **Direct affine:** the Phase 3 linear fit at the dummy itself, with the
  original safeguards and fallback.
- **Marrone:** the volume-weighted linear moving least-squares fit from
  [PR #1320](https://github.com/trixi-framework/TrixiParticles.jl/pull/1320) at
  `16e4b750a`, evaluated at the mirror point inside the fluid. The
  [pressure-only adapter](marrone_pressure.jl) retains its acceleration term,
  determinant cutoff and Shepard fallback. It uses the Phase 3 provisional
  and final density updates so the pressure reconstruction is the controlled
  variable. This compares the pressure algorithm, not the complete PR on its
  original base or the PR's no-slip velocity treatment.

All three use WCSPH, the same fluid positions and masses, Wendland C6 at
`h/Δx = 2.5`, fluid-only gradient correction, five dummy layers and the same
pressure force. Moving runs use the Phase 3 viscosity, shifting and diffusion
settings. We compare fixed-mass summation, reflected summation and reflected
continuity as separate density treatments.

Frozen runs at 32², 64², 128² and 256² use three inputs:

| Input | Meaning |
| --- | --- |
| `native` | Each variant runs its own density and pressure updates. For fixed-mass summation this includes provisional dummy densities for Shepard normalization. |
| `shared_eos` | Reuse the same fluid densities and EOS pressures from the Adami baseline for all three reconstructions. |
| `exact` | Use those same fluid densities but supply the analytical vortex pressure to every reconstruction. |

In both shared-input controls, wall densities and momentum corrections are
recomputed from the extrapolated pressures. The exact-input force still includes
the fluid pressure gradient discretization and the reconstructed dummy pressure.

## What the mirrored query changes

At 128², the direct affine stencil accepts its fit in the **first layer only**,
uses the Adami average in layers 2–4 and has no support in layer 5 (at the force
cutoff). Marrone accepted the fit at **all 1,280 dummy sites** on the regular
lattice. It also reproduces a compatible affine pressure to roundoff on the
manufactured test. The additional support in the outer layers does not imply
that those layers all contribute directly to the fluid force.

Absolute pressure RMS in the first dummy layer at 128², with shared fluid volumes:

| Pressure supplied | Adami | Direct affine | Marrone |
| --- | ---: | ---: | ---: |
| Exact vortex pressure | 0.001074 | 0.002929 | **0.000972** |
| Shared fixed-sum EOS pressure | **0.060561** | 0.093512 | 0.066033 |
| Shared reflected-sum EOS pressure | **0.002716** | 0.004583 | 0.002970 |

With exact pressure, Marrone's first-layer error falls from 0.01483 at 32² to
0.000244 at 256², nearly second order. With the shared fixed-sum EOS pressures,
it instead falls from 0.10839 to 0.06371 over the same grids. The more supported
interpolation does not correct a biased pressure sample. Even with exact inputs,
Marrone's lower first-layer pressure RMS does not translate to a lower assembled
wall-force error than Adami. With native fixed-mass summation at 256², changing
Adami to Marrone reduces the frozen wall-force error from 148.78% to 143.96%;
changing the density sum reduces it to about 4% with either pressure formula.

## Moving comparison

Peak wall-pressure errors in the 128² vortex through `t=0.1`:

| Density stencil | Adami | Direct affine | Marrone |
| --- | ---: | ---: | ---: |
| Fixed-mass summation | 37.742% | **32.492%** | 37.677% |
| Reflected summation | 15.277% | **13.417%** | 15.122% |
| Reflected continuity | 2.785% | **2.759%** | 2.791% |

With continuity, Marrone and Adami also have virtually identical velocity
time-RMS (0.10250% and 0.10253%) and peak wall-normal errors (0.07081% and
0.07154%). The perturbed 48² run through `t=0.3` shows the same separation by
density: for Marrone the peak wall-pressure error is 9.94% with continuity,
250.72% with fixed-mass summation and 274.50% with reflected summation. The
large relative errors use the decaying analytical pressure norm. The CSV keeps
the whole-fluid pressure drift before gauge correction separately.

All 54 trajectories completed without a sampled wall crossing (minimum
clearance `0.223Δx`). All 54 timestep checks passed on 64² and 128². With
continuity density, Marrone's adjacent whole-fluid velocity RMS orders were
1.27 and 0.87; the moving results do not establish second-order convergence.
The focused comparator tests passed 11/11 assertions.

## Reproduce

Use the [Phase 3 environment](README.md#reproduce). The focused test covers
the ghost coordinates, constant and affine reproduction, rank-deficient and
empty fallback, and reevaluation of the pressure state.

```bash
set -e
export OPENBLAS_NUM_THREADS=1
d=validation/slip_wall_2d/phase3
root=out/extrapolation_reproduce
mkdir -p "$root"
julia --startup-file=no -t1 "$d/compare_extrapolation.jl" "$root/phase3_ghost_layers.csv" frozen all 32 64 128 256
for density in fixed_sum reflected_sum continuity; do
    julia --startup-file=no -t1 "$d/compare_extrapolation.jl" "$root/phase3_ghost_moving_$density.csv" moving "$density" 32 64 128
    julia --startup-file=no -t1 "$d/compare_extrapolation.jl" "$root/phase3_ghost_tight_$density.csv" tight "$density" 64 128
    julia --startup-file=no -t1 "$d/compare_extrapolation.jl" "$root/phase3_ghost_stress_$density.csv" stress "$density" 48
done
python3 "$d/analyze_extrapolation.py" --source "$root" --output "$root/report" --plots
julia --startup-file=no -t1 --check-bounds=yes test/validation/slip_wall_extrapolation.jl
```
