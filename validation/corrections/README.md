# SPH correction validation

## Periodic case: closed

The study covers local operators in 1D, 2D and 3D and three moving-particle problems
in 2D: the Taylor–Green vortex, a [decaying shear wave](../shear_wave_2d/README.md)
and a vortex with a rotating core.
The moving-particle comparisons below use fixed `h/Δx = 2.5` unless otherwise noted.

- **Convergence:** The results do not support a universal first-order rate for WCSPH
  summation density or a requirement for an independent volume estimator. On the
  relaxed Taylor–Green vortex at `192²`, the time-RMS velocity error with Shepard and
  gradient correction was 0.668% with standard Sun, 0.261% with coefficient-free pair
  separation and 0.163% with five projection iterations. The finest-step rates for
  the latter two were both about 0.71.
- **Mechanism:** In the [shear-wave work audit](#at-which-scales-does-pressure-do-transverse-work),
  pressure supplied spurious cross-stream kinetic energy and viscosity dissipated it.
  With standard Sun at `192²`, 76% of the net transverse pressure work came from
  pressure variations within `4Δx` cells. Projection reduced that contribution by 56×.
- **WCSPH summation-density controls:** Use pair separation (`strain_coefficient=:auto`
  in the runner) as the lower-cost, coefficient-free comparison and projected Sun as the Taylor–Green
  accuracy comparison. Their ranking depends on the flow, as the
  [rotating-core test](#transfer-to-a-rotating-core) shows.

See [Taylor–Green and shear-wave results compared](../../docs/src/first_order_accuracy.md#taylorgreen-and-shear-wave-results-compared)
for the matched-resolution errors, the different pressure references and the observed
finest-step convergence rates.

### Reproducing the study

- [Manufactured periodic operators in 1D, 2D and 3D](#periodic-operator-tests)
- [Taylor–Green setup and correction sweep](#moving-particles-2d-taylorgreen-vortex)
- [Fixed-support WCSPH summation and shifting](#wcsph-summation-refinement-at-fixed-support)
- [Standalone shear wave](../shear_wave_2d/README.md) and [transverse-work audit](#what-drives-transverse-kinetic-energy-in-the-shear-wave)
- [Rotating-core transfer test](#transfer-to-a-rotating-core)

## Periodic operator tests

From the repository root, pass the dimension (default: 2):

```bash
julia --project=. validation/corrections/validation_corrections.jl 1
julia --project=. validation/corrections/validation_corrections.jl 2
julia --project=. validation/corrections/validation_corrections.jl 3
```

| Dimension | Particles per axis (`N`) | Output directory |
|:--|:--|:--|
| 1D | 12, 24, 48, 96 | `out/corrections_periodic/1d/` |
| 2D | 12, 24, 48, 96 | `out/corrections_periodic/` |
| 3D | 12, 24, 48 | `out/corrections_periodic/3d/` |

On a regular unit lattice, every particle contributes to the error, including those
whose neighbors lie across a periodic seam. The WCSPH system uses Wendland C6 at
`h = 2Δx`. The analytical field is `f = 2 + sin(2πx)`, adding `0.5 cos(2πy)` in 2D
and 3D and a further `0.25 sin(2πz)` in 3D. The tests compare:

- Raw and Shepard interpolation, and direct and difference gradients of `f`.
- Raw and Shepard summation density and continuity-density reinitialization against
  `ρ = 1000 [1 + 0.1 (f − 2)]`.
- Pressure acceleration against `−∇f/ρ`, and the residual acceleration for constant pressure.

The runner writes `correction_convergence.csv` and `.md`. Errors are relative L₂ norms,
except for constant pressure, where the target is zero and the error is absolute RMS
acceleration. From `N = 24` to `48`, the corrected difference-gradient orders are
1.986 (1D), 1.988 (2D) and 1.988 (3D). These describe local operators at fixed neighbor count.

Run `plot_correction_results.jl` with the same dimension in an environment with CSV,
DataFrames and Plots to create the PNG and offline HTML report. To customize a run:

```julia
using TrixiParticles
trixi_include(@__MODULE__, joinpath(validation_dir(), "corrections", "validation_corrections.jl");
              dimension=3, resolutions=(12, 24), output_directory="out/periodic_manual")
```

## Moving particles: 2D Taylor–Green vortex

The [periodic vortex](../../examples/fluid/taylor_green_vortex_2d.jl) has an analytical
velocity field and energy decay `K(t)/K(0) = exp(−16π²νt)`. Each setup starts on the same
periodic unit square (`N = 16, 32, 64, 128`, `Δx = 1/N`) with `Re = 100`, `c = 10`, Wendland
C6 and Adami viscosity (`ν = 0.01`, regularization `ε = 0.001`). The default start uses a
seeded jitter of a square lattice followed by 400 geometric relaxation steps, independent
of the fluid formulation. Each particle has mass `Δx²[1 + p_exact(x,0)/c²]` on the shared
cloud. This prescription does not force the initial summed density to match the target;
the startup pressure error is recorded. EDAC evolves pressure; WCSPH obtains pressure
from density. All four setups use Sun (2019) shifting for position and momentum.
Use `initial_distribution=:lattice` to reproduce the aligned-lattice startup stress test,
or change `relaxation_seed` in a separate output directory to check layout sensitivity.
The standalone Taylor–Green example also relaxes summation-density particles by default
for both EDAC and WCSPH. Use `particle_layout=:lattice` or `:perturbed` there to select
an explicit startup control. Relaxation is applied before prescribing the initial fields.

With the default **Wendland C6** kernel, all four setups use `smoothing_length = 2.5 * particle_spacing`. Wendland C6 has support
radius `2h = 5Δx`, with 68 other particles strictly inside that radius on the initial lattice.
The physical `h` decreases from `0.15625` to `0.01953125` between `16²` and `128²`.
When overriding `benchmark_kernel` with `trixi_include`, also pass an explicit
`smoothing_length_factor` for that kernel and use a separate `output_directory`.
For example, the quintic spline has radius `3h`, so even the number of neighbors at
the same `h/Δx` differs from Wendland C6. Equal support is a cost control, not an optimum.

In an earlier lattice-start TGV comparison, C6 used its benchmark setting `h/Δx=2.5`.
For each other kernel, the factor was selected on `32²` by time-RMS
relative velocity error, separately for each formulation, then reused on `64²`:

| Kernel | Tested `h/Δx` on `32²` | EDAC continuity: factor → `64²` error | WCSPH summation: factor → `64²` error |
|:--|:--|:--|:--|
| Wendland C2 | 1.25, 1.5, 2, 2.5 | 1.5 → 1.21% | 2.5 → 3.50% |
| Wendland C4 | 1.5, 2, 2.5, 3 | 2 → 0.65% | 3 → 3.12% |
| Wendland C6 | 2.5 (fixed) | 2.5 → 0.40% | 2.5 → 5.24% |
| Schoenberg quintic | 1, 1.25, 1.5, 5/3, 2 | 5/3 → 0.79% | 2 → 4.61% |

These are accuracy comparisons with different neighbor counts; the selected factors
are the best of the tested candidates on the selection grid. To run a specific pair:

```julia
using TrixiParticles
trixi_include(@__MODULE__, joinpath(validation_dir(), "corrections", "validation_tgv_decay.jl");
              benchmark_kernel=WendlandC4Kernel{2}(), smoothing_length_factor=3.0,
              initial_distribution=:lattice,
              formulations=(:wcsph_summation,), output_directory="out/tgv_wcsph_c4")
```

| Setup | Density treatment |
|:--|:--|
| EDAC (summation) | Summation density |
| EDAC (continuity) | Evolve density with the corrected Sun continuity term. Pressure remains a separate EDAC state, with the same pressure diffusion (`α = 0.5`) as in EDAC (summation). There is no additional density diffusion. |
| WCSPH (summation) | Compute EOS pressure from the summed density. |
| WCSPH (continuity) | Evolve density with the full Sun shifting update and Molteni–Colagrossi diffusion (`δ = 0.1`). The shifting term uses density differences to preserve constant density on moving particles. |

Within each setup, compare uncorrected, gradient and mixed kernel–gradient operators.
For summation density, repeat all three with Shepard density normalization. This gives
18 cases per resolution; use the uncorrected case within each setup as its baseline.

In an environment with TrixiParticles, OrdinaryDiffEqLowStorageRK, CSV, DataFrames and Plots:

```bash
julia --threads=4 --project validation/corrections/validation_tgv_decay.jl
julia --project validation/corrections/plot_tgv_decay.jl
```

The top-level figures also read the optional `wcsph_shifts/` comparison in the
same output directory. Its `tgv_decay.csv` and `tgv_timings.csv` use the runner's
columns plus `option` to identify each shifting variant. The plots use a single
Sun baseline alongside local strain, pair separation, TVF and projected Sun.
These panels use the relaxed, seed-1234
Shepard + gradient runs. Their peak and time-RMS errors use the original saved
times for that study. All six displayed options have accuracy histories through `192²`.
The performance panel compares warmed solves at `32²`, `64²` and `192²`
on four threads, relative to standard Sun at the same resolution. There are three
trials per option, except for the isolated five-trial repeat of standard Sun and
Projected Sun (5) at `32²` and `64²` (see below). The main WCSPH summation panel varies **correction**
at fixed Sun (2019) shifting, speed 1 (sound-speed factor 0.1 at `c=10`), with no density
diffusion. The extra WCSPH panel fixes **Shepard density correction and gradient correction**
and varies **shifting**. Its accuracy plots repeat the main panel's standard-Sun curve at
matching resolutions as a reference. Both summation panels use relaxed particles. The
continuity accuracy histories use the original lattice starts and saved times to record
pressure alongside velocity. At `192²`, all 18 correction cases and five additional
shifting variants have three warmed timings; the shifting panel shares the standard Sun
timings from the correction sweep.

Results are written to `out/corrections_periodic/tgv_2d/`:

- `tgv_decay.csv` and `tgv_decay.png`: kinetic energy, mass-weighted relative L₂ velocity
  error and pressure-field error at the current particle positions. Pressure error here is
  `pressure_noise`: the mass-weighted RMS of `p − p_exact` after subtracting its mass-weighted
  mean. It is in pressure units, not percent; uniform offsets are reported separately as
  `pressure_bias` in the CSV, which also records `Σm/ρ`. Default sampling uses at least ten intervals per
  acoustic period `1/(2c)` associated with the analytical pressure mode. Set
  `spectral_modes=4` to record low-wavenumber longitudinal and transverse Fourier amplitudes
  as diagnostics; on the moving particles these are estimates, not an orthogonal split.
- `tgv_summary.csv` and `tgv_error_vs_resolution.png`: final, time-RMS, peak sampled and
  last-acoustic-period mean velocity errors. The figure also shows **time-RMS pressure
  error** using trapezoidal integration of `pressure_noise²` over each history. The summary also includes adjacent observed
  orders for the time-RMS and late mean. The `1/N` reference line represents first order.
- `tgv_timings.csv` and `tgv_performance.png`: on `128²` by default, three timed solves after
  the accuracy solve, reporting median wall time, min–max bars and relative cost when an
  uncorrected run is available. Use `timing_repeats=0` for an accuracy-only sweep.
  Timing includes integration and saving states in memory, and excludes setup, diagnostics and I/O.
  Both CSVs record the formulation, correction, kernel, smoothing-length ratio, shifting and diffusion.

**Interpreting the refinement plot.** The mixed operator reproduces affine fields on
the moving cloud. The momentum equation, however, uses a pair-averaged pressure and
gradients from *both* particles to conserve linear momentum. It need not order the
corrections by the accuracy of their local difference gradients. All methods use the same radial kernel in the geometric
Sun shift, and EDAC transports pressure along that shift.

**Why the relaxed EDAC (summation) velocity curves almost coincide.** A matched `32²`
control at `h/Δx=2.5` gave time-RMS velocity errors of 2.385% (uncorrected) and 1.423%
(gradient correction) on the aligned lattice. Changing only the start to the relaxed
cloud gave 1.034% and 1.015%, respectively. Relaxation mostly improved the uncorrected
trajectory. The six histories are distinct. EDAC evolves pressure separately, so a
Shepard update changes the density weights without directly resetting the pressure
through an EOS. The gradient correction is more visible in the pressure observable:
at `64²` the time-RMS of `pressure_noise` (mass-weighted, mean-removed pressure error)
fell from 0.00746 to 0.00549, while time-RMS velocity error changed from 0.2445%
to 0.2383%. The EDAC continuity panel starts from a lattice; it does not
isolate the effect of switching density calculators.

#### Finest-grid follow-up: sound speed, pressure error, startup and timing

All accuracy controls below use `h/Δx=2.5`, standard Sun shifting at speed 1,
`Re=100`, physical `ν=0.01` and `t_end=0.5`. Whole-run velocity errors are relative
time-RMS percentages; pressure errors are absolute, mass-weighted, mean-removed
time-RMS values. The saved histories, four CSV result tables and `tgv_followup.png`
live in `out/corrections_periodic/tgv_2d/followup/`.

**EDAC sound speed.** Use uncorrected summation, the same relaxed seed, **identical
masses** (initialized at `c=10`) and 401 samples for every run. Varying `c` with
fixed `α=0.5` also changes the EDAC pressure diffusivity `νₚ=α h c/8`. A second
arm uses `α=5/c` to hold `νₚ` at its `c=10` value on each grid:

| Grid | Pressure diffusion | Velocity at `c=10` | `c=20` | `c=40` |
|:--|:--|--:|--:|--:|
| `128²` | fixed α | 0.0909% | 0.0622% | 0.0640% |
| `192²` | fixed α | 0.0812% | 0.0409% | 0.0401% |
| `128²` | fixed νₚ | 0.0909% | 0.0686% | 0.0840% |
| `192²` | fixed νₚ | 0.0812% | 0.0447% | 0.0490% |

At fixed `νₚ`, the `128²→192²` velocity order changes from 0.28 to 1.06 at `c=20`.
The finest-grid pressure error, however, grows from 0.00268 to 0.00445 and 0.01282
as `c` increases. The velocity plateau is sensitive to sound speed; a pure `1/c²`
velocity floor does not explain the sweep. The EDAC curl-free estimate accounts for
`νₚ Δp_exact`: use `ν−νₚ` in the pressure-decay term and retain physical `ν` in the
analytical vortex decay. This estimates one continuum component, not the numerical error.

**WCSPH summation pressure plateau.** On each saved cloud, project the pressure error
onto the constant and all real Fourier modes with `max(|kₓ|,|kᵧ|) ≤ 3` in the particle
mass inner product. The squared norms of the mean-removed fit and residual add to the
full mean-removed variance. With Shepard + gradient (seed 1234), refining `128²→192²`
reduces the fitted component from **0.00661 to 0.00526**, while the residual increases
from **0.01251 to 0.01324**. The total stays near 0.014. Seed 2026 gives the same split
in trend, with 89% of the variance outside the fitted modes at `192²` (86% for seed
1234). Without corrections, the residual alone is 0.04665 at `192²`. This localizes
the plateau outside the low modes; the diagnostic cannot distinguish intermediate
wavelengths from particle-scale noise within the residual.

**Continuity-density transient.** Rerun the uncorrected aligned-lattice controls with
201 samples, then subsample *those same trajectories* at the original 21 times.
Dense sampling gives EDAC velocity errors of **1.263% → 0.527%** and WCSPH errors
of **1.245% → 0.496%** (orders 2.16 and 2.27). Subsampling underestimates the RMS
by 21–26% and misses up to 33% of the sampled peak. Nevertheless the large drop is
real on these grids: the dense EDAC peak falls from 3.33% at `t=0.1575` to 1.23% at
`t=0.135`; WCSPH gives 3.26% and 1.20% at the same times. The early (`t≤0.1`) RMS
stays near 0.14% in both. The strong observed order describes a shrinking transient;
it is not evidence of a generally second-order uncorrected operator.

**Timing anomaly.** Five warmed full solves per setting, on the same four pinned cores
with the benchmark jobs run sequentially, gave Projected Sun (5) medians of **16.84 s**
at `32²` and **132.44 s** at `64²` (ranges 16.80–17.17 and 131.92–132.75 s). Standard
Sun took 4.49 and 34.80 s. The step counts (300 and 600) did not change. The archived
`32²` median of 201.65 s did not reproduce; the updated performance plot uses the
matched repeat. The original measurements are retained in `followup/archived_timings/`.

To reproduce, use the same Julia environment as the decay runner. Run timings alone;
on Linux prefix those commands with `taskset -c 0-3` to pin four available cores.

```bash
runner=validation/corrections/investigate_tgv_refinement.jl
for n in 32 64; do julia -t 4 --project "$runner" timings "$n"; done
for n in 128 192; do
    for study in edac_c10_fixedalpha edac_c20_fixedalpha edac_c20_fixeddiff \
                 edac_c40_fixedalpha edac_c40_fixeddiff wc_pressure wc_pressure_repeat \
                 wc_pressure_nocorrection edac_burst wc_burst; do
        OPENBLAS_NUM_THREADS=1 julia -t 4 --project "$runner" "$study" "$n"
    done
done
julia --project validation/corrections/plot_tgv_followup.jl
```

Uncorrected EDAC at fixed `h/Δx=2` can show a larger error on `64²` than on `32²`:
on deformed neighborhoods the divergence of the exact vortex velocity is not exactly
zero, so it drives spurious pressure evolution.

**WCSPH summation at fixed `h/Δx = 2.5`.** The Shepard density filter normalizes
`ΣmᵦWₐᵦ` by `Σ(mᵦ/ρᵦ_raw)Wₐᵦ`. To test the effect of those inferred volumes, run
`julia --project=. validation/corrections/validate_particle_volumes.jl`. The check
deforms a periodic lattice by two smooth, area-preserving shears, so the exact volume
of each particle's material cell is still `Δx²`. It compares the full WCSPH update
with direct all-pairs sums for a constant and a smooth density field. For the smooth
field the density RMS error from `32² → 64² → 128²` was `5.65e-4 → 3.72e-4 → 3.70e-4`.
Using the known volumes in the same normalization gave `1.99e-4 → 5.11e-5 → 1.29e-5`.
Known volumes are an operator diagnostic, not a general volume estimator for compressible flow.
On the constant-density field, one-pass Shepard gave RMS errors of
`2.86e-4 → 3.21e-4 → 3.60e-4`, while the known-volume result was exact to roundoff.
The independent all-pairs check agreed with the implemented density update within `3e-15`.
The script also applies the incremental periodic shear `x → x + t sin(2πy)` to the
deformed cloud. The exact material density rate is zero. With one-pass Shepard, its
measured RMS was `5.27e-3 → 6.13e-3 → 7.21e-3`. Fitting the masses to improve the
initial density gave rates of `5.38e-3 → 6.47e-3 → 7.46e-3`. The rate error is present
without pressure feedback, time integration or particle shifting. A proposed density
correction should reduce both the static error and this response to shear at fixed `h/Δx`.

In lattice-start fixed-step vortex runs with Shepard and gradient correction, final
velocity errors were `2.49% → 2.44% → 2.32%` on `32² → 64² → 128²`. Feeding the
analytical pressure values into the same force operator at each stage gave
`6.50% → 2.03% → 0.68%`. This isolates a sensitivity to EOS pressure feedback, but it
changes the particle trajectories and does not measure the force's order in isolation.
The apparent plateau only covers those grids: the one-pass error decreases again on finer
grids. The aligned lattice develops a transient near `t ≈ 0.15–0.2`, followed by a
long-lived oscillation in pressure and longitudinal velocity error. The relaxed start
largely suppresses this transient. The earlier `0.025` time sampling picked out similar
phases of the oscillation; use the finer sampling and period-averaged metrics above.

For fixed-support refinement in this benchmark, the better-performing alternative is `ContinuityDensity()`
with `GradientCorrection()`, full Sun shifting, and `DensityDiffusionMolteniColagrossi(delta=0.1)`.
As a diagnostic, one can still compute EOS pressure from a normalized kernel sum by
using `Vᵦ = mᵦ / ρᵦ_continuity` in its denominator. The continuity state is evolved at
each stage and never overwritten by the filtered density. This hybrid gave final velocity
errors `1.046% → 0.342% → 0.107%` on the same three grids; directly applying the EOS to
continuity density gave `0.995% → 0.325% → 0.101%` with one fewer neighbor pass. The
hybrid is a check of the volume hypothesis, not a position-only `SummationDensity()` fix.

A separate periodic, position-only experiment estimated `Vᵦ` by integrating smooth
particle weights that sum to one over the domain, then differentiated the resulting
density-dependent energy to obtain the pressure force. With no density or volume ODE,
and still at `h/Δx=2.5`, the time-RMS velocity errors were `4.28%, 2.36%, 1.04%, 0.81%`
at `32², 64², 128², 160²` (overall order 1.04). Final errors were `2.18%, 1.28%,
0.86%, 0.69%` (overall order 0.72). This gives a route to better accuracy from current
positions and masses, but uses additional spatial quadrature; the energy-derived force
is sensitive to the quadrature mesh and is not exactly momentum conserving.

### WCSPH summation refinement at fixed support

Keep `h/Δx = 2.5` on every grid with Wendland C6, standard Shepard and
`GradientCorrection()`. This fixes the nominal stencil width in particle spacings as
the physical smoothing length decreases. Use the same relaxed start and timestep cap
when comparing regularization settings:

```julia
using TrixiParticles
runner = joinpath(validation_dir(), "corrections", "validation_tgv_decay.jl")
for speed in (0.5, 1.0, 2.0, 3.0)
    trixi_include(@__MODULE__, runner; formulations=(:wcsph_summation,),
                  resolutions=(64, 128, 192),
                  cases=((:shepard_gradient, ShepardKernelCorrection(), GradientCorrection()),),
                  shifting_speed=speed, timing_repeats=0,
                  output_directory=joinpath("out", "tgv_refinement", "shift_$speed"))
end
```

With standard shifting (`shifting_speed=1.0`), the relaxed-start time-RMS velocity error
decreased from 2.034% to 1.277%, 0.838% and 0.670% on `32²`, `64²`, `128²` and `192²`.
The adjacent orders were 0.67, 0.61 and 0.55. Changing the shifting speed scale gave:

| Shifting speed scale | Time-RMS at `64²` | Time-RMS at `128²` | Time-RMS at `192²` | Order on finest step |
|--:|--:|--:|--:|--:|
| 0.5 | 0.947% | 0.594% | 0.486% | 0.50 |
| 1.0 | 1.277% | 0.838% | 0.670% | 0.55 |
| 2.0 | 1.812% | 1.188% | 0.958% | 0.53 |
| 3.0 | 2.232% | 1.473% | 1.190% | 0.53 |

Halving the shift lowered the velocity error but did not improve the observed order.
At `192²` it increased the peak relative kinetic-energy deviation from 0.174% to 0.264%.
The earlier study with a widening stencil showed
sensitivity to neighbor count; it does not establish consistency at fixed `h/Δx`.

For a sound-speed sensitivity check, set `benchmark_sound_speed` while keeping the
shifting speed scale fixed. The runner resolves the shorter acoustic period. At `128²`,
the fixed-support continuity-density control with diffusion gave 0.098% at `c=10`
and 0.072% at `c=20`, both compared with the incompressible reference.

#### Why the rate stays near one half: shifting changes the summed density

With `SummationDensity`, `ρₐ = Σᵦ mᵦ Wₐᵦ` depends only on positions. Particles are advected
with the transport velocity `ṽ = v + δv`, where `δv` is the shifting velocity, so

```math
\frac{d\rho_a}{dt} = \sum_b m_b\,(\tilde v_a - \tilde v_b)\cdot\nabla_a W_{ab}.
```

With `ContinuityDensity`, Sun's consistent continuity terms prevent the shift from
changing the density. A summed density has no such terms, so `δv` compresses it. In the
continuum, `δv ≈ -D ∇ρ/ρ` with `D ∝ v_max h²/Δx`, so the summed density satisfies
`∂ρ/∂t + ∇·(ρv) = ∇·(D∇ρ)`. At `Ma = 0.1` the equation of state keeps `ρ` near its
low-Mach value, so `dρₐ/dt` is small and the discrete divergence of the transport velocity
nearly vanishes. The compressive part of the velocity error is then set by the shift:

```math
\nabla\cdot(v - v_\text{exact}) \approx -\nabla\cdot\delta v,
\qquad P_c(v - v_\text{exact}) \approx -P_c(\delta v),
```

where `P_c` is the curl-free part. For a fixed speed scale, `δv = -v_max g`, with `g` a
dimensionless measure of geometric disorder, so this error decreases only as fast as `g`.
It is not a compressibility error: at `128²`, raising `c` from 10 to 20 increased the
time-RMS error from 0.838% to 1.111%, with divergence correlations of 0.998 and 0.999.

Set `audit_shifting=true` (with `spectral_modes=4`) to record, at each saved state, the
shifting velocity `δv`, the transport-velocity error `e + δv` (with `e = v - v_exact`),
their low-mode parts, the correlation of `e` with `-δv`, and the RMS and correlation of the
divergences of `e` and `δv`. Divergences use the corrected kernel gradient and are scaled
by `h/|v_exact|`. Time-RMS values with the default shift (`v_max = 1`):

| Density | Grid | Velocity error | Particle-scale part | Smooth part (modes ≤ 4) | `|δv|` | Divergence correlation |
|:--|--:|--:|--:|--:|--:|--:|
| Summation | `64²` | 1.277% | 1.190% | 0.464% | 4.55% | 0.995 |
| Summation | `128²` | 0.838% | 0.815% | 0.195% | 2.84% | 0.998 |
| Summation | `192²` | 0.670% | 0.656% | 0.136% | 2.24% | 0.999 |
| Continuity | `64²` | 0.260% | 0.206% | 0.159% | 4.38% | 0.30 |
| Continuity | `128²` | 0.098% | 0.046% | 0.087% | 2.71% | 0.17 |
| Continuity | `192²` | 0.088% | 0.025% | 0.085% | 2.14% | 0.15 |

The two density formulations see nearly the same shifting velocity, but only the summed
density turns it into a velocity error. For summation density, the smooth part converged at
orders 1.25 and 0.89, the particle-scale part at 0.55 and 0.54. In every summation run
listed in this section, the particle-scale error was 0.71–0.79 times the scaled divergence
of `δv`. The vector correlation of `e` with `-δv` was within 20% of `|e|/|δv|`, the value
expected if `e ≈ -P_c(δv)`.

Measured at `64²` and `128²` over speed scales 0.5 to 2, the error behaved approximately
as `√(v_max Δx)`. A shifting speed proportional to `Δx` keeps the shifting relaxation rate
constant in physical time; set `shifting_reference_resolution=N₀` to use
`shifting_speed · N₀/N`. It gave approximately first order at fixed `h/Δx = 2.5`:

| Shifting speed | `64²` | `128²` | `192²` | `256²` | Adjacent orders |
|:--|--:|--:|--:|--:|:--|
| `1` (fixed) | 1.277% | 0.838% | 0.670% | – | 0.61, 0.55 |
| `128/N` | 1.812% | 0.838% | 0.552% | – | 1.11, 1.03 |
| `64/N` | 1.277% | 0.594% | 0.409% | 0.315% | 1.10, 0.92, 0.91 |

For `64/N`, the particle-scale part converged at orders 1.08, 0.99 and 1.00, but the
smooth part changed from 0.187% to 0.158% to 0.139% after `128²`. These are results
for one flow and one seed. Weaker shifting leaves a fixed level of disorder; the summed
density's divergence is not gradient-corrected and has a zeroth-order error under strain
on such a cloud (see the shear test above). Whether this limits the smooth error on finer
grids is untested.

#### Experiment: density-neutral shifting

The [validation-only projection](../general/sun_shifting.jl) wraps standard Sun shifting
to approximate the smallest mass-weighted change of `δv` that leaves the **raw** summed
density unchanged to first order. The projection equations are

```math
\delta v \leftarrow \delta v - M^{-1} R^T \lambda, \qquad R M^{-1} R^T \lambda = R(\delta v),
\qquad R(u)_a = \sum_b m_b\,(u_a - u_b)\cdot\nabla_a W_{ab},
```

solved with `k` Jacobi-preconditioned conjugate-gradient iterations at every update of `δv`.
It only acts on systems with `SummationDensity`. Validation tests check `R` against a finite
difference of the summed density, with and without walls, and the converged projection.
Set `density_neutral_iterations=k` in the Taylor–Green runner (`0` selects standard Sun).

With `k = 5` and the default fixed shifting speed and `c = 10`:

| Shifting | `64²` | `128²` | `192²` | Orders |
|:--|--:|--:|--:|:--|
| Standard, `v_max = 1` | 1.278% | 0.838% | 0.670% | 0.61, 0.55 |
| Density-neutral, `v_max = 1` | 0.509% | 0.217% | 0.163% | 1.23, 0.71 |
| Density-neutral, `v_max = 2` | 0.499% | 0.245% | – | 1.03 |

Doubling the shifting speed had little effect at `64²` and increased the projected
error from 0.217% to 0.245% at `128²`. At `128²` with `v_max = 1`, the projection
removed 95% of the shifting's summed-density rate (time-averaged), the divergence of the
velocity error dropped by a factor of 11, and the particle-scale error fell from 0.815% to
0.134%. The remaining error is mostly smooth and compressive (0.170%), 2.5 times the
compressibility estimate of 0.067% below. Removing the compressive part of the shift also removes its
numerical dissipation: the peak kinetic-energy deviation was 0.51% at `64²` (the viscous
operator's second-order bias, previously masked) and 0.017% at `128²`. Five iterations
cost about 2.4 times a right-hand-side evaluation without the projection, measured at `64²`.

At `192²` the projection still gave 4.1 times less error than standard shifting, but the
order dropped to 0.71. The particle-scale part changed from 0.134% to 0.108%, the smooth
compressive part from 0.170% to 0.120%. The correlation between the divergences of the
velocity error and of `δv` rose from 0.49 to 0.66 to 0.76 at `64²`, `128²` and `192²`:
with a fixed number of conjugate-gradient iterations, a smaller part of the shift's
density change is removed at intermediate wavelengths as `N` grows, since the condition
number of `R M⁻¹ Rᵀ` grows with resolution. Iteration counts that grow with `N`, a relative
tolerance or a better preconditioner are untested. The smooth vortical error at `192²` was
0.021% and the peak energy deviation 0.021%.

Two contributions matter when interpreting small errors at fixed `h/Δx` and `c = 10`:

- **Viscous regularization (fixed).** The Morris and Adami operators used to divide by
  `r² + ε h²`. At fixed `h/Δx`, `εh²/r²` does not decrease with resolution.
  `audit_viscous_operator.jl` imposes the exact velocity on a frozen cloud and compares the
  viscous acceleration with `ν∇²v`. With the additive form, the effective-viscosity bias
  (lattice and relaxed clouds agree) was:

  | `ε` | `32²` | `64²` | `128²` | `192²` |
  |:--|--:|--:|--:|--:|
  | `1e-8` | -2.04% | -0.51% | -0.13% | -0.057% |
  | `0.001` (benchmark) | -2.27% | -0.75% | -0.37% | -0.30% |
  | `0.01` (library default) | -4.32% | -2.81% | -2.44% | -2.37% |

  The physical viscosity models now use `max(r², ε h²)`, which only regularizes pairs closer
  than `√ε h`. The bias is then identical for all three `ε` values, the `1e-8` row above, and
  converges at second order. The previous `ε = 0.001` offset of about -0.24% caused a
  kinetic-energy excess of about 0.2% by `t = 0.5`. On the lattice of the bulk viscous test
  in `test/schemes/fluid/corrected_operators.jl`, a gradient-corrected operator now reproduces
  `ν∇²v` for a quadratic field to roundoff. Artificial viscosity and EDAC pressure diffusion
  keep the additive form; they are numerical terms that vanish under refinement anyway.
- **Finite sound speed.** WCSPH with the linear EOS has `∇·v = -Dp/Dt / (ρ c²)`.
  For this vortex the leading curl-free estimate includes the pressure-decay modes
  `(2,0)` and `(0,2)` and the advective modes `(1,3)` and `(3,1)` (and their reflections);
  its size at `t = 0` is about 0.09% of the RMS velocity. The continuity control's
  smooth longitudinal error at `192²` was 0.066%. Its total error changed only from 0.098%
  to 0.088% between `128²` and `192²`. The runner reports this estimate as
  `compressibility_estimate` (time-RMS of the curl-free `O(Ma²)` correction; acoustic and
  vortical parts of similar size are not included). Setting `sound_speed_exponent=0.5`
  uses `c = benchmark_sound_speed · (N/sound_speed_reference_resolution)^0.5`, so this
  deviation also decreases at first order. It changes the time step and initial density
  with the resolution. For summation density it did not help: with density-neutral
  shifting at `128²`, `c = 14.1` increased the time-RMS error from 0.217% to 0.277%
  (smooth compressive part 0.170% → 0.213%, particle-scale part 0.134% → 0.176%) while the
  compressibility estimate halved. The remaining summation-density error grows with `c`,
  so it is not this floor; keep `c` fixed for summation density.

Some particle rearrangement is unavoidable with a summed density. On an area-preserving
lattice stretched by `s` along one axis, the summed density error is
`S(s) - 1 ≈ 2Ŵ(2π(h/Δx)/s)`, where `Ŵ` is the normalized kernel transform; it is
independent of `Δx`, and one-pass Shepard does not change it on a lattice. For
Wendland C6 at `h/Δx = 2.5`, `audit_stretched_lattice.jl` gives `3.5e-5`, `6.1e-4`,
`6.6e-3` and `4.1e-2` at stretches 1, 1.5, 2 and 2.44, identical at `64²` and `128²`.
The last stretch is the linearized value at the hyperbolic points at `t = 0.15`. At
`c = 10`, a density error of `6.6e-3` is 1.3 times the maximum dynamic pressure. This
explains the lattice-start transient described above.

To reproduce the diagnostics:

```julia
using TrixiParticles
runner = joinpath(validation_dir(), "corrections", "validation_tgv_decay.jl")
case = ((:shepard_gradient, ShepardKernelCorrection(), GradientCorrection()),)
for n in (64, 128, 192)
    trixi_include(@__MODULE__, runner; formulations=(:wcsph_summation,), resolutions=(n,),
                  cases=case, shifting_speed=64 / n, spectral_modes=4, audit_shifting=true,
                  timing_repeats=0, output_directory=joinpath("out", "tgv_shift_audit", "$n"))
end
trixi_include(@__MODULE__, joinpath(validation_dir(), "corrections", "audit_viscous_operator.jl");
              distributions=(:relaxed,), epsilons=(1e-8, 0.001, 0.01))
# Density-neutral shifting, with a fixed and with a resolution-dependent sound speed
for exponent in (0.0, 0.5)
    trixi_include(@__MODULE__, runner; formulations=(:wcsph_summation,),
                  resolutions=(64, 128, 192), cases=case, density_neutral_iterations=5,
                  sound_speed_exponent=exponent, spectral_modes=4, audit_shifting=true,
                  timing_repeats=0,
                  output_directory=joinpath("out", "tgv_density_neutral", "c_exp_$exponent"))
end
```

At `c = 10` and `v_max = 1`, one projection iteration gave 1.020% at `64²`, two gave
0.487% and 0.250% at `64²` and `128²` (order 0.96), and five gave 0.509% and 0.217%
(order 1.23). Whether a better preconditioner reaches the five-iteration accuracy at
lower cost is untested.

#### Decaying shear wave: pressure and the projection target

On the periodic unit square, `u=(A(t)sin(2πy),0)`, `A=exp(−4π²νt)`, `ρ=1` and
`p=0` solve the barotropic viscous equations at *any* sound speed. There is no
advective acceleration or physical pressure gradient. The
[standalone validation](../shear_wave_2d/README.md)
compares standard Sun (speed 1), coefficient-free pair separation, and Sun with five
raw-density projection iterations. An EDAC control uses standard Sun and `α=0.5`.
All start on the same relaxed cloud at each grid and seed, with uniform masses,
one-pass Shepard, gradient correction, Adami viscosity `ν=0.01`, `c=10` and Wendland
C6 at `h/Δx=2.5`. Data are saved at 201 times through `t=0.5`.

Pressure RMS is **absolute, including its mean**, since the prescribed pressure is
zero. The sine amplitude is obtained by mass-weighted least squares on the current
positions. Dividing velocity errors by the exact velocity RMS gives an orthogonal
split into relative amplitude error, cross-stream velocity and the remaining
streamwise error. The velocity remains the physical velocity, not the transport
velocity. All reported refinement metrics are time-RMS unless otherwise stated.

The saved-state audit differentiates both the raw sum `S` and the full Shepard map
`F=S/B`, including the derivative of the inferred neighbor volumes in `B`. Both
rates should be zero for this uniform-density reference. On **the same projected
states**, it evaluates the rates along the original Sun shift and the projected
shift. At `t=0,0.25,0.5` it also varies the projection iteration count on that
frozen cloud, restoring the cached shift afterwards. Independent measurements use
the physical velocity and the exact shear velocity as directions instead. A separate
tracer control evaluates density on the exact area-preserving map
`(X + sin(2πY)(1−A)/(4π²ν), Y)` directly.

```julia
using TrixiParticles
runner = joinpath(validation_dir(), "shear_wave_2d", "validation_shear_wave_2d.jl")
root = joinpath("out", "corrections_periodic", "shear_wave")
trixi_include(Main, runner; output_directory=joinpath(root, "primary"))
trixi_include(Main, runner; resolutions=(128,192), methods=(:sun,:projected),
              relaxation_seed=2026, output_directory=joinpath(root, "repeat"))
trixi_include(Main, runner; resolutions=(64,), methods=(:projected,), dt_scale=0.5,
              output_directory=joinpath(root, "halfstep"))
```

In the plotting environment run
`julia --project validation/shear_wave_2d/plot_shear_wave.jl out/corrections_periodic/shear_wave`
to produce the decay and comparison figures, refinement table and frozen-state rates.

| Formulation and shift | Velocity at `64²` | At `128²` | At `192²` | Finest-step order | Cross-stream at `192²` | Absolute pressure RMS at `192²` |
|:--|--:|--:|--:|--:|--:|--:|
| WCSPH, standard Sun | 0.501% | 0.321% | 0.279% | 0.35 | 0.210% | 0.00917 |
| WCSPH, pair separation | 0.387% | 0.221% | 0.171% | 0.63 | 0.122% | 0.01673 |
| WCSPH, projected Sun (5) | 0.336% | 0.170% | 0.130% | 0.66 | 0.094% | 0.00941 |
| EDAC, standard Sun | 0.0832% | 0.0138% | 0.00569% | 2.19 | 0.00150% | 0.0000738 |

For standard Sun the pressure RMS changed only from 0.00938 to 0.00917 on the finest
step. The imposed shear-mode amplitude was accurate to 0.0026% at `192²`, yet the
cross-stream velocity error was 0.210% and the remaining streamwise error was 0.183%.
All three WCSPH methods had amplitude errors below 0.008% on this grid (too small and
nonmonotone to assign a common order). Projection reduced the spurious velocity while
giving comparable absolute pressure RMS to standard Sun. Pressure magnitude alone
does not determine the velocity error. The repeat seed at `192²` gave 0.270% and 0.126%
velocity errors for standard and projected Sun; halving the projected `64²` timestep
cap changed its error by less than `1e-6` percentage points.

**Does projecting the raw sum leave a large shift-induced Shepard rate?** At `192²`,
the time-RMS raw rate before and after the five-iteration projection was
`0.26647 → 0.00799`, while the full Shepard rate was `0.12967 → 0.00383`. Both fell
by 97%; the repeat seed gave the same result. On the final frozen state, tightening
the raw projection to 400 iterations left 0.25% and 0.21% of the respective unprojected
rates. Thus these tests do not single out the choice of raw versus Shepard projection
as the bottleneck. They do not prove the two operators have the same nullspace.

The audit also distinguishes directions: in the projected `192²` run, the Shepard
rate along the computed physical velocity was 0.0357, versus 0.00383 along the shift
and 0.000174 along the exact shear velocity *on the same clouds*. In contrast, if
the initial particles follow their exact trajectories with no rearrangement, their
final Shepard density RMS error is 0.606%, 0.753% and 0.720% across the three grids
despite exact unit density. This confirms a deformation-dependent density defect
independent of shifting. The work audit below measures how much of the transverse
kinetic energy in the coupled run comes from each force.

#### What drives transverse kinetic energy in the shear wave?

`audit_shear_wave_work.jl` reuses the shear-wave initial condition, problem, integrator
and timestep stops above. At every accepted step it measures the signed power of each
momentum term on the physical transverse velocity:

```math
K_y=\tfrac12\sum_a m_a v_{a,y}^2,\qquad
P_j=\sum_a m_a v_{a,y} a_{a,y}^{(j)},\qquad
K_y(t)-K_y(0)=\int_0^t(P_{\rm pressure}+P_{\rm viscosity}+P_{\rm shift})\,dt.
```

With no external or boundary forces, these three terms comprise the full transverse
momentum RHS. The diagnostic uses the same pressure, viscosity and Sun momentum pair
operators (including the EDAC pressure offset), recomputed with independent caches.
Their sum is compared against the production RHS periodically. It records scalar
powers and energies for every accepted step and integrates the powers on that actual
time grid. The check compares a piecewise-quadratic integral with trapezoids and with
the measured change in `K_y`. The direct shifting work refers to the explicit Sun
momentum term; the indirect effect of shifting on positions, density and pressure
is carried by the pressure force.

```julia
using TrixiParticles
runner = joinpath(validation_dir(), "shear_wave_2d", "audits", "audit_shear_wave_work.jl")
root = joinpath("out", "corrections_periodic", "shear_wave_work")
trixi_include(Main, runner; output_directory=joinpath(root, "primary"))
trixi_include(Main, runner; resolutions=(128,), methods=(:sun,:projected),
              relaxation_seed=2026, output_directory=joinpath(root, "repeat"))
trixi_include(Main, runner; resolutions=(128,), methods=(:projected,), dt_scale=0.5,
              output_directory=joinpath(root, "halfstep"))
```

Run `julia --project validation/shear_wave_2d/audits/plot_shear_work.jl` in the plotting
environment for the signed-work table and figure.

At `192²`, the integrated signed work through `t=0.5`, in units of `10⁻⁶`
(unit total mass), was:

| Method | Pressure | Viscosity | Direct shifting | Measured final `K_y` |
|:--|--:|--:|--:|--:|
| WCSPH, standard Sun | 194.077 | −193.348 | −0.00698 | 0.72244 |
| WCSPH, pair separation | 33.377 | −33.274 | −0.00258 | 0.10072 |
| WCSPH, projected Sun (5) | 6.301 | −6.289 | −0.00000054 | 0.01166 |
| EDAC, standard Sun | 0.005553 | −0.005530 | +0.00000032 | 0.0000234 |

Pressure was the net source and viscosity the net sink at every grid. The explicit
shift momentum term did little integrated work. In WCSPH it is nevertheless the
choice of shift that controls much of the *pressure* work: projection reduced it by
a factor of 31 at `192²`, despite the similar pressure RMS reported above. The
space–time RMS transverse pressure acceleration fell from 0.390 to 0.270, and its
normalized dot product with transverse velocity from 0.733 to 0.072. Consequently
pressure did much less work on the transverse motion. Standard Sun accumulated 45%
of its net pressure work in the last half of the run, compared with 7% for projected
Sun. The standard-Sun error is continually driven, not just left over from startup.

The maximum work-balance discrepancy at any saved step was below 0.4% of peak `K_y`
in all 15 runs. Halving the timestep cap on the projected `128²` case changed its
net pressure work by 0.016% and reduced that closure error from 0.321% to 0.040% of
peak `K_y`. At `128²` the second seed preserved the large reduction in pressure work
(125.8 versus 5.56, in the same `10⁻⁶` units). This is an energy budget along each
trajectory, not an experiment switching off a force; the negligible *direct* shifting
work does not imply that changing shifting would leave the trajectory unchanged.

#### At which scales does pressure do transverse work?

`audit_shear_wave_scales.jl` measures two complementary decompositions on the same
trajectories. On each accepted state let `G` map the effective pressure field `p`
(after EDAC reference subtraction) to transverse acceleration at fixed positions,
densities and correction matrices. The Hu–Adams force is linear in `p` on that
state. With the particle-mass inner product, the same instantaneous power is
`⟨p, G* v_y⟩ₘ = ⟨v_y, G p⟩ₘ`. The first product identifies which *pressure variations*
supply work; the second identifies the scales at which velocity and force do work
together. `G* v_y` is evaluated by accumulating pair contributions using the equal
and opposite pair forces. A test checks the result against an independent pressure
perturbation in the production momentum operator.

For each product, take mass-weighted means on nested square cells in the periodic
unit box. The levels have widths `1`, `1/4`, `8Δx`, `4Δx`, `2Δx` and `Δx`. Differences
of successive cell-mean products give the signed work of each band; the within-`Δx`
covariance completes the decomposition. Cell means are orthogonal projections under
the instantaneous mass metric. These are **cell widths, not sharp Fourier wavelength
cutoffs**. Each origin's band powers sum to the full power; origins are translated
four ways to check sensitivity to cell boundaries. No filtered state is used to
advance the fluid. The decomposition attributes work, not the time derivative of an
energy per band (moving particles also exchange mass between cells).

```julia
using TrixiParticles
runner = joinpath(validation_dir(), "shear_wave_2d", "audits", "audit_shear_wave_scales.jl")
root = joinpath("out", "corrections_periodic", "shear_wave_scales")
trixi_include(Main, runner; output_directory=joinpath(root, "primary"))
trixi_include(Main, runner; resolutions=(128,), methods=(:sun,:projected),
              relaxation_seed=2026, output_directory=joinpath(root, "repeat"))
trixi_include(Main, runner; resolutions=(128,), methods=(:projected,), dt_scale=0.5,
              output_directory=joinpath(root, "halfstep"))
```

Run `julia --project validation/shear_wave_2d/audits/plot_shear_scales.jl` to integrate the
bands over the full run, startup and late windows, compare with the preceding force
audit, and write `band_work.csv`, `band_work_by_origin.csv` and `shear_work_scales.png`.

At `192²`, the sum of the three pressure bands **within `4Δx` cells** (pressure minus
its cell average) accounts for the following work. Absolute values are signed net work
in `10⁻⁶` energy units; percentages are relative to each run's own net pressure work.

| Method | All scales | Within `4Δx` | Share | Share from the velocity–force split |
|:--|--:|--:|--:|--:|
| WCSPH, standard Sun | 194.077 | 148.370 | 76.45% | 76.51% |
| WCSPH, pair separation | 33.377 | 27.607 | 82.71% | 83.24% |
| WCSPH, projected Sun (5) | 6.301 | 2.656 | 42.16% | 42.65% |
| EDAC, standard Sun | 0.005553 | 0.00418 | 75.27% | 75.32% |

Projection reduced this fine-scale pressure work by about **56×** relative to standard
Sun. Most of the latter's work was captured by subdividing `4Δx` cells into `2Δx` cells
(47.3%) and then into `Δx` cells (28.5%); only 0.62% remained within `Δx` cells. The
spatially constant WCSPH pressure offset contributed just 0.04%. For projected Sun,
the within-`4Δx` share changed from 34% during startup (`0–0.1`) to 90% late (`0.25–0.5`),
but its **absolute** late fine-scale work was only 0.405, versus 65.508 for standard Sun.

At `192²`, translating the partitions gave ranges of 76.0–77.1% (standard Sun) and
41.6–42.4% (projected) for the full-run within-`4Δx` pressure share. At `128²` the two
seeds gave 79.3% and 79.4% (standard), and 40.8% and 45.9% (projected). Halving the
projected `128²` timestep cap changed the share by less than 0.02 percentage points.
All 15 runs' summed band works reproduced the corresponding independent work budgets
in each time window. This supports a stencil-scale origin for most of the sustained
standard-Sun pressure work in this problem; it does not identify a unique wavelength
or prove which feature of the neighbor configuration caused the pressure perturbation.

#### Alternative shifts and transport of Shepard density

`shift_model=:strain` and `strain_coefficient=C` select a [validation-only speed
control](../general/local_sun_speed.jl) that replaces Sun's global speed by
`C Δx sqrt(2 D:D)`, where `D` is
the symmetric part of the corrected SPH gradient of the **computed physical velocity**.
The same transport velocity is used in Sun's momentum term. This requires one extra
neighbor pass per stage. For the primary comparison `C=10` is fixed across grids:
the initial vortex has RMS `sqrt(2 D:D) = 2π`, giving an RMS speed scale close to 1 at
`64²`, the starting scale for global `64/N` shifting. A separate sensitivity check uses
`C=1`. Neither method changes the kernel cutoff. `shift_model=:adami` uses the library's
TVF momentum and transport operators, with transport background pressure `ρ₀ c²`
(`transport_pressure_ratio=1`). This pressure does not enter the physical EOS.

For a coefficient-free speed, keep `shift_model=:strain` and set
`strain_coefficient=:auto`. Each particle uses the largest measured absolute rate of
pair separation within the current kernel support. In a locally affine flow this is
the maximum sampled `r_ab |n_abᵀ D n_ab|` (`n_ab` is the pair's unit direction).
The physical velocity differences supply both the rate and the length scale; the
rotating-core runner exposes the identical rule through `methods=(:auto,)`.

`audit_shepard_transport=true` measures the effect of the actual shift `s` on the *full*
Shepard density `F = S/B`, where `S_a = Σ_b m_b W_ab` and `B_a = Σ_b (m_b/S_b) W_ab`.
Writing `Ẇ_ab = (s_a - s_b) ⋅ ∇W_ab`, the derivative on each saved cloud is

```math
\dot S_a=\sum_b m_b\dot W_{ab},\quad
\dot B_a=\sum_b\frac{m_b}{S_b}\left(\dot W_{ab}-W_{ab}\frac{\dot S_b}{S_b}\right),\quad
DF_a[s]=\frac{\dot S_a-F_a\dot B_a}{B_a}.
```

The diagnostic is the mass-weighted RMS of `DF[s] − s⋅∇ρ_target` in density per unit
time, with `ρ_target=1+p_exact/c²`. The derivative is checked against centered finite
differences of an independent all-pairs sum. This is a frozen-time directional derivative,
not the total material density rate. A zero shift would have zero defect, so judge it
alongside velocity accuracy, the actual RMS shift speed, energy decay and spacing.
`tgv_summary.csv` records time-RMS rates and the worst sampled nearest-neighbor spacing
(minimum and first percentile, in units of `Δx`). `worst_p01_stencil_shape` uses
`4det(M)/tr(M)²` for `M=Σ_b W_ab r_ab r_abᵀ`; a collinear stencil scores zero.

For a strength-matched comparison, use `C=3.6`: this was chosen by log-interpolating
the *shift speed*, not the velocity error, between the `C=1` and `C=10` controls to
match TVF at `64²`. The measured time-RMS shift speeds were 0.01786 (strain) and
0.01771 (TVF). The same `C` gave 0.00823 versus 0.00839 at `128²` without retuning.

On the relaxed `128²` layout (seed 1234, `h/Δx=2.5`, `c=10`, `t_end=0.5`):

| Shift | Time-RMS velocity error | Peak energy-ratio deviation | RMS Shepard transport defect | Worst first-percentile spacing / Δx |
|:--|--:|--:|--:|--:|
| Global Sun `64/N` | 0.590% | 0.052% | 0.11474 | 0.677 |
| Strain `C=10` | 0.547% | 0.110% | 0.10665 | 0.717 |
| Strain `C=3.6` | 0.375% | 0.121% | 0.05559 | 0.618 |
| Local pair separation `:auto` | 0.348% | 0.085% | 0.04547 | 0.574 |
| Adami `ρ₀c²` | 0.402% | 0.270% | 0.05459 | 0.513 |
| Sun, 5 projection iterations | 0.217% | 0.017% | 0.01157 | 0.738 |

The strain and TVF runs with matched shift speeds have comparable transport defects
but different velocity errors, energy decay and spacing. A weaker TVF background
pressure (`0.1ρ₀c²`) reduced the defect to 0.04608 yet *increased* the velocity error
to 0.753% and reduced the spacing statistic to 0.361. Projected Sun was best in this
table, despite not targeting the full Shepard derivative. Its sampling target RMS
was 0.000265, so the residual defect was still measurable. A warmed `64²` momentum
RHS check (median of 20 evaluations of the same initial state, four CPU threads)
cost about 1.3× standard Sun for the strain model, 1.1× for TVF and 4.8× for five
projection iterations. These cost ratios are machine-dependent.

The strength-matched strain model gave time-RMS velocity errors of **0.787%, 0.375%,
0.268%** at `64²`, `128²`, `192²` (orders 1.07 and 0.83). TVF gave **1.005%, 0.402%,
0.284%** (1.32 and 0.86), and global `64/N` gave **1.278%, 0.590%, 0.401%**.
The automatic pair-separation scale gave **0.730%, 0.348%, 0.261%** (orders 1.07
and 0.71) on the same grids with seed 1234. It gave comparable velocity errors
without fitting a speed coefficient, with somewhat closer neighbors.
At `192²` the strain model had 0.098% peak energy deviation and first-percentile spacing
of at least `0.613Δx`, versus 0.205% and `0.529Δx` for TVF. Changing the seed to 2026
preserved the ranking at `128²`: 0.366% (strain), 0.388% (TVF) and 0.591% (global).

For this vortex the strain model is a useful cheaper compromise, and projected Sun is
the accuracy baseline for Taylor–Green. `C=3.6` was matched on this flow, and the
finest-step order is below one. The [rotating-core study](#transfer-to-a-rotating-core)
tests the same coefficient on a different flow over two core revolutions.

```julia
using TrixiParticles
runner = joinpath(validation_dir(), "corrections", "validation_tgv_decay.jl")
for (name, settings) in (("global", (; shifting_reference_resolution=64)),
                         ("auto", (; shift_model=:strain, strain_coefficient=:auto)),
                         ("strain", (; shift_model=:strain, strain_coefficient=3.6)),
                         ("strain10", (; shift_model=:strain, strain_coefficient=10.0)),
                         ("tvf", (; shift_model=:adami, transport_pressure_ratio=1.0)),
                         ("projected2", (; density_neutral_iterations=2)),
                         ("projected5", (; density_neutral_iterations=5)))
    trixi_include(@__MODULE__, runner; formulations=(:wcsph_summation,),
                  cases=((:shepard_gradient, ShepardKernelCorrection(), GradientCorrection()),),
                  resolutions=(32, 64, 128, 192), audit_shepard_transport=true, timing_repeats=0,
                  output_directory=joinpath("out", "tgv_transport", name), settings...)
end
```

#### Transfer to a rotating core

`validate_rotating_core.jl` uses a steady inviscid barotropic vortex centered in a
periodic unit square. For `r ≤ 1/8` it rotates rigidly with angular speed `2π`; for
`r ≥ 3/8` it is at rest. In between, the angular speed is `Ω = 2π(1−z)²(1+2z)`, with
`z = (r²−(1/8)²)/((3/8)²−(1/8)²)`. The reference obeys the **same linear EOS** as
WCSPH: `c² log(ρ) = ∫₀ʳ r′ Ω(r′)² dr′` and `p = c²(ρ−1)`, with unit density and
zero pressure at the center. This balances centripetal acceleration at the specified
finite `c=10`. There is no physical or artificial viscosity in this test.

Use the same relaxed cloud, mass prescription, Shepard density and gradient correction
for all four methods. The Taylor–Green settings carry over directly: strain `C=3.6`,
Adami transport pressure `ρ₀c²`, global Sun speed `64/N`, and projected Sun speed 1
with five iterations. All use Wendland C6 at `h/Δx=2.5`. The default run lasts two
core revolutions and samples every `0.005` time units. Velocity errors use physical
velocities at current positions. Core and ring errors are normalized by their respective
reference RMS velocities. The ring spacing is the minimum over samples of the first
percentile of nearest-neighbor distances of particles currently in the ring.

```julia
using TrixiParticles
runner = joinpath(validation_dir(), "corrections", "validate_rotating_core.jl")
trixi_include(@__MODULE__, runner; resolutions=(32, 64, 96), seeds=(1234,), turns=2.0)
trixi_include(@__MODULE__, runner; resolutions=(32, 64, 96), methods=(:auto,),
              output_directory=joinpath("out", "corrections_periodic", "rotating_core_auto"))
trixi_include(@__MODULE__, runner; resolutions=(64,), seeds=(2026,), turns=2.0,
              output_directory=joinpath("out", "corrections_periodic", "rotating_core_repeat"))
```

Results for seed 1234, over two revolutions (velocity column: mass-weighted, time-RMS
relative error; energy column: peak absolute relative deviation from initial kinetic energy):

| Shift | Velocity at `32²` | At `64²` | At `96²` | Energy at `96²` | Ring spacing / Δx at `96²` |
|:--|--:|--:|--:|--:|--:|
| Local strain `C=3.6` | 16.90% | 6.95% | 4.28% | 1.47% | 0.617 |
| Local pair separation `:auto` | 18.59% | 6.90% | 4.06% | 1.75% | 0.591 |
| Global Sun `64/N` | 21.65% | 9.06% | 5.20% | 3.07% | 0.656 |
| Adami TVF | 30.67% | 16.06% | 7.36% | 0.77% | 0.243 |
| Projected Sun, 5 iterations | 20.68% | 10.56% | 8.79% | 1.94% | 0.690 |

For the strain model, the whole-domain time-RMS velocity error decreased from 16.90%
to 6.95% to 4.28% on `32²`, `64²`, `96²` (orders 1.28 and 1.19, seed 1234). At `96²`
the core's shift speed averaged 0.00015 RMS, compared with 0.0229 in the ring. Its
velocity error in the core was 1.37% versus 4.20% in the ring. The error over the
whole domain still grew with time: 3.06% RMS during the first revolution and 5.23%
during the second. Halving the timestep cap (`dt_scale=0.5`) changed the `64²` result
from 6.95% to 6.93%. On a second seed (2026), strain versus TVF gave 7.49% versus
13.99% at `64²` and 4.79% versus 9.61% at `96²`.

The coefficient-free rule and local strain gave comparable velocity accuracy. At `96²`,
the automatic rule achieved this with slightly smaller ring spacing and a slightly
larger energy deviation. Projected Sun maintained the largest ring spacing but no longer led on
velocity accuracy as it did on viscous Taylor–Green. TVF kept the total kinetic
energy closer to its initial value on the finest grid while allowing closer neighbors.
The speed scales were transferred without retuning: they do not imply equal *actual*
shift speeds in a new flow.

The optional `methods=(:no_shift,)` control illustrates why energy and the transport
defect alone are insufficient: at `96²` it had zero shift-induced density error by
construction and only 1.97% peak kinetic-energy deviation, yet the velocity error was
39.57% and the ring-spacing statistic fell to `0.057Δx`.

#### Startup and pressure-force diagnostics

For `:edac_continuity` and `:wcsph_continuity`, set `rate_prepared=true` in
`validation_tgv_decay.jl` to prepare the initial velocity for the Taylor–Green
pressure rate. At the same positions, masses, density and pressure, the runner
adds a curl-free velocity field with divergence `(κ Δp − ∂ₜp − v⋅∇p)/c²`.
It uses the current resolution's `h` and `c`, with `κ=αhc/8` for EDAC and
`κ=δhc` for WCSPH density diffusion. The velocity error is measured against
the original analytical field, including at `t=0`. For example:

```julia
trixi_include(@__MODULE__, joinpath(validation_dir(), "corrections", "validation_tgv_decay.jl");
              formulations=(:edac_continuity, :wcsph_continuity), rate_prepared=true)
```

The relaxed layout does not by itself initialize the *discrete* EOS pressure. To test
how much that matters, set `fit_startup_mass=true` for WCSPH summation. The runner fits
the initial masses to the prescribed Taylor–Green density using the selected raw or
one-pass Shepard sum, with a penalty on changes from the nominal masses. It
preserves total mass and the relaxed coordinates. The fitted masses are held fixed
throughout the run. This is a diagnostic using the prescribed initial pressure field.

Set `audit_pressure_force=true` for WCSPH to record three mass-weighted acceleration
errors in `tgv_decay.csv`, relative to the RMS of the analytical pressure force:

- `force_pressure_value_error`: replace analytical pressure values by numerical ones
  in the same discrete force, keeping positions, density weights and gradients fixed.
- `force_operator_error`: the force using analytical pressure values minus
  `-∇p_exact/ρ_target`, with `ρ_target = 1 + p_exact/c²`.
- `force_total_error`: the norm of the sum of those two error vectors. The two
  contributions can partly cancel. These are pressure-force errors, not errors in the
  entire momentum RHS.

```julia
using TrixiParticles
runner = joinpath(validation_dir(), "corrections", "validation_tgv_decay.jl")
for fit in (false, true), speed in (0.0, 1.0)
    trixi_include(@__MODULE__, runner; formulations=(:wcsph_summation,),
                  resolutions=(64, 128, 192),
                  cases=((:shepard_gradient, ShepardKernelCorrection(), GradientCorrection()),),
                  fit_startup_mass=fit, shifting_speed=speed,
                  audit_pressure_force=true, timing_repeats=0,
                  output_directory=joinpath("out", "tgv_startup", "fit_$(fit)_shift_$speed"))
end
```

With standard shifting, fitting changed individual masses by at most 1.0% and lowered
the initial mean-removed pressure RMS by more than a factor of 50 on `64²` and `128²`.
This was largely a startup improvement:

| Initial masses | Time-RMS velocity error at `64²` | At `128²` | At `192²` | Order on finest step |
|:--|--:|--:|--:|--:|
| Nominal | 1.277% | 0.838% | 0.670% | 0.55 |
| Fitted | 1.257% | 0.830% | 0.664% | 0.55 |

At `t=0.5` on the fitted `128²` state, the pressure-value contribution to acceleration
error was 48.1% and the exact-pressure operator contribution was 2.8%. Both are relative
to the analytical pressure-force RMS at that time. The smaller exact-pressure error
does not show that the force is exact; it identifies where most of the pressure-force
error enters on that state. The fitted start does not prevent those errors from forming
as the particles move.

Disabling shifting did not resolve the problem. With nominal masses, the time-RMS error
was 3.430%, 1.350% and 1.209% on `64²`, `128²` and `192²`. The apparent order of 1.35
on the first step fell to 0.27 on the next. A second relaxation seed (`relaxation_seed=2026`)
gave 1.459% and 1.127% on the two finest grids (order 0.64). Fitting the masses with
shifting disabled gave 3.415% and 1.339% on `64²` and `128²`. This makes the incremental
shear test a more direct target than further tuning startup or shifting strength.

#### Reference-map volume reconstruction

This experimental correction retains the mass sum and estimates only the volumes in
the Shepard denominator. It fits the displacement back to the initial particle positions
using a local polynomial on current neighbors. The estimated volume is
`Δx² / det(∂X/∂x)`, where `X` is the initial position. The fit uses the same `2h`
kernel cutoff as the mass sum. It stops if the moment matrix cannot be factored or the
fitted determinant is nonpositive. This test uses one periodic fluid and unwrapped
coordinates; the reference fit needs particle identities and initial positions.

On the aligned manufactured cloud at `128²`, the cubic fit reduced the static
constant-density RMS error from `3.60e-4` to `1.08e-5` and the shear-rate RMS error
from `7.21e-3` to `2.17e-4`. It also reduced the RMS error on the prescribed compressive
map from `5.36e-4` to `2.64e-4`. The affine and quadratic fits were less accurate than
one-pass Shepard on the aligned shear test through `128²`.

The cubic fit did not survive the coupled Taylor–Green run to `t=0.5`. Starting on the
relaxed cloud, the first invalid stage was near `t=0.276` on `64²` with standard Sun
shifting and `t=0.303` with shifting disabled. The no-shift cubic run also failed on
`128²` (`t≈0.279`), and the no-shift quadratic control failed on `64²` (`t≈0.350`).
Halving the timestep cap on the no-shift cubic `64²` run still gave an invalid stage
at `t≈0.302`. These are failed runs, not measurements of the refinement order.

In the tracer control, particles move under the analytical incompressible velocity
field, independent of the computed pressure. Even there the fit failed on the aligned
`128²` layout near a hyperbolic stagnation point at `t=0.3` and `0.4`. The linearized
exact stretch at that point is about 5.36 at `t=0.3`, comparable to the kernel radius
of `5Δx` in units of the initial spacing. This can leave very few neighbors spanning
the stretched direction. On the relaxed `128²` tracers the fits were valid at the
sampled times, but the RMS density error increased from `2.35e-6` at `t=0.1` to
`1.61e-3` at `t=0.5`, despite the exact density still being one. Halving the tracer
timestep preserved the valid/invalid flags and the relaxed-start errors.

An optional `audit_reference_stiffness.jl` control linearizes the inviscid pressure
response on a zero-pressure rest cloud. The cubic fit had no appreciable growth mode
on the lattice or relaxed cloud at `16²`. When the relaxed cloud was sheared and used
as its own reference, the retained pressure force and the new density response gave
a small positive stiffness eigenvalue. This is a separate rest-state diagnostic;
it does not identify the cause of the nonlinear failures.

```julia
using TrixiParticles
dir = joinpath(validation_dir(), "corrections")
trixi_include(@__MODULE__, joinpath(dir, "validate_reference_volumes.jl");
              replay_tracers=true)
trixi_include(@__MODULE__, joinpath(dir, "validation_tgv_decay.jl");
              formulations=(:wcsph_summation,), resolutions=(64,),
              cases=((:reference_cubic, nothing, GradientCorrection()),),
              reference_fit_order=3, shifting_speed=0.0, timing_repeats=0,
              output_directory=joinpath("out", "tgv_reference_cubic"))
```

The reference fit improves manufactured consistency at fixed support, but the
tracer control shows that it must first be made robust under strain. Matching its
pressure force to its density response is a separate check for the coupled flow.

#### Forward fit and order reduction on the same stencil

Set `reference_fit_direction=:forward` to fit the displacement as a function of the
reference coordinates instead of the current coordinates. The fit still uses only
neighbors inside the current `2h` cutoff. Its estimated volume is
`Δx² det(∂x/∂X)`. Set `reference_fit_adaptive=true` to try lower polynomial degrees
when a fit is ill-conditioned or produces an invalid deformation. If no degree is
valid, use the one-pass Shepard volume `m/ρ_raw` for that particle. The run records
the fractions using a lower degree or the Shepard fallback at each saved time.

There is a geometric limit to what the fit can recover. On a lattice centered at a
particle, the local affine maps `diag(1/6, 6)` and `diag(1/6, 7)` give identical
positions and labels for all neighbors within `5Δx`: only the center row is visible.
Their true density ratios are different (1 and 6/7). Order reduction can keep the
estimate defined, but it cannot recover the missing transverse stretch from that
stencil.

On the prescribed `128²` aligned trajectories, this guard produced finite volumes at
every sampled time. At `t=0.5` the forward fit's density RMS error was 55.2%, versus
41.3% for one-pass Shepard and 1.63% for the guarded inverse fit. At `t=0.3` the
guarded inverse fit used Shepard volumes at 0.44% of centers and had 3.02% RMS error.
On the `128²` relaxed tracers, the corresponding final errors were 0.379%, 12.7% and
0.161%; neither fit needed the fallback at those sampled times. The prescribed
tracers have no pressure feedback, so these density errors are not velocity errors
from a coupled simulation.

The guard did not rescue the cubic inverse fit in the relaxed, coupled `64²` runs.
With and without Sun shifting, the solver could no longer take a timestep at
`t≈0.276` and `t≈0.307`, respectively. The guarded forward fit without shifting reached
`t=0.5`, but its time-RMS velocity error was about 499%, compared with 3.43% for
ordinary Shepard without shifting. Stability and accuracy cannot be inferred from
positivity of the volume estimates. To reproduce these controls, start with the
reference-fit run above and pass `reference_fit_adaptive=true`, setting
`reference_fit_direction` to `:forward` or `:inverse`.
