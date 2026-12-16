# Flow fields and resolution convergence

[Measured adjacent-grid orders (CSV)](figures/adjacent_orders.csv)

The [reproduction commands below](#data-sources-and-reproduction) generate
the PDFs and PNGs in `figures/`, including the combined `accuracy_report.pdf`.

**The translating-cavity force history and the free-surface gravity-wave
crest history show roughly first-order decay.** Other observables behave
differently: the reflected standing-wave phase and no-slip Stokes velocity
errors show nearly second-order decay, while the original WCSPH summation
wall-force error grows on the finest grids.

## Method settings

The combined report starts with a settings guide (`method_settings.pdf`).
Each case lists its shared setup, then the settings that change by method.
The [per-method table](figures/method_settings_and_references.csv) records the
solver, density update, fluid and dummy corrections, kernel, \(h/\Delta x\),
sound speed, viscosity, diffusion, shifting and wall pressure treatment for
all 63 snapshots. Each atlas row also labels its physical boundary condition
and periodicity. **Solid outlines mark the physical walls**, including moving
walls and the plate face. The rigid-body outline uses the nominal radius at
the disk's current center. Dashed green lines estimate free surfaces from
the top fluid particles, and periodic edges are unoutlined.

## 1. Interpolated flow fields and differences

The **20-page atlas** compares speed, one signed velocity component, pressure,
and density deviation. Within each case, the plotted snapshots share their
grid of query points and a color scale per variable. Piecewise-linear
interpolation operates on the current fluid particle positions. Gray regions
mark unsupported points or non-fluid regions; long triangle edges are masked
to avoid spanning gaps. The original points are in `particle_atlas.pdf`. The 3D figures are slices; the
rotated channel's interpolated comparison uses channel-aligned coordinates
for both positions and velocities. Gray dots in FSI panels show solid particles.

Each difference page subtracts the **same selected reference run** from all
four displayed quantities on the overlapping fluid support. The reference is
the smallest measured error within that comparison: snapshot velocity RMS
against the analytical solution for the original vortex and acoustic cases,
archived velocity time-RMS for most other flows, and pressure or crest error
for the hydrostatic/free-surface/elastic cases. For the rigid-body case, which
has no exact field, the finer displayed grid is the reference. The criterion
and reference name are printed above each page. The CSV provides the ranking
scores and difference RMS values. These maps compare runs, and the same
reference need not be the best for every individual variable.

Pressure in closed fluid problems has its mass-weighted mean removed before
interpolation; hydrostatic, free-surface and FSI plots retain the original
gauge. No additional gauge adjustment is made when subtracting the reference.
Density differences are given in percentage points relative to the case's
reference density.

| Atlas pages | Cases and comparisons |
| --- | --- |
| 1–2 | Original Taylor–Green vortex: EDAC and WCSPH, continuity and summation density, gradient correction off/on |
| 3–4 | Reflected-compression vortex: wall and periodic, fixed and increased sound speed |
| 5–6 | Adami, direct affine and Marrone pressure; fixed versus reflected summation, dynamic masses and continuity controls |
| 7–8 | Aligned and oblique channel in 2D and 3D |
| 9–12 | Rotating disk, shear-free annulus, ellipse and sphere; ordinary, reflected, and curvature/geometry controls |
| 13–14 | Standing acoustic mode and translating cavity; ordinary and reflected walls for EDAC and WCSPH |
| 15–16 | Planar Stokes decay and annular Couette; Adami, reflected no-slip images and zero wall viscosity |
| 17–20 | Hydrostatic free surface, gravity-wave crest, rigid disk and elastic plate |

The acoustic snapshots are taken away from pressure and velocity nodes so
both fields are visible. Snapshot times are specified on the figures. The
convergence plots use the study's common integration horizons and sampled
error statistics, rather than estimating order from the atlas images.

## 2. First-order guides and measured resolution behavior

The resolution PDF has **54 panels on 13 pages**. Its gray dashed lines are
first-order references, \(E \propto \Delta x\), anchored to a measured point
for orientation. For adjacent resolutions the reported slope is

\[
p = \frac{\log(E_{\mathrm{coarse}}/E_{\mathrm{fine}})}
         {\log(\Delta x_{\mathrm{coarse}}/\Delta x_{\mathrm{fine}})}.
\]

The number in each legend is the finest **adjacent** slope. The CSV includes
all 464 intervals, including negative slopes. Errors below `1e-12` are
omitted from the log curves and order calculation. The grid label is \(N\);
the horizontal spacing is proportional to \(1/N\), except for the plate,
where it is proportional to \(1/(N-1)\). Figures keep the archived error norms,
sampled peaks or time-RMS definitions. See the phase reports for timestep
checks and for fitted rates where the adjacent slopes agree.

| Case and measured quantity | Method | Two consecutive orders | Reading |
| --- | --- | ---: | --- |
| Translating cavity, relative wall-force history | EDAC or WCSPH, reflected | **1.03, 0.99** | Near first order |
| Gravity wave, crest history | EDAC, corrected | **0.97, 1.04** | Near first order |
| Gravity wave, crest history | WCSPH, corrected | 0.90, 0.92 | Close to first order |
| Elastic plate, initial hydrostatic load | WCSPH, mixed correction | 0.98, 0.97 | Near first order for the initial load |
| Elastic plate, initial hydrostatic load | EDAC, mixed correction | 0.40, 0.28 | Slower than first order |
| Standing acoustic wave, phase error | EDAC or WCSPH, reflected | **2.00, 2.00** | Near second order |
| Planar Stokes decay, velocity time-RMS | EDAC or WCSPH, no-slip images | **1.99, 1.99** | Near second order |
| Oblique 3D vortex, peak wall pressure | EDAC, geometry-driven reflection | 1.99, 1.92 | Near second order on the tested grids |
| Planar vortex, frozen wall-force error | Original corrected WCSPH summation | −1.05, −1.06 | Error grows with refinement |
| Rigid disk, peak torque imbalance | EDAC with rigid coupling | −0.45, −0.62 | Torque imbalance grows |

The short-time matched Mach path improves the last velocity slope to
**2.03 for EDAC** and **2.24 for WCSPH**, but the previous slopes are higher
than those. They do not support one resolved order across the full path.
Likewise, neither a small velocity error nor exact linear force balance proves
the numerical wall torque is accurate. The Couette panels compare the
strain-derived torque and the wall-pair torque directly.

## Data sources and reproduction

Resolution figures read the [original matrix](../study_results/README.md),
[Phase 2 planar operators](../phase2/README.md),
[Phase 3 reconstruction and extrapolation](../phase3/README.md),
[Phase 4 Mach paths](../phase4/README.md),
[Phase 5 geometries](../phase5/README.md) and
[Phase 6 loads and free-surface cases](../phase6/README.md).
The field snapshots rerun representative configurations using the same solver
checkout. Their CSVs contain the displayed particle coordinates and variables.

Use the Julia validation environment, including `JSON` for the elastic plate.
The free-surface and plate setups are in this checkout:

```bash
set -e
export OPENBLAS_NUM_THREADS=1
d=validation/slip_wall_2d/accuracy_report
root=out/accuracy_snapshots_reproduce
for group in edac wcsph reconstruction geometry mesh acoustics loads; do
    julia --startup-file=no -t1 "$d/snapshots.jl" "$root" "$group"
done
julia --startup-file=no -t1 "$d/reference_snapshots.jl" "$root"
python3 "$d/plot_report.py" "$root"
```

Use a fresh snapshot directory. Python plotting requires NumPy, SciPy and Matplotlib.
