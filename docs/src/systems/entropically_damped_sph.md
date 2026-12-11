# [Entropically Damped Artificial Compressibility (EDAC) for SPH](@id edac)

As opposed to the [weakly compressible SPH scheme](weakly_compressible_sph.md), which uses an equation of state,
this scheme uses a pressure evolution equation to calculate the pressure
```math
\frac{\mathrm{d} p_a}{\mathrm{d}t} =  - \rho_a c_s^2 (\nabla \cdot v)_a + \nu_{\mathrm{EDAC}} (\nabla^2 p)_a,
```
which is derived by [Clausen (2013)](@cite Clausen2013). This equation is similar to the continuity equation (first term, see
[`ContinuityDensity`](@ref)), but also contains a pressure damping term (second term, similar to density diffusion,
see [`AbstractDensityDiffusion`](@ref TrixiParticles.AbstractDensityDiffusion)),
which reduces acoustic pressure waves through an entropy-generation mechanism.

## Pressure rate in the published EDAC-SPH scheme

In [Ramachandran and Puri (2019)](@cite Ramachandran2019), this is a derivative along
the **physical** velocity ``v``. Section 3.1 discretizes it and moves the particles at
``v`` (Eqs. (10) and (11) in the [authors' manuscript](https://arxiv.org/abs/1612.05901)).
Their internal-flow [TVF](@ref transport_velocity_formulation) variant in Section 3.2
uses the same pressure equation. The following two terms are the baseline to which
we add [transport for an integrated Sun shift](@ref edac_sun_transport).

The first term also appears in classical artificial-compressibility methods. It follows
from a linear artificial equation of state ([`StateEquationCole`](@ref) with `exponent=1`)
and is discretized as
```math
\left.- \rho c_s^2 \nabla \cdot v \right|_a
\approx \sum_{b} m_b \frac{\rho_a}{\rho_b} c_s^2 v_{ab} \cdot \nabla_{r_a} W(\Vert r_a - r_b \Vert, h),
```
where ``\rho_a``, ``\rho_b``,  ``r_a``, ``r_b``, denote the density and coordinates of particles ``a`` and ``b`` respectively, ``c_s``
is the speed of sound and ``v_{ab} = v_a - v_b`` is the difference in the velocity.

The second term smooths the pressure through the introduction of entropy and is discretized as
```math
\left.\nu_{\mathrm{EDAC}} \nabla^2 p \right|_a
\approx \sum_b \frac{V_a^2 + V_b^2}{m_a}\,
\tilde{\eta}_{ab}\,
\frac{p_{ab}}{\Vert r_{ab} \Vert^2 + 0.01 h_{ab}^2}\,
\nabla_{r_a} W(\Vert r_a - r_b \Vert, h) \cdot r_{ab},
```
where ``p_{ab}= p_a - p_b``,
``r_{ab} = r_a - r_b``, and ``h_{ab} = \frac{1}{2}(h_a + h_b)``.
If a gradient correction is selected, the code uses the corrected gradient ``G_{ab}`` in place
of the radial kernel gradient in both terms. For the volume factors in the damping
term, Eq. (7) of Ramachandran and Puri uses
``V_a=1/\sum_b W_{ab}``. TrixiParticles.jl uses ``V_a=m_a/\rho_a`` throughout, so
the volumes come from the selected [density calculator](@ref density_calculator).
For equal particle masses and uncorrected summation density, ``\rho_a=m_a\sum_b W_{ab}``
and the two choices coincide. For unequal masses or independently evolved density
they need not coincide; the damping stencil then has different weights.

The dynamic EDAC viscosity for particle ``a`` is
```math
\eta_a = \rho_a \nu_{\mathrm{EDAC}},
```
with
```math
\nu_{\mathrm{EDAC}} = \frac{\alpha h c_s}{8},
```
and the harmonic mean
```math
\tilde{\eta}_{ab} = \frac{2 \eta_a \eta_b}{\eta_a + \eta_b}.
```
The harmonic mean and the choice of numerical ``\nu_{\rm EDAC}`` are Eqs. (9) and (18)
of Ramachandran and Puri, respectively; they recommend ``\alpha=0.5`` for the cases
tested. The implementation uses the evaluating system's ``\nu_{\rm EDAC}`` at both
ends of the pair. For positive densities and a common ``\nu_{\rm EDAC}>0``, cancellation
of one factor of ``\nu_{\rm EDAC}`` gives
```math
\tilde\eta_{ab}=\nu_{\rm EDAC}\frac{2\rho_a\rho_b}{\rho_a+\rho_b}.
```
The implementation scales the density mean by the smaller density to avoid forming
``\rho_a\rho_b``. This is not a harmonic average of two independently specified
kinematic diffusivities. In TrixiParticles.jl, `alpha=0` skips pressure diffusion.
In contrast, the run labeled ``\alpha=0`` in Fig. 15 of Ramachandran and Puri uses the
**physical kinematic viscosity** in the pressure equation. With a decreasing radial kernel,
``G_{ab}=\nabla_a W_{ab}`` satisfies ``G_{ab}\cdot r_{ab}\leq0``: a neighbor of lower
pressure damps a pressure maximum. This sign check assumes the radial gradient.

!!! note
    The EDAC formulation keeps the density constant and therefore eliminates the need for
    the continuity equation or the use of a summation density to find the pressure.
    However, in SPH discretizations, ``m/\rho`` is typically used as a proxy for the
    particle volume. The density of the fluids can therefore still be computed using the
    summation-density approach [Ramachandran2019](@cite).

### [EDAC pressure diffusion stencil](@id edac_pressure_laplacian)

EDAC evaluates the diffusion term in one neighbor pass. By default (`gradient_correction=nothing`),
``G_{ab}`` is the radial kernel gradient. The **diffusion contribution alone** is
```math
L_a(p)=\sum_b k_{ab}(p_b-p_a),\qquad
k_{ab}=\frac{V_a^2+V_b^2}{m_a}\,\tilde\eta_{ab}\,
       \frac{-G_{ab}\cdot r_{ab}}{\|r_{ab}\|^2+0.01 h_{ab}^2}.
```
For positive masses and densities, nonnegative diffusivity, and a decreasing radial
kernel, ``k_{ab}\ge0``. A constant pressure gives zero, and a local maximum cannot
increase under this semidiscrete term. Forward Euler preserves the pressure range if
``\Delta t\sum_b k_{ab}\le1`` for every particle. At equal mass and density the volume
and viscosity factors reduce to ``2\nu_{\rm EDAC} V_b``: this is the regularized
[Brookshaw](@cite Brookshaw1985) stencil, including its factor of two.

There is a stronger result for a closed cloud with reciprocal neighbors, common kernel,
smoothing length and diffusivity, and no gradient correction. Then
``m_a k_{ab}=m_b k_{ba}``: summing each pair in both directions gives
```math
\sum_a m_a L_a(p)=0,\qquad
\sum_a m_a p_a L_a(p)=-\sum_{a<b}m_a k_{ab}(p_a-p_b)^2\le0.
```
This is decay of a **pressure norm**, distinct from mechanical energy conservation of
the pressure force. Target-dependent gradient corrections can break reciprocity, and
some can also change the sign of a weight. Prescribed boundary values can contribute
a flux to the fluid-only sum; a [`PressureMirroring`](@ref) pair instead has ``p_b=p_a``
and contributes zero diffusion.

**When pointwise accuracy matters**, let ``s_{ab}=r_b-r_a``. At an interior particle,
Taylor expansion gives two tests for reproducing ``\nu_{\rm EDAC}\nabla^2 p``
on affine and quadratic fields:
```math
\sum_b k_{ab}s_{ab}=0,\qquad
\sum_b k_{ab}s_{ab}s_{ab}^{T}=2\nu_{\rm EDAC}I.
```
The pair stencil does not enforce these moments. For example, take a square lattice with
unit spacing, masses and densities, a Wendland C2 kernel, and ``h=1.5``. Move the neighbor
at ``(1,0)`` to ``(1.25,0)``. At the origin, the uncorrected stencil then gives
``L(x)/\nu_{\rm EDAC}\approx-0.0497`` for the linear field ``p=x``; the exact value is zero.
[`GradientCorrection`](@ref) fits a *first derivative*; its moment condition is not
either of these Laplacian conditions.

Two alternatives are not implemented in EDAC: [curvature reconstruction](@cite Fatehi2011)
targets accuracy on irregular particle clouds, and an [adjoint gradient–divergence pair](@cite Biriukov2019)
targets pressure-norm decay. See the [proposed comparison in the correction study](https://github.com/trixi-framework/TrixiParticles.jl/pull/1286#issuecomment-7621242688).

## [Pressure transport for an integrated Sun shift](@id edac_sun_transport)

In the barotropic model of [Sun et al. (2019)](@cite Sun2019), pressure is obtained
from density. EDAC evolves ``p`` as an independent field. If its particle moves at ``v+w``,
where ``w=\delta v``, changing the derivative in the physical EDAC equation gives
```math
\frac{\mathrm{d}}{\mathrm{d}t}p(r_a(t),t)
 = (\partial_t+v\cdot\nabla)p + w_a\cdot\nabla p
 = -\rho c_s^2\nabla\cdot v + \nu_{\rm EDAC}\nabla^2 p + w_a\cdot\nabla p.
```
The compression term still uses ``v``. Substituting ``v+w`` there instead would
produce ``-\rho c_s^2\nabla\cdot w`` even in a fluid at rest with uniform pressure.
[Adepu and Ramachandran](@cite Adepu2024), Section 3.1, also derive the shifted EDAC
equation: their continuum pressure terms reduce to the one above because
``\nabla\cdot(pw)-p\nabla\cdot w=w\cdot\nabla p``. Here we discretize the last
expression directly rather than discretizing its two divergences separately.

Write ``C_a=\rho_a\sum_b V_b(v_a-v_b)\cdot G_{ab}`` for physical compression and
``L_a(p)`` for the damping term above. The implemented rate is
```math
\dot p_a=c_s^2 C_a+L_a(p)+A_a(p),\qquad
A_a(p)=\sum_b V_b(p_b-p_a)\,w_a\cdot G_{ab}.
```
The sign follows from differentiating with respect to particle ``a``: since the code
uses ``p_{ab}=p_a-p_b``, its transport contribution is ``-V_b p_{ab}\,w_a\cdot G_{ab}``.
Differences make the term independent of a constant pressure offset. It applies to
integrated Sun shifting with either density calculator; no shifting, the position-only
Sun callback, and Adami TVF do not add this Sun term to the pressure rate.

There is a check that distinguishes this extension from a neighbor-shift flux. With
[`ConsistentShiftingSun2019`](@ref) and [`ContinuityDensity`](@ref), the density rate
is ``\dot\rho_a=C_a+A_a(\rho)`` with the [same operator](@ref sun_field_transport).
For constant ``c_s``, subtracting the rates gives
```math
\dot p_a-c_s^2\dot\rho_a=L_a(p)+A_a(p-c_s^2\rho).
```
Thus, when `alpha=0` and all stencil values satisfy ``p=c_s^2\rho+K`` with the same
constant ``K``, the intrinsic rates (before user source terms) agree up to the factor ``c_s^2``
and roundoff **even if the shift varies between neighbors**. This is a diagnostic, not an equation of state
imposed by EDAC. Summing the pair contributions locally before writing the right-hand
side changes only the grouping of additions, not any of these discretizations.

```@autodocs
Modules = [TrixiParticles]
Pages = [joinpath("schemes", "fluid", "entropically_damped_sph", "system.jl")]
```
