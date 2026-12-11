# [Weakly Compressible SPH](@id wcsph)

Weakly compressible SPH as introduced by [Monaghan (1994)](@cite Monaghan1994). This formulation relies on a stiff
[equation of state](@ref equation_of_state) that generates large pressure changes
for small density variations.

```@autodocs
Modules = [TrixiParticles]
Pages = [joinpath("schemes", "fluid", "weakly_compressible_sph", "system.jl")]
```

## [Equation of State](@id equation_of_state)

The equation of state is used to relate fluid density to pressure and thus allow
an explicit simulation of the [WCSPH system](@ref WeaklyCompressibleSPHSystem).
The equation in the following formulation was introduced by [Cole (1948)](@cite Cole1948) (pp. 39 and 43).
The pressure ``p`` is calculated as
```math
    p = B \left(\left(\frac{\rho}{\rho_0}\right)^\gamma - 1\right) + p_{\text{background}},
```
where ``\rho`` denotes the density, ``\rho_0`` the reference density,
and ``p_{\text{background}}`` the background pressure, which is set to zero when applied to
free-surface flows ([Adami et al., 2012](@cite Adami2012)).

The bulk modulus, ``B =  \frac{\rho_0 c^2}{\gamma}``, is calculated from the artificial
speed of sound ``c`` and the isentropic exponent ``\gamma``.

An ideal gas equation of state with a linear relationship between pressure and density can
be obtained by choosing `exponent=1`, i.e.
```math
    p = B \left( \frac{\rho}{\rho_0} -1 \right) = c^2(\rho - \rho_0).
```

For higher Reynolds numbers, `exponent=7` is recommended, whereas at lower Reynolds
numbers `exponent=1` yields more accurate pressure estimates since pressure and
density are proportional (see [Morris, 1997](@cite Morris1997)).

When using [`SummationDensity`](@ref) (or [`DensityReinitializationCallback`](@ref))
and free surfaces, initializing particles with equal spacing will cause underestimated
density and therefore strong attractive forces between particles at the free surface.
Setting `clip_negative_pressure=true` can avoid this.

For how shifting changes a summed density and how that affects velocity and pressure
errors under refinement, see [First-order accuracy](@ref first_order_accuracy).

```@autodocs
Modules = [TrixiParticles]
Pages = [joinpath("schemes", "fluid", "weakly_compressible_sph", "state_equations.jl")]
```

## [Density Diffusion](@id density_diffusion)

Density diffusion can be used with [`ContinuityDensity`](@ref) to remove the noise in the
pressure field. It is highly recommended to use density diffusion when using WCSPH.

### Formulation

All density diffusion terms extend the continuity equation (see [`ContinuityDensity`](@ref))
by an additional term:
```math
\frac{\mathrm{d}\rho_a}{\mathrm{d}t} =
    \sum_{b} m_b \frac{\rho_a}{\rho_b} v_{ab} \cdot \nabla W_{ab}
    + \delta c \sum_{b} \bar{h}_{ab} V_b \psi_{ab} \cdot \nabla W_{ab},
```
where ``\bar{h}_{ab} = \frac{1}{2}(h_a + h_b)`` is the averaged smoothing length,
``V_b = m_b / \rho_b`` is the volume of particle ``b`` and ``\psi_{ab}`` depends on
the density diffusion method (see
[`AbstractDensityDiffusion`](@ref TrixiParticles.AbstractDensityDiffusion) for available terms).
Also, ``\rho_a`` denotes the density of particle ``a`` and ``r_{ab} = r_a - r_b`` is the
difference of the coordinates, ``v_{ab} = v_a - v_b`` of the velocities of particles
``a`` and ``b``. For fixed smoothing length, ``\bar{h}_{ab} = h``.

### Numerical Results

All density diffusion terms remove numerical noise in the pressure field and produce more
accurate results than weakly compressible SPH without density diffusion.
This can be demonstrated with dam break examples in 2D and 3D. Here, ``δ = 0.1`` has
been used for all terms.
Note that, due to added stability, the adaptive time integration method that was used here
can choose higher time steps in the simulations with density diffusion.
For the cheap [`DensityDiffusionMolteniColagrossi`](@ref), this results in reduced runtime.

```@raw html
<figure>
  <img src="https://github.com/trixi-framework/TrixiParticles.jl/assets/44124897/01289e3b-98ce-4b2d-8151-cd20782d5823" alt="density_diffusion_2d"/>
  <figcaption>Dam break in 2D with different density diffusion terms</figcaption>
</figure>
```

```@raw html
<figure>
  <img src="https://github.com/trixi-framework/TrixiParticles.jl/assets/44124897/63a05b2a-6c37-468e-b895-15ab142a4eba" alt="density_diffusion_3d"/>
  <figcaption>Dam break in 3D with different density diffusion terms</figcaption>
</figure>
```

The simpler terms [`DensityDiffusionMolteniColagrossi`](@ref) and
[`DensityDiffusionFerrari`](@ref) do not solve the hydrostatic problem and lead to incorrect
solutions in long-running steady-state hydrostatic simulations with free surfaces
[(Antuono et al., 2012)](@cite Antuono2012). This can be seen when running the simple rectangular tank example
until ``t = 40`` (again using ``δ = 0.1``):

```@raw html
<figure>
  <img src="https://github.com/trixi-framework/TrixiParticles.jl/assets/44124897/440debc9-6051-4a3b-aa9c-02a6b32fccf3" alt="density_diffusion_tank"/>
  <figcaption>Tank in rest under gravity in 3D with different density diffusion terms</figcaption>
</figure>
```

[`DensityDiffusionAntuono`](@ref) adds a correction term to solve this problem, but this
term is very expensive and adds about 40--50% of computational cost.

### API

```@autodocs
Modules = [TrixiParticles]
Pages = [joinpath("schemes", "fluid", "weakly_compressible_sph", "density_diffusion.jl")]
```

## [Particle Shifting Technique](@id shifting)

The Particle Shifting Technique (PST) is used to correct tensile instability
in regions of low pressure, as observed in viscous flow around an object.
Without PST, tensile instability causes non-physical separation of the fluid
from the object, introducing void regions behind the object.

At lower resolutions, PST alone can be effective to correct a viscous flow
around a cylinder, as shown in this figure.
![particle_shifting](https://github.com/user-attachments/assets/70892b0b-af36-4531-b328-f73e63a5e33c)
At higher resolutions, PST alone is not effective anymore; see the figure in
[Tensile Instability Control](@ref tic).
We recommend using PST and Tensile Instability Control together
in such simulations.

### [How the shifting velocity is chosen](@id sun_shift_velocity)

[Sun et al. (2017)](@cite Sun2017) introduce a displacement after a time step;
[Sun et al. (2019)](@cite Sun2019), Section 2, incorporate a shifting velocity
``\bm w`` in the trajectory ``\dot{\bm r}=\bm v+\bm w``. These are distinct from the
choice of spatial discretization for the quantities carried by that trajectory.
Let ``h`` be the smoothing length and ``\Delta x`` the reference particle spacing.
For a single resolution, write ``V_b=m_b/\rho_b``, ``G_{ab}=\nabla_a W_{ab}``, and
``B_{ab}=1+0.2[W_{ab}/W(\Delta x)]^4``. The bulk Sun velocity is commonly written as
``-2hU\sum_b V_b B_{ab}G_{ab}``, where ``U=\mathrm{Ma}\,c`` (see the Sun PST in
[Adepu and Ramachandran](@cite Adepu2024), [manuscript, Eq. (35)](https://arxiv.org/abs/2106.00756)).
TrixiParticles.jl instead evaluates
```math
\bm w_a=-v_*\frac{(2h)^2}{2\Delta x}\sum_b
       \frac{m_b}{\rho_a+\rho_b} B_{ab}G_{ab}.
```
Here ``G_{ab}`` is the radial kernel gradient even when the fluid equations use a
gradient correction. This allows the geometric shift to detect local imbalances in
particle concentration. Using the
arithmetic mean of the two densities replaces ``V_b`` by
``2m_b/(\rho_a+\rho_b)=V_b\,2\rho_b/(\rho_a+\rho_b)``. At equal densities,
the same speed scale and the same gradient, the ratio of the two velocity prefactors
is therefore ``h/(2\Delta x)`` (unity for ``h=2\Delta x``). Equivalently, the
displacement uses ``\Delta t\,v_* /(2\Delta x)`` in place of
``\mathrm{CFL}\,\mathrm{Ma}=\Delta t\,U/h``. This is an empirical normalization
for varying ``h/\Delta x`` ([comparison at different resolutions and time steps](https://github.com/trixi-framework/TrixiParticles.jl/pull/834)),
not a consequence of the transport equations. Both prefactors have the same dimensions:
``V_b G_{ab}`` has units of inverse length and ``h^2/\Delta x`` has units of length.

`v_max_factor` scales the current maximum physical speed; `sound_speed_factor` scales
the sound speed instead. [`ConsistentShiftingSun2019`](@ref) defaults to ``v_*=0.1c``
and updates the shift each stage. [`ParticleShiftingTechniqueSun2017`](@ref) uses
``\Delta t\,\bm w_a`` as a position correction after the step, with no in-stage field
transport. This bulk formula does not implement the multi-resolution construction of
[Sun et al. (2018)](@cite Sun2018) or the papers' free-surface treatment (see the
warning in the constructors).

### [Why the Sun transport terms use field differences](@id sun_field_transport)

Let ``D_{\bm v}=\partial_t+\bm v\cdot\nabla`` be the physical material derivative
and ``\tilde{\bm v}=\bm v+\bm w`` the particle velocity. For a smooth field ``q``,
the chain rule gives ``D_{\tilde{\bm v}}q=D_{\bm v}q+\bm w\cdot\nabla q``.
For density and a velocity component ``v_i`` with physical acceleration ``f_i``,
the flux and advective forms of the same continuum equations are
```math
\begin{aligned}
D_{\tilde{\bm v}}\rho
 &= -\rho\nabla\cdot\tilde{\bm v}+\nabla\cdot(\rho\bm w)
  = -\rho\nabla\cdot\bm v+\bm w\cdot\nabla\rho,\\
D_{\tilde{\bm v}}v_i
 &= f_i+\nabla\cdot(v_i\bm w)-v_i\nabla\cdot\bm w
  = f_i+\bm w\cdot\nabla v_i.
\end{aligned}
```
These identities express the quasi-Lagrangian change of trajectory in
[Sun et al. (2019)](@cite Sun2019); see also [Adepu and Ramachandran](@cite Adepu2024),
Section 3, for the product-rule derivation. No assumption that ``\nabla\cdot\bm w=0``
is needed. The implementation discretizes the **rightmost** expressions, with the same
shift operator for ``q=\rho``, ``v_i``, and [EDAC pressure](@ref edac_sun_transport),
using the fluid's configured gradient for field transport:
```math
A_a(q)=\bm w_a\cdot\sum_b V_b(q_b-q_a)G_{ab}.
```
This density term applies with [`ContinuityDensity`](@ref) and
[`ContinuityEquationTermSun2019`](@ref); [`SummationDensity`](@ref) instead
recomputes density from the shifted positions.

The difference gradient assumes that the field is smooth across the stencil. At a
free-slip wall, velocity transport uses fluid-side samples: the wall's tangential
velocity need not match the fluid's. A no-slip dummy wall with `PressureMirroring`,
`AdamiPressureExtrapolation`, or `BernoulliPressureExtrapolation` additionally supplies
its extrapolated ghost velocity where available. This also applies to structures with
dummy boundary models. Density and pressure use the usual hydrodynamic neighbor values.

**Why applying the product rule before discretizing matters.** For a single fluid with
the same neighbors in both sums, consider the
[former TrixiParticles.jl stencil](https://github.com/trixi-framework/TrixiParticles.jl/pull/888)
for ``\nabla\cdot(q\bm w)-q\nabla\cdot\bm w``: it used
a symmetric flux for the first divergence and a velocity difference for the second.
Its shift contribution was
```math
F_a(q)=\sum_b V_b\big[q_a\bm w_a+q_b\bm w_b-q_a(\bm w_b-\bm w_a)\big]\cdot G_{ab}.
```
Subtracting the implemented ``A_a`` and collecting terms gives the exact difference
```math
F_a(q)-A_a(q)
 = 2q_a\,\bm w_a\cdot\underbrace{\sum_b V_b G_{ab}}_{S_a}
 + \sum_b V_b(q_b-q_a)(\bm w_b-\bm w_a)\cdot G_{ab}.
```
On an irregular stencil ``S_a`` need not vanish: the first term can accelerate a
uniformly translating fluid or change a uniform density under shifting alone.
Removing just that term still advects field differences with the *neighbors'* shifts.
On a balanced stencil with a constant shift, both remainders vanish. For smooth ``q``
and ``\bm w``, the second remainder is ``O(h)`` or smaller if the support is ``O(h)``
and ``\sum_b V_b\lVert G_{ab}\rVert=O(1/h)``: each field difference contributes a
factor of ``h``. This estimate need not hold for shifts varying on the particle-spacing scale.
For example, on a centered one-dimensional stencil with derivative weights
``V_b G_{ab}=\pm1/(2\Delta x)`` and ``q(x)=s x+C``, one has ``S_a=0``. Even then
``F_a(q)=s(w_-+w_+)/2`` whereas the derivative along particle ``a`` is ``s w_a``.
In contrast, ``A_a`` vanishes for a constant field or a zero local shift ``\bm w_a=0``.
For affine ``q(\bm r)=C+\bm s\cdot\bm r`` it gives exactly ``\bm w_a\cdot\bm s``
if ``\sum_b V_bG_{ab}(\bm r_b-\bm r_a)^T=I``, the first-moment condition enforced
when [`GradientCorrection`](@ref) inverts the moment matrix for those same samples.
Affine exactness is not assumed for a raw gradient, a fluid-side stencil that omits
wall samples, or when the correction falls back to the identity.

**Conservation tradeoff.** ``A_a`` transports primitive fields along a trajectory;
it is not an equal-and-opposite force. Even if ``G_{ba}=-G_{ab}``, the two contributions
of a pair to the time derivative of total momentum from shifting alone sum to
```math
(\bm v_b-\bm v_a)\big[(m_aV_b\bm w_a+m_bV_a\bm w_b)\cdot G_{ab}\big],
```
which need not be zero. Particle masses stay fixed, but constant-field preservation
does not imply exact conservation of total momentum, kinetic energy, or the estimated
volume ``\sum_a m_a/\rho_a``. Sun et al. also distinguish quasi-Lagrangian consistency
from exact momentum conservation. The perturbed-lattice regressions in
`test/schemes/fluid/shifting_techniques.jl` and `test/systems/edac_system.jl` check
uniform translation and affine transport, respectively, rather than a global conservation law.

The ``\delta``-SPH method (WCSPH with density diffusion) together with this formulation
of PST is commonly referred to as ``\delta^+``-SPH.

To apply particle shifting, use the keyword argument `shifting_technique` in the constructor
of a system that supports it.


## [Transport Velocity Formulation (TVF)](@id transport_velocity_formulation)

An alternative formulation is the so-called Transport Velocity Formulation (TVF)
by [Adami (2013)](@cite Adami2013).
[Ramachandran (2019)](@cite Ramachandran2019) applied the TVF also for the [EDAC](@ref edac)
scheme.

The transport velocity ``\tilde{v}_a`` of particle ``a`` is used to evolve the position
of the particle ``r_a`` from one time step to the next by
```math
\frac{\mathrm{d} r_a}{\mathrm{d}t} = \tilde{v}_a
```
and is obtained at every time step ``\Delta t`` from
```math
\tilde{v}_a (t + \Delta t) = v_a (t) + \Delta t \left(\frac{\tilde{\mathrm{d}} v_a}{\mathrm{d}t} - \frac{1}{\rho_a} \nabla p_{\text{background}} \right),
```
where ``\rho_a`` is the density of particle ``a`` and ``p_{\text{background}}``
is a constant background pressure field.
The tilde in the second term of the right-hand side indicates that the material derivative
has an advection part.

In the literature, the discretized form of the last term is
```math
 -\frac{1}{\rho_a} \nabla p_{\text{background}} \approx  -\frac{p_{\text{background}}}{m_a} \sum_b \left(V_a^2 + V_b^2 \right) \nabla_a W_{ab},
```
where ``V_a`` and ``V_b`` denote the particle volumes of particles ``a`` and ``b`` respectively.
Note that although in the continuous case ``\nabla p_{\text{background}} = 0``,
the discretization is not 0th-order consistent for non-uniform particle distributions.
This means that a non-vanishing contribution appears only when the particles are disordered,
so ``p_{\text{background}}`` acts as a prefactor that regularizes the trajectories and promotes
more uniform particle distributions.

TrixiParticles.jl evaluates this term with the selected pressure-acceleration operator.
For the default [`ContinuityDensity`](@ref) pressure acceleration and the CFL estimate
used by [Adami et al. (2013)](@cite Adami2013),
```math
\Delta t \leq \frac{1}{4} \frac{h}{c_s},
```
used as an equality, this gives
```math
\delta \bm{v}_a = - \frac{p_{\text{background}}}{8} \frac{h}{c_s}
\sum_b \frac{2m_b}{\rho_a \rho_b} \nabla_a W_{ab},
```
where ``h`` is the smoothing length and ``c_s`` is the speed of sound.

The inviscid momentum equation with an additional convection term for a particle
moving with ``\tilde{v}`` is
```math
\frac{\tilde{\mathrm{d}} \left( \rho v \right)}{\mathrm{d}t} = -\nabla p +  \nabla \cdot \bm{A},
```
where the tensor ``\bm{A} = \rho v\left(\tilde{v}-v\right)^T`` is a consequence
of the modified advection velocity and can be interpreted as the convection of momentum
with the relative velocity ``\tilde{v}-v``.

The discretized form of the momentum equation for a particle ``a`` reads
```math
\frac{\tilde{\mathrm{d}} v_a}{\mathrm{d}t}
= \frac{1}{m_a} \sum_b \left(V_a^2 + V_b^2 \right)
\left[ -\tilde{p}_{ab} \nabla_a W_{ab}
+ \frac{1}{2} \left(\bm{A}_a + \bm{A}_b \right) \cdot \nabla_a W_{ab} \right].
```
Here, ``\tilde{p}_{ab}`` is the density-weighted pressure
```math
\tilde{p}_{ab} = \frac{\rho_b p_a + \rho_a p_b}{\rho_a + \rho_b},
```
with ``\rho_a``, ``\rho_b`` and ``p_a``, ``p_b`` denoting the densities and pressures
of particles ``a`` and ``b``, respectively.

TrixiParticles.jl evaluates this additional term with the selected pressure-acceleration
operator. For the default [`ContinuityDensity`](@ref) pressure acceleration, this gives
```math
\left.\frac{\tilde{\mathrm{d}} v_a}{\mathrm{d}t}\right|_{\bm{A}}
= - \sum_b \frac{m_b}{\rho_a \rho_b}
\left(\bm{A}_a + \bm{A}_b \right) \cdot \nabla_a W_{ab}.
```
Here, for example,
```math
\bm{A}_a = \rho_a \bm{v}_a \left(\tilde{\bm{v}}_a - \bm{v}_a\right)^T.
```

To apply the TVF, use the keyword argument `shifting_technique` in the constructor
of a system that supports it.

```@autodocs
Modules = [TrixiParticles]
Pages = [joinpath("schemes", "fluid", "shifting_techniques.jl")]
```


## [Tensile Instability Control](@id tic)

Tensile Instability Control (TIC) is a pressure acceleration formulation to correct tensile
instability in regions of low pressure, as observed in viscous flow around an object.
The technique was introduced by [Sun et al. (2018)](@cite Sun2018).
The formulation is described in Section 2.1 of this paper.
It can be used in combination with the [Particle Shifting Technique (PST)](@ref shifting)
to effectively prevent non-physical separation of the fluid from the object.

As can be seen in the following figure, TIC alone can cause instabilities
and does not improve the simulation.
PST alone can mostly prevent separation at lower resolutions.
A small void region is still visible, but quickly disappears.
The combination of PST and TIC prevents separation effectively.
![low_res](https://github.com/user-attachments/assets/5b30d440-8ca5-4c13-94d0-d110de2eb7cc)

At higher resolutions, PST alone is not effective to prevent separation, as can be seen
in the next figure.
Only the combination of PST and TIC is able to produce physical results.
![high_res](https://github.com/user-attachments/assets/674aec76-33e6-4ee3-bcd7-ba8c381a2775)

### Mathematical formulation

The force that particle ``a`` experiences from particle ``b`` due to pressure is given by
```math
\bm{f}_{ab} = -m_a m_b \frac{p_a + p_b}{\rho_a \rho_b} \nabla_a W_{ab}
```
for the WCSPH method with [`ContinuityDensity`](@ref).

The TIC formulation changes this term to
```math
\bm{f}_{ab}^{\mathrm{TIC}} = -m_a m_b \frac{|p_a| + p_b}{\rho_a \rho_b} \nabla_a W_{ab}.
```
Note that this formulation is asymmetric and sacrifices conservation of linear and angular
momentum.

```@docs
tensile_instability_control
```
