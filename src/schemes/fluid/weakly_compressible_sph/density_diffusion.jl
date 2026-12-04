@doc raw"""
    AbstractDensityDiffusion

An abstract supertype of all density diffusion formulations.

Currently, the following formulations are available:

| Formulation                                 | Suitable for Steady-State Simulations | Low Computational Cost |
| :------------------------------------------ | :------------------------------------ | :--------------------- |
| [`DensityDiffusionMolteniColagrossi`](@ref) | ❌                                    | ✅                     |
| [`DensityDiffusionFerrari`](@ref)           | ❌                                    | ✅                     |
| [`DensityDiffusionAntuono`](@ref)           | ✅                                    | ❌                     |

See [Density Diffusion](@ref density_diffusion) for a comparison and more details.
"""
abstract type AbstractDensityDiffusion end

@inline requires_update_callback(::AbstractDensityDiffusion) = false

@inline density_diffusion(system) = nothing

function update_density_diffusion_from_callback!(system, density_diffusion,
                                                 v_ode, u_ode, semi, integrator)
    return system
end

refresh_frozen_density_diffusion!(system, density_diffusion, v, u, semi) = system

# Most density diffusion formulations don't need updating
function update!(density_diffusion, v, u, system, semi)
    return density_diffusion
end

@doc raw"""
    DensityDiffusionMolteniColagrossi(; delta)

The commonly used density diffusion term by [Molteni (2009)](@cite Molteni2009).

The term ``\psi_{ab}`` in the continuity equation in
[`AbstractDensityDiffusion`](@ref TrixiParticles.AbstractDensityDiffusion) is defined by
```math
\psi_{ab} = 2(\rho_a - \rho_b) \frac{r_{ab}}{\Vert r_{ab} \Vert^2},
```
where ``\rho_a`` and ``\rho_b`` denote the densities of particles ``a`` and ``b`` respectively
and ``r_{ab} = r_a - r_b`` is the difference of the coordinates of particles ``a`` and ``b``.

See [`AbstractDensityDiffusion`](@ref TrixiParticles.AbstractDensityDiffusion)
for an overview and comparison of implemented density diffusion terms.
"""
struct DensityDiffusionMolteniColagrossi{ELTYPE} <: AbstractDensityDiffusion
    delta::ELTYPE

    function DensityDiffusionMolteniColagrossi(; delta)
        new{typeof(delta)}(delta)
    end
end

@inline function density_diffusion_psi(::DensityDiffusionMolteniColagrossi, rho_a, rho_b,
                                       pos_diff, distance, system, particle, neighbor)
    # Since this is one of the most performance critical functions, using fast divisions
    # here gives a significant speedup on GPUs.
    # See the docs page "Development" for more details on `div_fast`.
    return div_fast(2 * (rho_a - rho_b), distance^2) * pos_diff
end

@doc raw"""
    DensityDiffusionFerrari()

A density diffusion term by [Ferrari (2009)](@cite Ferrari2009).

The term ``\psi_{ab}`` in the continuity equation in
[`AbstractDensityDiffusion`](@ref TrixiParticles.AbstractDensityDiffusion) is defined by
```math
\psi_{ab} = \frac{\rho_a - \rho_b}{h_a + h_b} \frac{r_{ab}}{\Vert r_{ab} \Vert},
```
where ``\rho_a`` and ``\rho_b`` denote the densities of particles ``a`` and ``b`` respectively,
``r_{ab} = r_a - r_b`` is the difference of the coordinates of particles ``a`` and ``b`` and
``h_a`` and ``h_b`` are the smoothing lengths of particles ``a`` and ``b`` respectively.

See [`AbstractDensityDiffusion`](@ref TrixiParticles.AbstractDensityDiffusion)
for an overview and comparison of implemented density diffusion terms.
"""
struct DensityDiffusionFerrari <: AbstractDensityDiffusion
    delta::Int

    # δ is always 1 in this formulation
    DensityDiffusionFerrari() = new(1)
end

@inline function density_diffusion_psi(::DensityDiffusionFerrari, rho_a, rho_b,
                                       pos_diff, distance, system, particle, neighbor)
    # Since this is one of the most performance critical functions, using fast divisions
    # here gives a significant speedup on GPUs.
    # See the docs page "Development" for more details on `div_fast`.
    h = smoothing_length(system, particle) + smoothing_length(system, neighbor)
    return div_fast((rho_a - rho_b), h * distance) * pos_diff
end

@doc raw"""
    DensityDiffusionAntuono(; delta, update_everystage=true)

The commonly used density diffusion terms by [Antuono (2010)](@cite Antuono2010), also referred to as
δ-SPH. The density diffusion term by [Molteni (2009)](@cite Molteni2009) is extended by a second
term, which is nicely written down by [Antuono (2012)](@cite Antuono2012).

The term ``\psi_{ab}`` in the continuity equation in
[`AbstractDensityDiffusion`](@ref TrixiParticles.AbstractDensityDiffusion) is defined by
```math
\psi_{ab} = 2\left(\rho_a - \rho_b - \frac{1}{2}\big(\nabla\rho^L_a + \nabla\rho^L_b\big) \cdot r_{ab}\right)
    \frac{r_{ab}}{\Vert r_{ab} \Vert^2},
```
where ``\rho_a`` and ``\rho_b`` denote the densities of particles ``a`` and ``b`` respectively
and ``r_{ab} = r_a - r_b`` is the difference of the coordinates of particles ``a`` and ``b``.
The symbol ``\nabla\rho^L_a`` denotes the renormalized density gradient defined as
```math
\nabla\rho^L_a = -\sum_b (\rho_a - \rho_b) V_b L_a \nabla W_{ab}
```
with
```math
L_a := \left( -\sum_{b} V_b r_{ab} \otimes \nabla W_{ab} \right)^{-1} \in \R^{d \times d},
```
where ``d`` is the number of dimensions.

# Keywords
- `delta`:                    Density diffusion coefficient.
- `update_everystage=true`:   Update the renormalized density gradient in every stage.
                              If `false`, the gradient is computed at initialization and
                              whenever the [`UpdateCallback`](@ref) runs (by default after
                              every time step), and it is frozen in between.
                              The `UpdateCallback` is then required.
                              The diffusion term still uses the current densities and
                              positions in every stage.
                              This avoids recomputing the gradient in every stage,
                              but it reduces the order of the time integration scheme,
                              so a smaller time step might be necessary.

See [`AbstractDensityDiffusion`](@ref TrixiParticles.AbstractDensityDiffusion)
for an overview and comparison of implemented density diffusion terms.
"""
struct DensityDiffusionAntuono{ELTYPE, UPDATE_EVERYSTAGE} <: AbstractDensityDiffusion
    delta::ELTYPE

    function DensityDiffusionAntuono(; delta, update_everystage::Bool=true)
        new{typeof(delta), update_everystage}(delta)
    end
end

@inline function requires_update_callback(::DensityDiffusionAntuono{<:Any, false})
    return true
end

@inline update_everystage(::DensityDiffusionAntuono{<:Any, UPDATE_EVERYSTAGE}) where {UPDATE_EVERYSTAGE} = UPDATE_EVERYSTAGE

create_cache_density_diffusion(initial_condition, density_diffusion) = (;)

function create_cache_density_diffusion(initial_condition,
                                        ::DensityDiffusionAntuono)
    NDIMS = ndims(initial_condition)
    ELTYPE = eltype(initial_condition)
    n_particles = nparticles(initial_condition)

    density_diffusion_correction_matrix = zeros(ELTYPE, NDIMS, NDIMS, n_particles)
    density_diffusion_normalized_density_gradient = zeros(ELTYPE, NDIMS, n_particles)

    return (; density_diffusion_correction_matrix,
            density_diffusion_normalized_density_gradient)
end

function Base.show(io::IO, density_diffusion::DensityDiffusionAntuono)
    @nospecialize density_diffusion # reduce precompilation time

    print(io, "DensityDiffusionAntuono(delta=")
    print(io, density_diffusion.delta)
    print(io, ", update_everystage=")
    print(io, update_everystage(density_diffusion))
    print(io, ")")
end

function allocate_buffer(initial_condition, density_diffusion, buffer)
    return allocate_buffer(initial_condition, buffer), density_diffusion
end

@propagate_inbounds function density_diffusion_psi(density_diffusion::DensityDiffusionAntuono,
                                                   rho_a, rho_b, pos_diff, distance, system,
                                                   particle, neighbor)
    (; density_diffusion_normalized_density_gradient) = system.cache

    # First term by Molteni & Colagrossi
    result = 2 * (rho_a - rho_b)

    # Second correction term
    normalized_gradient_a = extract_svector(density_diffusion_normalized_density_gradient,
                                            system, particle)
    normalized_gradient_b = extract_svector(density_diffusion_normalized_density_gradient,
                                            system, neighbor)
    result -= dot(normalized_gradient_a + normalized_gradient_b, pos_diff)

    # Since this is one of the most performance critical functions, using fast divisions
    # here gives a significant speedup on GPUs.
    # See the docs page "Development" for more details on `div_fast`.
    return div_fast(result, distance^2) * pos_diff
end

function update!(density_diffusion::DensityDiffusionAntuono{<:Any, true}, v, u, system,
                 semi)
    return update_density_diffusion!(density_diffusion, v, u, system, semi)
end

# With `update_everystage=false`, the regular stage update is disabled.
function update!(density_diffusion::DensityDiffusionAntuono{<:Any, false}, v, u, system,
                 semi)
    return density_diffusion
end

function update_density_diffusion!(density_diffusion::DensityDiffusionAntuono, v, u,
                                   system, semi)
    density_diffusion_correction_matrix = system.cache.density_diffusion_correction_matrix
    normalized_density_gradient = system.cache.density_diffusion_normalized_density_gradient

    # Compute correction matrix
    density_fun = @propagate_inbounds(particle->current_density(v, system, particle))
    system_coords = current_coordinates(u, system)

    compute_gradient_correction_matrix!(density_diffusion_correction_matrix,
                                        system, system_coords, density_fun, semi)

    # Compute normalized density gradient
    set_zero!(normalized_density_gradient)

    foreach_point_neighbor(system, system, system_coords, system_coords, semi;
                           points=each_integrated_particle(system)) do particle, neighbor,
                                                                       pos_diff, distance
        rho_a = @inbounds current_density(v, system, particle)
        rho_b = @inbounds current_density(v, system, neighbor)

        # The renormalized density gradient uses the uncorrected kernel gradient,
        # like the matrix `L` above (see the docstring of `DensityDiffusionAntuono`).
        grad_kernel = kernel_grad(system_smoothing_kernel(system), pos_diff, distance,
                                  smoothing_length(system, particle))
        L = @inbounds extract_smatrix(density_diffusion_correction_matrix, system,
                                      particle)

        m_b = @inbounds hydrodynamic_mass(system, neighbor)
        volume_b = m_b / rho_b

        normalized_gradient = -(rho_a - rho_b) * L * grad_kernel * volume_b

        for i in eachindex(normalized_gradient)
            @inbounds normalized_density_gradient[i, particle] += normalized_gradient[i]
        end
    end

    return density_diffusion
end

# Only the callback-updated variant is updated from the `UpdateCallback`.
function update_density_diffusion_from_callback!(system,
                                                 density_diffusion::DensityDiffusionAntuono{<:Any,
                                                                                            false},
                                                 v_ode, u_ode, semi, integrator)
    v = wrap_v(v_ode, system, semi)
    u = wrap_u(u_ode, system, semi)

    refresh_frozen_density_diffusion!(system, density_diffusion, v, u, semi)

    # Updating the density diffusion changes data used by the RHS, which means that
    # cached derivatives need to be recomputed.
    derivative_discontinuity!(integrator, true)

    return system
end

# Recompute the frozen gradient of the callback-updated variant from the current state.
# This is called on every update of the `UpdateCallback` and before the first evaluation
# of the RHS (see `initialize_update_callback_caches!`).
function refresh_frozen_density_diffusion!(system,
                                           density_diffusion::DensityDiffusionAntuono{<:Any,
                                                                                      false},
                                           v, u, semi)
    @trixi_timeit timer() "update density diffusion" begin
        update_density_diffusion!(density_diffusion, v, u, system, semi)
    end

    return system
end

# With `update_everystage=false`, the normalized density gradient is kept between
# updates from the `UpdateCallback`, so it has to be permuted when sorting particles.
# The correction matrix is only used within `update_density_diffusion!`.
function sort_cache!(system, ::DensityDiffusionAntuono{<:Any, false}, perm)
    gradient = system.cache.density_diffusion_normalized_density_gradient
    gradient .= gradient[:, perm]

    return system
end

@propagate_inbounds function add_density_diffusion(drho_particle,
                                                   density_diffusion::AbstractDensityDiffusion,
                                                   particle_system::Union{AbstractFluidSystem,
                                                                          OpenBoundarySystem{<:BoundaryModelDynamicalPressureZhang}},
                                                   particle, neighbor, pos_diff,
                                                   distance, m_b, rho_a, rho_b, grad_kernel)
    # Density diffusion terms are all zero for distance zero (see `almostzero`).
    # If `skip_zero_distance` is `true`, we can assume that this function isn't called
    # for distance zero because these neighbors have already been skipped.
    if !skip_zero_distance(particle_system) &&
       distance < almostzero(initial_smoothing_length(particle_system))
        return drho_particle
    end

    # Since this is one of the most performance critical functions, using fast divisions
    # here gives a significant speedup on GPUs.
    # See the docs page "Development" for more details on `div_fast`.
    volume_b = div_fast(m_b, rho_b)
    psi = density_diffusion_psi(density_diffusion, rho_a, rho_b, pos_diff, distance,
                                particle_system, particle, neighbor)
    density_diffusion_term = volume_b * dot(psi, grad_kernel)

    smoothing_length_avg = (smoothing_length(particle_system, particle) +
                            smoothing_length(particle_system, neighbor)) / 2

    (; delta) = density_diffusion
    sound_speed = system_sound_speed(particle_system)
    drho_particle += delta * smoothing_length_avg * sound_speed * density_diffusion_term

    return drho_particle
end

# Density diffusion `nothing` or interaction other than fluid-fluid
@inline function add_density_diffusion(drho_particle, density_diffusion,
                                       particle_system, particle, neighbor, pos_diff,
                                       distance, m_b, rho_a, rho_b, grad_kernel)
    return drho_particle
end
