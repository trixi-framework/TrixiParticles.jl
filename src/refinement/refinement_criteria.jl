abstract type AbstractRefinementCriterion end

"""
    SpatialRefinementCriterion()

Refinement criterion that sets the target spacing of fluid particles near boundaries
to the particle spacing of the boundary.
A fluid particle is near a boundary if a boundary particle is within the compact support
of the fluid particle or of the boundary particle.
This applies to `WallBoundarySystem`s, `TotalLagrangianSPHSystem`s, `RigidBodySystem`s
and `OpenBoundarySystem`s. The particle spacing of the boundary is
`particle_spacing(boundary_system, particle)`, which must be positive.
For `OpenBoundarySystem`s, the per-particle spacing is clamped to
`[min_spacing, max_spacing]` of the [`ParticleRefinement`](@ref) so that split fluid
children entering an outflow zone cannot trigger a runaway splitting cascade.
For walls and structures, the spacing must be within that range.

!!! warning "Boundary interfaces"
    Walls and open boundaries that meet should have the same spacing, and fluid next to
    a wall should not be finer than the wall. Mismatched spacings can place fluid inside
    the wall during splitting or refinement shifting, or cause excess inflow. The splitting
    check measures distance to boundary particles, so it does not catch every child placed
    behind the wall surface.
"""
struct SpatialRefinementCriterion <: AbstractRefinementCriterion end

"""
    SolutionRefinementCriterion(target_spacing)

Refinement criterion that sets the target spacing of fluid particles based on the solution.
The function `target_spacing(system, particle, v, u)` returns the requested target
spacing of `particle`, where `system` is the fluid system and `v` and `u` are its velocity
and coordinate arrays (as returned by `wrap_v` and `wrap_u`; the first `ndims` rows of `u`
are the coordinates, e.g., `u[1, particle]` is the x-coordinate). The spacing is converted
to `eltype(system)`. The criterion is only active where the requested spacing is smaller
than `max_spacing` of the [`ParticleRefinement`](@ref).

# Example
Request the spacing `0.01` in the region `x < 0.5`:
```julia
function region_target_spacing(system, particle, v, u)
    ELTYPE = eltype(system)
    return u[1, particle] < 0.5 ? convert(ELTYPE, 0.01) : typemax(ELTYPE)
end

region_criterion = SolutionRefinementCriterion(region_target_spacing)
```

A solution criterion acts as an upper bound on the target spacing (applied after
[`update_target_spacing!`](@ref)) and does not apply to particles near boundaries
(see [`SpatialRefinementCriterion`](@ref)). Particles finer than the requested spacing can
still coarsen smoothly up to it. With multiple solution criteria, the smallest requested
spacing is used.

!!! note "GPU"
    The function is called for all particles in parallel, which is a GPU kernel when
    running on a GPU. Then, it must not allocate or throw, and it should not compute
    in `Float64` when the simulation uses `Float32`.
    It must also not read non-constant global variables, which is easy to miss in
    a script. Capture them in a `let` block instead:
    ```julia
    criterion_function = let refined_spacing = refined_spacing
        (system, particle, v, u) -> refined_spacing
    end
    ```
"""
struct SolutionRefinementCriterion{F} <: AbstractRefinementCriterion
    target_spacing::F
end

@doc raw"""
    VorticityRefinementCriterion(; relative_threshold=0.05, absolute_threshold=0.01,
                                 target_spacing=nothing, outlet_cutoff=0.9,
                                 flow_direction=nothing)

Refinement criterion based on the solution that refines fluid particles in regions of high
vorticity (solution adaptivity in [Haftu et al. (2022)](@cite Haftu2022)).

The vorticity ``\omega_a = \nabla \times v_a`` of each particle is computed as
```math
\omega_a = \sum_b \frac{m_b}{\rho_b} \nabla W_{ab} \times (v_b - v_a)
```
with the symmetric kernel gradient ``\nabla W_{ab}``.
The smoothed vorticity of a particle is the largest vorticity magnitude in its
neighborhood, ``w_a = \max_b |\omega_b|``, including the particle itself.
With ``\omega_{\max} = \max_a |\omega_a|`` (which equals ``\max_a w_a``), a particle is
refined to `target_spacing` if
```math
w_a > \max(\text{relative\_threshold} \cdot \omega_{\max}, \text{absolute\_threshold}).
```

As a solution criterion, it acts as an upper bound on the target spacing (applied after
[`update_target_spacing!`](@ref)), and particles finer than `target_spacing` can still
coarsen smoothly up to it. When [`SpatialRefinementCriterion`](@ref) is also in
`refinement_criteria`, particles near boundaries keep the boundary spacing and this
criterion does not apply to them; if `VorticityRefinementCriterion` is used alone, it
applies everywhere.
The vorticity is only computed when the refinement runs.

# Keywords
- `relative_threshold=0.05`: Refine where the smoothed vorticity exceeds this fraction of
                             the largest vorticity in the system (5 % in
                             [Haftu et al. (2022)](@cite Haftu2022)).
- `absolute_threshold=0.01`: Lower bound for the threshold, so that the criterion does not
                             refine a (nearly) resting fluid. The value has the unit of
                             the vorticity (1/s), so it depends on the flow.
- `target_spacing=nothing`: Target spacing of the refined particles.
                            The default is `min_spacing` of the [`ParticleRefinement`](@ref).
- `outlet_cutoff=0.9`: Only refine particles in the first fraction `outlet_cutoff` of the
                       initial fluid along `flow_direction`, that is, particles with
                       ``s < s_{\min} + \text{outlet\_cutoff} \, (s_{\max} - s_{\min})``,
                       where ``s = x \cdot d`` is the position along the flow direction
                       ``d`` and ``s_{\min}``, ``s_{\max}`` are the smallest and largest
                       ``s`` of the initial fluid. This avoids refining vortices that are
                       about to leave the domain. Pass `nothing` to refine everywhere.
- `flow_direction=nothing`: Direction of the flow for `outlet_cutoff`, e.g., `(1.0, 0.0)`.
                            The default is the positive x-direction.
                            The vector does not need to be normalized.

# Examples
```julia
refinement_criteria = (SpatialRefinementCriterion(),
                       VorticityRefinementCriterion(flow_direction=(1.0, 0.0)))
```
"""
struct VorticityRefinementCriterion{ELTYPE, TS, OC, FD} <: AbstractRefinementCriterion
    relative_threshold :: ELTYPE
    absolute_threshold :: ELTYPE
    target_spacing     :: TS     # `nothing` for `min_spacing`
    outlet_cutoff      :: OC     # `nothing` to refine everywhere
    flow_direction     :: FD     # `nothing` for the positive x-direction
end

function VorticityRefinementCriterion(; relative_threshold=0.05, absolute_threshold=0.01,
                                      target_spacing=nothing, outlet_cutoff=0.9,
                                      flow_direction=nothing)
    if relative_threshold < 0
        throw(ArgumentError("`relative_threshold` must be non-negative"))
    end

    if absolute_threshold < 0
        throw(ArgumentError("`absolute_threshold` must be non-negative"))
    end

    if !isnothing(target_spacing) && !(target_spacing > 0)
        throw(ArgumentError("`target_spacing` must be positive"))
    end

    if !isnothing(outlet_cutoff) && !(0 < outlet_cutoff <= 1)
        throw(ArgumentError("`outlet_cutoff` must be in `(0, 1]`"))
    end

    relative_threshold, absolute_threshold = promote(relative_threshold,
                                                     absolute_threshold)

    if !isnothing(flow_direction)
        if iszero(norm(flow_direction))
            throw(ArgumentError("`flow_direction` must not be zero"))
        end

        # Store an immutable copy, so that the criterion can be used on GPUs
        flow_direction = Tuple(flow_direction)
    end

    return VorticityRefinementCriterion(relative_threshold, absolute_threshold,
                                        target_spacing, outlet_cutoff, flow_direction)
end

# Set the target spacing of the particles in the regions of the refinement criteria
# (Alg. 4 in Haftu et al.).
@inline apply_refinement_criteria!(system, v_ode, u_ode, semi) = system

@inline function apply_refinement_criteria!(system::AbstractFluidSystem, v_ode, u_ode, semi)
    return apply_refinement_criteria!(system, get_refinement(system), v_ode, u_ode, semi)
end

@inline apply_refinement_criteria!(system, ::Nothing, v_ode, u_ode, semi) = system

function apply_refinement_criteria!(system, refinement, v_ode, u_ode, semi)
    apply_spatial_criteria!(system, refinement, v_ode, u_ode, semi)
    apply_solution_criteria!(system, refinement, v_ode, u_ode, semi)

    return system
end

@inline apply_spatial_criteria!(system, v_ode, u_ode, semi) = system

@inline function apply_spatial_criteria!(system::AbstractFluidSystem, v_ode, u_ode, semi)
    return apply_spatial_criteria!(system, get_refinement(system), v_ode, u_ode, semi)
end

@inline apply_spatial_criteria!(system, ::Nothing, v_ode, u_ode, semi) = system

function apply_spatial_criteria!(system, refinement, v_ode, u_ode, semi)
    (; refinement_criteria) = refinement

    # The target spacing persists between refinement calls and is not reset here.
    # Only reset which particles are fixed by spatial criteria in this call.
    set_zero!(system.cache.is_fixed)

    spatial_criteria = filter(criterion -> criterion isa SpatialRefinementCriterion,
                              refinement_criteria)

    if !isempty(spatial_criteria)
        foreach_system(semi) do neighbor_system
            apply_spatial_criterion!(system, neighbor_system, v_ode, u_ode, semi)
        end
    end

    return system
end

@inline apply_spatial_criterion!(system, neighbor_system, v_ode, u_ode, semi) = system

@propagate_inbounds function spatial_neighbor_spacing(_, neighbor_system, neighbor)
    return boundary_particle_spacing(neighbor_system, neighbor)
end

@propagate_inbounds function spatial_neighbor_spacing(refinement,
                                                      neighbor_system::OpenBoundarySystem,
                                                      neighbor)
    return clamp(particle_spacing(neighbor_system, neighbor),
                 refinement.min_spacing, refinement.max_spacing)
end

function apply_spatial_criterion!(system,
                                  neighbor_system::Union{WallBoundarySystem,
                                                         TotalLagrangianSPHSystem,
                                                         RigidBodySystem,
                                                         OpenBoundarySystem},
                                  v_ode, u_ode, semi)
    (; target_spacing, is_fixed) = system.cache
    refinement = get_refinement(system)

    u = wrap_u(u_ode, system, semi)
    u_neighbor = wrap_u(u_ode, neighbor_system, semi)
    system_coords = current_coordinates(u, system)
    neighbor_coords = current_coordinates(u_neighbor, neighbor_system)

    foreach_point_neighbor(system, neighbor_system, system_coords, neighbor_coords, semi;
                           points=each_integrated_particle(system)) do particle, neighbor,
                                                                       _, distance
        # Not `initial_condition.particle_spacing`: a `RigidBodySystem` overrides it,
        # and `OpenBoundarySystem` uses per-particle spacing clamped to `[min, max]`.
        # Convert it, so that a `Float64` boundary does not promote a `Float32` fluid.
        neighbor_spacing = convert(eltype(system),
                                   @inbounds spatial_neighbor_spacing(refinement,
                                                                      neighbor_system,
                                                                      neighbor))

        # The first boundary in this call overwrites the target spacing of the previous
        # call, further boundaries can only decrease it (`MarkBoundary` in the code
        # of Haftu et al.). Note that each thread only writes to its own `particle`.
        if @inbounds is_fixed[particle]
            @inbounds target_spacing[particle] = min(target_spacing[particle],
                                                     neighbor_spacing)
        else
            @inbounds target_spacing[particle] = neighbor_spacing
            @inbounds is_fixed[particle] = true
        end
    end

    return system
end

@inline apply_solution_criteria!(system, v_ode, u_ode, semi) = system

@inline function apply_solution_criteria!(system::AbstractFluidSystem, v_ode, u_ode, semi)
    return apply_solution_criteria!(system, get_refinement(system), v_ode, u_ode, semi)
end

@inline apply_solution_criteria!(system, ::Nothing, v_ode, u_ode, semi) = system

function apply_solution_criteria!(system, refinement::ParticleRefinement, v_ode, u_ode,
                                  semi)
    solution_criteria = filter(criterion -> !(criterion isa SpatialRefinementCriterion),
                               refinement.refinement_criteria)
    isempty(solution_criteria) && return system

    return apply_solution_criteria!(system, solution_criteria, v_ode, u_ode, semi)
end

function apply_solution_criteria!(system, solution_criteria, v_ode, u_ode, semi)
    (; target_spacing, is_fixed) = system.cache
    (; max_spacing) = get_refinement(system)

    v = wrap_v(v_ode, system, semi)
    u = wrap_u(u_ode, system, semi)

    # Compute the vorticity once if any `VorticityRefinementCriterion` is present
    if any(c -> c isa VorticityRefinementCriterion, solution_criteria)
        compute_vorticity!(system, v_ode, u_ode, semi)
        smooth_vorticity!(system, u_ode, semi)
    end

    # Compute the data that the criteria need for all particles, like the vorticity
    criteria_data = map(solution_criteria) do criterion
        return prepare_refinement_criterion!(criterion, system, v_ode, u_ode, semi)
    end

    @threaded semi for particle in each_integrated_particle(system)
        # Particles near boundaries keep the boundary spacing
        # (`SolutionAdaptive` in the code of Haftu et al.).
        # `each_integrated_particle` only returns particles that are in bounds.
        (@inbounds is_fixed[particle]) && return

        requested_spacings = map(solution_criteria, criteria_data) do criterion, data
            return @inbounds requested_target_spacing(criterion, data, system, particle,
                                                      v, u)
        end
        requested_spacing = reduce(min, requested_spacings)

        # The criteria are only active where they request a spacing below `max_spacing`
        requested_spacing < max_spacing || return

        # A solution criterion acts as an upper bound on the target spacing without
        # fixing `is_fixed`, so finer particles can still coarsen up to it.
        @inbounds target_spacing[particle] = min(target_spacing[particle],
                                                 requested_spacing)
    end

    return system
end

# Returns the data that `requested_target_spacing` needs for all particles
@inline prepare_refinement_criterion!(criterion, system, v_ode, u_ode, semi) = nothing

@inline function requested_target_spacing(criterion::SolutionRefinementCriterion, data,
                                          system, particle, v, u)
    # Convert the spacing, so that a `Float64` value does not promote a `Float32` simulation
    spacing = criterion.target_spacing(system, particle, v, u)

    return convert(eltype(system), spacing)
end

function prepare_refinement_criterion!(criterion::VorticityRefinementCriterion, system,
                                       v_ode, u_ode, semi)
    (; relative_threshold, absolute_threshold, outlet_cutoff) = criterion
    (; smoothed_vorticity) = system.cache
    ELTYPE = eltype(system)

    # Every particle is its own neighbor in `smooth_vorticity!`, so the largest smoothed
    # vorticity is the largest vorticity magnitude. Inactive particles have zero vorticity.
    # Note that the code of Haftu et al. uses the largest signed vorticity
    # (`numpy.max(dst.vor)` in `SmoothedVorticity`), which is too small for a flow
    # with mostly negative vorticity.
    vorticity_max = maximum(smoothed_vorticity)
    threshold = max(convert(ELTYPE, relative_threshold) * vorticity_max,
                    convert(ELTYPE, absolute_threshold))

    flow_direction = flow_direction_vector(criterion.flow_direction, system)
    outlet_position = outlet_position_along_flow(outlet_cutoff, flow_direction, system)
    spacing = vorticity_target_spacing(criterion.target_spacing, system)

    return (; threshold, flow_direction, outlet_position, target_spacing=spacing)
end

@propagate_inbounds function requested_target_spacing(::VorticityRefinementCriterion, data,
                                                      system, particle, v, u)
    (; threshold, flow_direction, outlet_position, target_spacing) = data
    (; smoothed_vorticity) = system.cache

    # `apply_solution_criteria!` only passes particles that are in bounds
    x = current_coords(u, system, particle)
    if smoothed_vorticity[particle] > threshold &&
       dot(x, flow_direction) < outlet_position
        return target_spacing
    end

    return typemax(eltype(system))
end

@inline function vorticity_target_spacing(::Nothing, system)
    return get_refinement(system).min_spacing
end

@inline function vorticity_target_spacing(target_spacing, system)
    return convert(eltype(system), target_spacing)
end

# The default flow direction is the positive x-direction
@inline function flow_direction_vector(::Nothing, system)
    ELTYPE = eltype(system)

    return SVector(ntuple(i -> i == 1 ? one(ELTYPE) : zero(ELTYPE), Val(ndims(system))))
end

@inline function flow_direction_vector(flow_direction, system)
    return normalize(SVector{ndims(system), eltype(system)}(flow_direction))
end

@inline function outlet_position_along_flow(::Nothing, flow_direction, system)
    return typemax(eltype(system))
end

# Position of the outlet cutoff along the flow direction, as the fraction `outlet_cutoff`
# of the extent of the initial fluid along the flow direction.
# Note that this differs from the code of Haftu et al. (`xmax=0.9*xmax` in
# `AdaptiveResolutionVacondioNoBG`), which uses the fraction of the largest x-coordinate
# of the initial fluid. Both agree for a fluid that starts at `x = 0`. The fraction of the
# largest coordinate does not work for a fluid that does not start at zero, e.g.,
# for a flow in negative x-direction, where all coordinates along the flow are negative.
function outlet_position_along_flow(outlet_cutoff, flow_direction, system)
    (; initial_condition) = system

    # With a `SystemBuffer`, the buffer particles are appended to the initial condition
    # (see `allocate_buffer`) and placed far away from the domain, so skip them
    n_buffer = isnothing(buffer(system)) ? 0 : buffer(system).buffer_size
    n_initial = nparticles(initial_condition) - n_buffer
    coordinates = view(initial_condition.coordinates, :, 1:n_initial)

    # Position of the initial fluid particles along the flow direction
    position_along_flow = vec(transpose(coordinates) * flow_direction)
    position_min = minimum(position_along_flow)
    position_max = maximum(position_along_flow)

    return convert(eltype(system),
                   position_min + outlet_cutoff * (position_max - position_min))
end

function check_refinement_criteria(system, refinement)
    for criterion in refinement.refinement_criteria
        if criterion isa VorticityRefinementCriterion &&
           !isnothing(criterion.flow_direction)
            if length(criterion.flow_direction) != ndims(system)
                throw(ArgumentError("`flow_direction` must have length $(ndims(system)) " *
                                    "for a $(ndims(system))D simulation"))
            end
        end
    end

    return system
end

# The vorticity is a scalar in 2D and a vector in 3D
@inline n_vorticity_components(NDIMS) = NDIMS == 3 ? 3 : 1

# Compute the vorticity of all active particles
# (`Vorticity` in the code of Haftu et al.).
function compute_vorticity!(system, v_ode, u_ode, semi)
    set_zero!(system.cache.vorticity)

    # Ensure `SummationDensity` caches are populated even on direct `refinement!` calls
    # or startup rounds 2..n (where `shift_particles!` did not recompute density).
    foreach_system(semi) do neighbor_system
        if neighbor_system isa AbstractFluidSystem
            u_neighbor = wrap_u(u_ode, neighbor_system, semi)
            compute_density!(neighbor_system, u_neighbor, u_ode, semi,
                             neighbor_system.density_calculator)
        end
    end

    # As in the code of Haftu et al. (`Vorticity` with `sources=fluids_with_io`),
    # walls and structures do not contribute to the vorticity, only fluids and open
    # boundaries. With the wall particles, the vorticity near no-slip walls would include
    # the wall shear and dominate the largest vorticity, so that the relative threshold
    # would refine less of the flow away from the walls.
    # The particles near walls are refined by the `SpatialRefinementCriterion` instead.
    foreach_system(semi) do neighbor_system
        add_vorticity!(system, neighbor_system, v_ode, u_ode, semi)
    end

    return system
end

@inline add_vorticity!(system, neighbor_system, v_ode, u_ode, semi) = system

function add_vorticity!(system,
                        neighbor_system::Union{AbstractFluidSystem, OpenBoundarySystem},
                        v_ode, u_ode, semi)
    (; vorticity) = system.cache
    n_components = Val(n_vorticity_components(ndims(system)))

    v = wrap_v(v_ode, system, semi)
    u = wrap_u(u_ode, system, semi)
    v_neighbor = wrap_v(v_ode, neighbor_system, semi)
    u_neighbor = wrap_u(u_ode, neighbor_system, semi)
    system_coords = current_coordinates(u, system)
    neighbor_coords = current_coordinates(u_neighbor, neighbor_system)

    # Each thread only writes to its own `particle`
    foreach_point_neighbor(system, neighbor_system, system_coords, neighbor_coords, semi;
                           points=each_integrated_particle(system)) do particle, neighbor,
                                                                       pos_diff, distance
        # Skip the particle itself and neighbors with (almost) the same position,
        # where the kernel gradient would divide by zero (see `almostzero`)
        distance < almostzero(@inbounds smoothing_length(system, particle)) && return

        # The average of the gradients with both smoothing lengths,
        # as in the code of Haftu et al.
        grad_kernel = @inbounds symmetric_kernel_grad(system, neighbor_system, pos_diff,
                                                      distance, particle, neighbor)

        m_b = @inbounds hydrodynamic_mass(neighbor_system, neighbor)
        rho_b = @inbounds current_density(v_neighbor, neighbor_system, neighbor)
        v_a = @inbounds current_velocity(v, system, particle)
        v_b = @inbounds current_velocity(v_neighbor, neighbor_system, neighbor)

        vorticity_ = m_b / rho_b * vorticity_kernel_cross(grad_kernel, v_b - v_a)

        @inbounds add_vorticity_vector!(vorticity, vorticity_, particle, n_components)
    end

    return system
end

# `∇W × (v_b - v_a)` for `∇ × v`. In 2D, only the z-component.
@inline function vorticity_kernel_cross(grad_kernel::SVector{2}, v_diff)
    return SVector(grad_kernel[1] * v_diff[2] - grad_kernel[2] * v_diff[1])
end

@inline function vorticity_kernel_cross(grad_kernel::SVector{3}, v_diff)
    return cross(grad_kernel, v_diff)
end

@propagate_inbounds function vorticity_vector(vorticity, particle, ::Val{N}) where {N}
    return SVector(ntuple(i -> vorticity[(particle - 1) * N + i], Val(N)))
end

@propagate_inbounds function add_vorticity_vector!(vorticity, val, particle,
                                                   ::Val{N}) where {N}
    for i in 1:N
        vorticity[(particle - 1) * N + i] += val[i]
    end

    return vorticity
end

@propagate_inbounds function vorticity_magnitude(vorticity, particle,
                                                 n_components::Val)
    return norm(vorticity_vector(vorticity, particle, n_components))
end

# The largest vorticity magnitude in the neighborhood of each active particle,
# including the particle itself (`SmoothedVorticity` in the code of Haftu et al.).
# Only the particles of the same system are considered, as in the code of Haftu et al.
#
# Note that this differs from `SmoothedVorticity` in `no_bg.py` of Haftu et al.,
# which overwrites `vor_max` for every neighbor instead of taking the maximum, so that
# its result is `max(ω_a, |ω_b|)` with the last neighbor `b`. This implements the intended
# maximum over all neighbors, as in `SmoothedVorticity` in `adapt.py`.
function smooth_vorticity!(system, u_ode, semi)
    (; vorticity, smoothed_vorticity) = system.cache
    n_components = Val(n_vorticity_components(ndims(system)))

    # Inactive particles keep zero vorticity
    set_zero!(smoothed_vorticity)

    u = wrap_u(u_ode, system, semi)
    system_coords = current_coordinates(u, system)
    neighborhood_search = get_neighborhood_search(system, semi)
    backend = semi.parallelization_backend
    init = zero(eltype(system))

    @threaded semi for particle in each_integrated_particle(system)
        smoothed_vorticity_ = @inbounds mapreduce_neighbor(max, system_coords,
                                                           system_coords,
                                                           neighborhood_search, backend,
                                                           particle;
                                                           init) do particle, neighbor,
                                                                    _, distance
            # Only neighbors within the compact support of the pair count.
            # The neighborhood search makes sure that `particle` and `neighbor` are
            # in bounds.
            (@inbounds pair_in_support(system, system, particle, neighbor,
                                       distance)) || return init

            return @inbounds vorticity_magnitude(vorticity, neighbor, n_components)
        end

        # `each_integrated_particle` only returns particles that are in bounds
        @inbounds smoothed_vorticity[particle] = smoothed_vorticity_
    end

    return system
end

# The particle spacing of a boundary particle used by `check_boundary_spacing`:
# `particle_spacing(system, particle)`.
# For `OpenBoundarySystem`, `check_boundary_spacing` validates the zone spacing
# (without requiring a `ParticleRefinement`), whereas `apply_spatial_criterion!` uses
# `spatial_neighbor_spacing` for the clamped per-particle spacing.
@inline boundary_particle_spacing(system, particle) = particle_spacing(system, particle)

@inline function boundary_particle_spacing(system::OpenBoundarySystem, particle)
    return system.initial_condition.particle_spacing
end

# A boundary without a positive particle spacing (e.g., an initial condition without a
# spacing, which stores `-1`) would give a target spacing that is not positive
# (`SpatialRefinementCriterion`) and switch off the boundary rule of the splitting.
function check_boundary_spacing(systems)
    foreach_system(systems) do system
        if system isa Union{WallBoundarySystem, TotalLagrangianSPHSystem,
                 RigidBodySystem, OpenBoundarySystem} &&
           nparticles(system) > 0 &&
           !(boundary_particle_spacing(system, 1) > 0)
            throw(ArgumentError("particle refinement needs the particle " *
                                "spacing of the boundary, but the system " *
                                "`$(nameof(typeof(system)))` has the particle spacing " *
                                "$(boundary_particle_spacing(system, 1)). Pass `particle_spacing` " *
                                "to the `InitialCondition` of the boundary."))
        end
    end

    return nothing
end

function check_spatial_boundary_spacing(refinement, systems)
    any(c -> c isa SpatialRefinementCriterion, refinement.refinement_criteria) || return nothing

    (; min_spacing, max_spacing) = refinement
    tolerance = sqrt(eps(typeof(min_spacing)))
    foreach_system(systems) do system
        system isa Union{WallBoundarySystem, TotalLagrangianSPHSystem, RigidBodySystem} || return
        nparticles(system) > 0 || return

        spacing = particle_spacing(system, 1)
        if !(min_spacing * (1 - tolerance) <= spacing <= max_spacing * (1 + tolerance))
            throw(ArgumentError("the particle spacing $spacing of the " *
                                "`$(nameof(typeof(system)))` must be between " *
                                "`min_spacing` = $min_spacing and `max_spacing` = " *
                                "$max_spacing when using `SpatialRefinementCriterion`."))
        end
    end

    return nothing
end
