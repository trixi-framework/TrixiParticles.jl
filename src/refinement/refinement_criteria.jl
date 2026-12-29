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

function apply_spatial_criterion!(system,
                                  neighbor_system::Union{WallBoundarySystem,
                                                         TotalLagrangianSPHSystem,
                                                         RigidBodySystem,
                                                         OpenBoundarySystem},
                                  v_ode, u_ode, semi)
    (; target_spacing, is_fixed) = system.cache

    u = wrap_u(u_ode, system, semi)
    u_neighbor = wrap_u(u_ode, neighbor_system, semi)
    system_coords = current_coordinates(u, system)
    neighbor_coords = current_coordinates(u_neighbor, neighbor_system)

    foreach_point_neighbor(system, neighbor_system, system_coords, neighbor_coords, semi;
                           points=each_integrated_particle(system)) do particle, neighbor,
                                                                       _, distance
        # Only boundary particles within the compact support of the pair count.
        # The neighborhood search can also return pairs that are further apart.
        # The neighborhood search makes sure that `particle` and `neighbor` are in bounds.
        (@inbounds pair_in_support(system, neighbor_system, particle, neighbor,
                                   distance)) || return

        # Not `initial_condition.particle_spacing`: a `RigidBodySystem` overrides it,
        # and it is `-1` for an initial condition without a spacing.
        # Convert it, so that a `Float64` boundary does not promote a `Float32` fluid.
        neighbor_spacing = convert(eltype(system),
                                   @inbounds boundary_particle_spacing(neighbor_system,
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
    solution_criteria = filter(criterion -> criterion isa SolutionRefinementCriterion,
                               refinement.refinement_criteria)
    isempty(solution_criteria) && return system

    return apply_solution_criteria!(system, solution_criteria, v_ode, u_ode, semi)
end

function apply_solution_criteria!(system, solution_criteria, v_ode, u_ode, semi)
    (; target_spacing, is_fixed) = system.cache
    (; max_spacing) = get_refinement(system)

    v = wrap_v(v_ode, system, semi)
    u = wrap_u(u_ode, system, semi)

    @threaded semi for particle in each_integrated_particle(system)
        # Particles near boundaries keep the boundary spacing
        # (`SolutionAdaptive` in the code of Haftu et al.).
        # `each_integrated_particle` only returns particles that are in bounds.
        (@inbounds is_fixed[particle]) && return

        requested_spacing = mapreduce(min, solution_criteria) do criterion
            return requested_target_spacing(criterion, system, particle, v, u)
        end

        # The criteria are only active where they request a spacing below `max_spacing`
        requested_spacing < max_spacing || return

        # A solution criterion acts as an upper bound on the target spacing without
        # fixing `is_fixed`, so finer particles can still coarsen up to it.
        @inbounds target_spacing[particle] = min(target_spacing[particle],
                                                 requested_spacing)
    end

    return system
end

@inline function requested_target_spacing(criterion::SolutionRefinementCriterion, system,
                                          particle, v, u)
    # Convert the spacing, so that a `Float64` value does not promote a `Float32` simulation
    spacing = criterion.target_spacing(system, particle, v, u)

    return convert(eltype(system), spacing)
end

# The particle spacing of a boundary particle: `particle_spacing(system, particle)`.
# The particles of an `OpenBoundarySystem` are fluid particles that entered the zone,
# so the system does not define their spacing. Use the spacing of the zone.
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
