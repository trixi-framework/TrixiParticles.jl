# === PointNeighbors integration ===
# Loop over all pairs of particles and neighbors within the kernel cutoff.
# `f(particle, neighbor, pos_diff, distance)` is called for every particle-neighbor pair.
# By default, loop over `eachparticle(system)`.
@inline function PointNeighbors.foreach_point_neighbor(f::F, system::AbstractSystem,
                                                       neighbor_system::AbstractSystem,
                                                       system_coords, neighbor_coords, semi;
                                                       points=eachparticle(system),
                                                       parallelization_backend=semi.parallelization_backend) where {F}
    neighborhood_search = get_neighborhood_search(system, neighbor_system, semi)
    foreach_point_neighbor_impl(f,
                                Val(has_variable_smoothing_length(system,
                                                                  neighbor_system)),
                                system, neighbor_system, system_coords,
                                neighbor_coords, neighborhood_search;
                                points, parallelization_backend)
end

@inline function foreach_point_neighbor_impl(f::F, ::Val{false}, system, neighbor_system,
                                             system_coords, neighbor_coords,
                                             neighborhood_search; points,
                                             parallelization_backend) where {F}
    foreach_point_neighbor(f, system_coords, neighbor_coords, neighborhood_search;
                           points, parallelization_backend)
end

# With variable smoothing lengths, `GridNeighborhoodSearch` uses a uniform search radius
# (the compact support of the largest smoothing length), so pairs outside the larger of
# both compact supports must be skipped.
@inline function foreach_point_neighbor_impl(f::F, ::Val{true}, system, neighbor_system,
                                             system_coords, neighbor_coords,
                                             neighborhood_search; points,
                                             parallelization_backend) where {F}
    f_ = skip_unsupported_pairs(f, system, neighbor_system, nothing)
    foreach_point_neighbor(f_, system_coords, neighbor_coords, neighborhood_search;
                           points, parallelization_backend)
end

deactivate_out_of_bounds_particles!(system, buffer, nhs, v_ode, u_ode, semi) = system

function deactivate_out_of_bounds_particles!(system, buffer::SystemBuffer,
                                             nhs::GridNeighborhoodSearch, v_ode, u_ode,
                                             semi)
    deactivate_out_of_bounds_particles!(system, buffer, nhs, nhs.cell_list, v_ode, u_ode,
                                        semi)
end

function deactivate_out_of_bounds_particles!(system, buffer, nhs, cell_list, v_ode, u_ode,
                                             semi)
    return system
end

# `GridNeighborhoodSearch` with a `FullGridCellList` requires a bounding box.
# This function deactivates particles that move outside the bounding box to prevent
# simulation crashes.
# Note that deactivating particles is only possible in combination with a 'SystemBuffer'.
function deactivate_out_of_bounds_particles!(system, ::SystemBuffer, nhs,
                                             cell_list::FullGridCellList, v_ode, u_ode,
                                             semi)
    u = wrap_u(u_ode, system, semi)
    v = wrap_v(v_ode, system, semi)

    @trixi_timeit timer() "deactivate out of bounds particle" begin
        @threaded semi for particle in each_integrated_particle(system)
            particle_position = current_coords(u, system, particle)
            cell = PointNeighbors.cell_coords(particle_position, nhs)

            # This is the same code as is used in PointNeighbors.jl in `check_cell_bounds`.
            # It tests that particles are inside the inner grid (without the padding layer for neighbor query).
            if !all(cell[i] in 2:(size(cell_list.linear_indices, i) - 1)
                    for i in eachindex(cell))
                deactivate_particle!(system, particle, v, u)
            end
        end

        if count(system.buffer.active_particle) != system.buffer.active_particle_count[]
            update_system_buffer!(system.buffer)
        end
    end

    return system
end

@propagate_inbounds function foreach_neighbor(f, system_coords, neighbor_coords,
                                              neighborhood_search, backend, particle)
    PointNeighbors.foreach_neighbor(f, system_coords, neighbor_coords,
                                    neighborhood_search, particle)
end

@propagate_inbounds function mapreduce_neighbor(f, op, system_coords, neighbor_coords,
                                                neighborhood_search, backend, particle;
                                                init)
    PointNeighbors.mapreduce_neighbor(f, op, system_coords, neighbor_coords,
                                      neighborhood_search, particle; init)
end

# We cannot dispatch by `AbstractGPUArray` because this is called from within
# a kernel, where the arrays are device arrays (like `CuDeviceArray`),
# which are not `AbstractGPUArray`s.
@inline function foreach_neighbor(f, system_coords, neighbor_coords, neighborhood_search,
                                  backend::KernelAbstractions.GPU, particle)
    # On GPUs, remove all bounds checks for maximum performance.
    # Note that this is not safe if the neighborhood search was not initialized correctly.
    # For example, this is unsafe when benchmarking `interact!` with the wrong NHS.
    PointNeighbors.foreach_neighbor_unsafe(f, system_coords, neighbor_coords,
                                           neighborhood_search, particle)
end

@inline function mapreduce_neighbor(f, op, system_coords, neighbor_coords,
                                    neighborhood_search,
                                    backend::KernelAbstractions.GPU, particle; init)
    # On GPUs, remove all bounds checks for maximum performance.
    # Note that this is not safe if the neighborhood search was not initialized correctly.
    # For example, this is unsafe when benchmarking `interact!` with the wrong NHS.
    PointNeighbors.mapreduce_neighbor_unsafe(f, op, system_coords, neighbor_coords,
                                             neighborhood_search, particle; init)
end

# === Compact support selection ===
# -- Generic
@inline compact_support(system, neighbor) = search_compact_support(system)

# The compact support of a system without its neighbors
@inline function search_compact_support(system)
    (; smoothing_kernel) = system

    return compact_support(smoothing_kernel, initial_smoothing_length(system))
end

# -- Fluid systems
# With particle refinement, the compact support of a fluid without its neighbors is
# the compact support of the largest smoothing length a particle can have, since
# the search radius is never changed after the neighborhood search is created.
@inline function search_compact_support(system::AbstractFluidSystem)
    (; smoothing_kernel) = system

    return compact_support(smoothing_kernel, search_smoothing_length(system))
end

@inline function compact_support(system::AbstractFluidSystem, neighbor)
    compact_support_ = search_compact_support(system)

    # Pairs with variable smoothing lengths interact within the compact support of
    # the larger smoothing length (see `pair_in_support`). So when one of both systems
    # has variable smoothing lengths, the search must find all neighbors within
    # the larger of both compact supports, in both directions.
    has_variable_smoothing_length(system, neighbor) || return compact_support_

    return max(compact_support_, pair_compact_support(neighbor))
end

# The largest compact support of a neighbor of a fluid in a pair, from the smoothing length
# that `pair_smoothing_lengths` uses for the neighbor.
# Don't call `compact_support(neighbor, system)` here, which would call the function above
# again when both fluids have variable smoothing lengths.
@inline pair_compact_support(neighbor::AbstractFluidSystem) = search_compact_support(neighbor)

@inline function pair_compact_support(neighbor::Union{TotalLagrangianSPHSystem,
                                                      RigidBodySystem,
                                                      WallBoundarySystem})
    return pair_compact_support(neighbor, neighbor.boundary_model)
end

@inline function pair_compact_support(neighbor, model::BoundaryModelDummyParticles)
    (; smoothing_kernel, smoothing_length) = model

    return compact_support(smoothing_kernel, smoothing_length)
end

# Other neighbors don't have their own smoothing length in a pair with a fluid
# (e.g., `BoundaryModelMonaghanKajtar`, see `pair_smoothing_length`), so the compact
# support of the fluid is enough.
@inline pair_compact_support(neighbor, model) = zero(eltype(neighbor))
@inline pair_compact_support(neighbor) = zero(eltype(neighbor))

# -- Open boundary systems
@inline function compact_support(system::OpenBoundarySystem, neighbor, point)
    # The support of the initial smoothing length of the system (the one of the zone
    # with refinement). Pairs with fluid neighbors use `compact_support(system, neighbor)`.
    return compact_support(system.smoothing_kernel, initial_smoothing_length(system))
end

# Neighbors that are not fluids (e.g., walls) interact with open boundary particles
# with the average of both smoothing lengths. The open boundary particle can carry
# the smoothing length of a fluid particle that left the fluid domain, so the search
# must find all neighbors within the largest compact support the pair can have.
@inline function compact_support(system::OpenBoundarySystem, neighbor)
    compact_support_ = search_compact_support(system)
    has_variable_smoothing_length(system) || return compact_support_

    return max(compact_support_, search_compact_support(system.fluid_system),
               pair_compact_support(neighbor))
end

@inline function compact_support(system::OpenBoundarySystem,
                                 neighbor::AbstractFluidSystem)
    compact_support_ = compact_support(system.smoothing_kernel,
                                       initial_smoothing_length(system))

    # Fluid particles with a variable smoothing length can reach further than the
    # open boundary particles. The open boundary weights its fluid neighbors with the
    # average smoothing length of both particles, so it must find all fluid particles
    # within the compact support of the largest fluid smoothing length.
    # Open boundary particles can also carry the smoothing length of a fluid particle
    # that left the fluid domain.
    has_variable_smoothing_length(neighbor) || return compact_support_

    return max(compact_support_, search_compact_support(neighbor))
end

@inline function compact_support(system::OpenBoundarySystem,
                                 neighbor::AbstractFluidSystem, point)
    # This is also the explicit search radius of the mirroring around the ghost nodes
    return compact_support(system, neighbor)
end

@inline function compact_support(system::OpenBoundarySystem,
                                 neighbor::OpenBoundarySystem)
    # This NHS is never used
    return zero(eltype(system))
end

@inline function compact_support(system::OpenBoundarySystem{<:BoundaryModelDynamicalPressureZhang},
                                 neighbor::OpenBoundarySystem{<:BoundaryModelDynamicalPressureZhang})
    # Use the compact support of the fluid
    return compact_support(system.fluid_system, neighbor.fluid_system)
end

@inline function compact_support(system::OpenBoundarySystem, neighbor::RigidBodySystem)
    # Rigid/open-boundary interactions are currently not modeled.
    return zero(eltype(system))
end

# -- DEM boundaries
@inline function compact_support(system::BoundaryDEMSystem, neighbor::BoundaryDEMSystem)
    # This NHS is never used
    return zero(eltype(system))
end

@inline function compact_support(system::BoundaryDEMSystem, neighbor::DEMSystem)
    # Use the compact support of the DEMSystem
    return compact_support(neighbor, system)
end

# -- TLSPH systems
@inline function compact_support(system::TotalLagrangianSPHSystem,
                                 neighbor::TotalLagrangianSPHSystem)
    (; smoothing_kernel, smoothing_length) = system
    return compact_support(smoothing_kernel, smoothing_length)
end

# -- Boundary models
@inline function compact_support(system::Union{TotalLagrangianSPHSystem,
                                               RigidBodySystem,
                                               WallBoundarySystem},
                                 neighbor)
    return compact_support(system, system.boundary_model, neighbor)
end

@inline function compact_support(system, model::BoundaryModelMonaghanKajtar, neighbor)
    # Use the compact support of the fluid for structure-fluid interaction
    return compact_support(neighbor, system)
end

@inline function compact_support(system, model::BoundaryModelMonaghanKajtar,
                                 neighbor::WallBoundarySystem)
    # This NHS is never used
    return zero(eltype(system))
end

@inline function compact_support(system, model::BoundaryModelDummyParticles, neighbor)
    # TODO: Monaghan-Kajtar BC are using the fluid's compact support for structure-fluid
    # interaction. Dummy particle BC use the model's compact support, which is also used
    # for density summations.
    (; smoothing_kernel, smoothing_length) = model
    compact_support_ = compact_support(smoothing_kernel, smoothing_length)

    # Fluid particles with a variable smoothing length can reach further than the model.
    # Use the larger of both compact supports so that all pairs within the fluid particle's
    # compact support are found.
    has_variable_smoothing_length(neighbor) || return compact_support_

    return max(compact_support_, compact_support(neighbor, system))
end

@inline function compact_support(system::WallBoundarySystem,
                                 model::BoundaryModelDummyParticles,
                                 neighbor::RigidBodySystem{Nothing})
    # Contact-only rigid bodies do not participate in wall-side hydrodynamic passes such as
    # density summation, pressure extrapolation, or correction assembly. Keep the reverse
    # wall->rigid search radius at zero so those updates never query rigid hydrodynamic data.
    return zero(eltype(system))
end

@inline function compact_support(system::RigidBodySystem, ::Nothing, neighbor)
    # Fallback for `compact_support(system, system.boundary_model, neighbor)` in the
    # boundary-model-based path used by rigid-fluid interaction.
    return zero(eltype(system))
end

@inline function compact_support(system::RigidBodySystem,
                                 neighbor::WallBoundarySystem)
    # Rigid-wall contact depends on the rigid contact model, not on the hydrodynamic
    # boundary model used for fluid-structure interaction.
    return compact_support(system, system.contact_model, neighbor)
end

@inline function compact_support(system::RigidBodySystem, contact_model::Nothing,
                                 neighbor::WallBoundarySystem)
    return zero(eltype(system))
end

@inline function compact_support(system::RigidBodySystem,
                                 contact_model::RigidContactModel,
                                 neighbor::WallBoundarySystem)
    return contact_model.contact_distance
end

@inline function compact_support(system::RigidBodySystem, neighbor::RigidBodySystem)
    return compact_support(system.contact_model, system, neighbor.contact_model, neighbor)
end

@inline function compact_support(contact_model, system::RigidBodySystem,
                                 contact_model_neighbor, neighbor::RigidBodySystem)
    return zero(eltype(system))
end

@inline function compact_support(contact_model::RigidContactModel,
                                 system::RigidBodySystem,
                                 neighbor_contact_model::RigidContactModel,
                                 neighbor::RigidBodySystem)
    return max(contact_model.contact_distance, neighbor_contact_model.contact_distance)
end

@inline function compact_support(system::RigidBodySystem, neighbor::OpenBoundarySystem)
    # Rigid/open-boundary interactions are currently not modeled.
    return zero(eltype(system))
end

# === Neighborhood search creation ===
function create_neighborhood_search(neighborhood_search, system, neighbor)
    nhs = copy_neighborhood_search(neighborhood_search, compact_support(system, neighbor),
                                   nparticles(system), nparticles(neighbor))

    # The cells store the particles of `neighbor`, which need a larger capacity
    # when `neighbor` is a fluid with particle refinement.
    return ensure_refinement_cell_capacity(nhs, neighbor, nparticles(system))
end

function create_neighborhood_search(neighborhood_search, system::TotalLagrangianSPHSystem,
                                    neighbor::TotalLagrangianSPHSystem)
    # TLSPH self-interaction is using a specialized neighborhood search
    return copy_neighborhood_search(neighborhood_search, zero(eltype(system)),
                                    nparticles(system), nparticles(neighbor))
end

# === Neighborhood search handlers ===
# Handlers manage how neighborhood searches are stored and retrieved for
# different interacting systems.
abstract type AbstractNHSHandler end

function create_neighborhood_search_handler(::Type{Handler}, neighborhood_search,
                                            systems) where {Handler <: AbstractNHSHandler}
    return Handler(neighborhood_search, systems)
end

function create_neighborhood_search_handler(::Type{Handler}, neighborhood_search::Nothing,
                                            systems) where {Handler <: AbstractNHSHandler}
    # `neighborhood_search = nothing` creates a `TrivialNeighborhoodSearch`.
    nhs = TrivialNeighborhoodSearch{ndims(first(systems))}()
    return Handler(nhs, systems)
end

function create_neighborhood_search_handler(handler, neighborhood_search, systems)
    throw(ArgumentError("`neighborhood_search_handler` must be a handler type, " *
                        "for example `PairsNHSHandler` or `SharedNHSHandler`."))
end

# `neighborhood_search = nothing` creates a `TrivialNeighborhoodSearch`.
function default_neighborhood_search_handler(::Union{Nothing, TrivialNeighborhoodSearch})
    # Prefer the `PairsNHSHandler` for `TrivialNeighborhoodSearch` because it allows for
    # infinite search radius, which the `SharedNHSHandler` does not support.
    return PairsNHSHandler
end

function default_neighborhood_search_handler(neighborhood_search::AbstractNeighborhoodSearch)
    # If the neighborhood search does not require updates when the first system moves,
    # we can query neighbors of arbitrary particles without updating the neighborhood search.
    # In this case, we can use a single neighborhood search per neighbor system,
    # instead of one per pair of systems, which all store the same information.
    if !PointNeighbors.requires_update(neighborhood_search)[1]
        return SharedNHSHandler
    end

    return PairsNHSHandler
end

first_neighborhood_search(searches::AbstractMatrix) = first(searches)
first_neighborhood_search(searches) = first(first(searches))

function neighborhood_search_name(handler::AbstractNHSHandler)
    search = first_neighborhood_search(handler.neighborhood_searches)

    return nameof(typeof(search))
end

"""
    PairsNHSHandler

Neighborhood search handler that stores one neighborhood search for each ordered
pair of systems.

`PairsNHSHandler` is the fully generic handler. Use it for neighborhood search
implementations whose data are tied to the specific pair of systems used during
an update, e.g., [`PrecomputedNeighborhoodSearch`](@ref).
It is compatible with all neighborhood search implementations and is
the default for searches that cannot use [`SharedNHSHandler`](@ref).

# Examples
```jldoctest semi_example; output=false, setup = :(using TrixiParticles; trixi_include(@__MODULE__, joinpath(examples_dir(), "fluid", "hydrostatic_water_column_2d.jl"), sol=nothing); system1 = fluid_system; system2 = boundary_system)
semi = Semidiscretization(system1, system2;
                          neighborhood_search_handler=PairsNHSHandler)

# output
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│ Semidiscretization                                                                               │
│ ══════════════════                                                                               │
│ #spatial dimensions: ………………………… 2                                                                │
│ #systems: ……………………………………………………… 2                                                                │
│ neighborhood search: ………………………… GridNeighborhoodSearch                                           │
│ total #particles: ………………………………… 636                                                              │
│ eltype: …………………………………………………………… Float64                                                          │
│ coordinates eltype: …………………………… Float64                                                          │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
```
"""
struct PairsNHSHandler{NHS} <: AbstractNHSHandler
    neighborhood_searches::NHS
end

function PairsNHSHandler(neighborhood_search::AbstractNeighborhoodSearch, systems)
    searches = [create_neighborhood_search(neighborhood_search, system, neighbor)
                for system in systems, neighbor in systems]

    @assert isconcretetype(eltype(searches)) "neighborhood searches are not type-stable"

    return PairsNHSHandler(searches)
end

function get_neighborhood_search(handler::PairsNHSHandler, system_index, neighbor_index,
                                 search_radius)
    return handler.neighborhood_searches[system_index, neighbor_index]
end

"""
    SharedNHSHandler

Neighborhood search handler optimized for reusable neighborhood searches.

`SharedNHSHandler` stores one neighborhood search for each neighbor system and
required search radius, instead of one search for every ordered pair of systems.
For a query involving `(system, neighbor)`, it selects the stored search for the
neighbor system with a radius large enough for that pair's compact support.

This handler reuses the same neighborhood search for all interactions
that have the same neighbor system and search radius. This is only possible if the
neighborhood search stores information about the neighbor particles only.
For example, a grid-based search can be shared because it stores the neighbor
particles in grid cells and it does not store information about the first particle set.
In contrast, a precomputed neighbor list cannot be shared because its
stored neighbors are tied to the specific query particles used during initialization.

The `SharedNHSHandler` is the default handler for compatible neighborhood search
implementations because it avoids storing and updating redundant neighborhood searches.

!!! warning
    This handler is only compatible with neighborhood searches that can query
    neighbors of arbitrary points in space after an update,
    e.g. [`GridNeighborhoodSearch`](@ref) and [`TrivialNeighborhoodSearch`](@ref).
    [`PrecomputedNeighborhoodSearch`](@ref) is not compatible because it can only
    query neighbors for the particles that were used to update the search.

# Examples
```jldoctest semi_example; output=false, setup = :(using TrixiParticles; trixi_include(@__MODULE__, joinpath(examples_dir(), "fluid", "hydrostatic_water_column_2d.jl"), sol=nothing); system1 = fluid_system; system2 = boundary_system)
semi = Semidiscretization(system1, system2;
                          neighborhood_search=GridNeighborhoodSearch{2}(),
                          neighborhood_search_handler=SharedNHSHandler)

# output
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│ Semidiscretization                                                                               │
│ ══════════════════                                                                               │
│ #spatial dimensions: ………………………… 2                                                                │
│ #systems: ……………………………………………………… 2                                                                │
│ neighborhood search: ………………………… GridNeighborhoodSearch                                           │
│ total #particles: ………………………………… 636                                                              │
│ eltype: …………………………………………………………… Float64                                                          │
│ coordinates eltype: …………………………… Float64                                                          │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
```
"""
struct SharedNHSHandler{SR, NHS} <: AbstractNHSHandler
    search_radii::SR
    neighborhood_searches::NHS
end

function SharedNHSHandler(neighborhood_search::AbstractNeighborhoodSearch, systems)
    if PointNeighbors.requires_update(neighborhood_search)[1]
        throw(ArgumentError("`SharedNHSHandler` is not compatible with neighborhood search " *
                            "implementations that require updates when the first system moves, " *
                            "such as `PrecomputedNeighborhoodSearch`"))
    end

    search_radii = [sort(unique(compact_support(system, neighbor)
                                for system in systems))
                    for neighbor in systems]

    # Shared searches do not store query points.
    # The cells store the particles of `neighbor`, which need a larger capacity
    # when `neighbor` is a fluid with particle refinement.
    searches = [[ensure_refinement_cell_capacity(copy_neighborhood_search(neighborhood_search,
                                                                          search_radius, 0,
                                                                          nparticles(neighbor)),
                                                 neighbor, 0)
                 for search_radius in search_radii[neighbor_index]]
                for (neighbor_index, neighbor) in pairs(systems)]

    searches_are_concrete = isconcretetype(eltype(searches)) &&
                            all(row -> isconcretetype(eltype(row)), searches)
    @assert searches_are_concrete "neighborhood searches are not type-stable"

    return SharedNHSHandler(search_radii, searches)
end

function get_neighborhood_search(handler::SharedNHSHandler, system_index, neighbor_index,
                                 search_radius)
    radii = handler.search_radii[neighbor_index]

    # Subtract `eps` to avoid selecting the next larger radius due to rounding errors.
    radius_index = searchsortedfirst(radii, search_radius - eps(search_radius))

    @boundscheck if radius_index > length(radii)
        throw(ArgumentError("no shared neighborhood search with radius >= $search_radius"))
    end

    return handler.neighborhood_searches[neighbor_index][radius_index]
end

# === Neighborhood search lookup ===
@inline function get_neighborhood_search(system, semi)
    return get_neighborhood_search(system, system, semi)
end

@inline function get_neighborhood_search(system::TotalLagrangianSPHSystem, semi)
    # For TLSPH, use the specialized self-interaction neighborhood search
    # for finding neighbors in the initial configuration.
    return system.self_interaction_nhs
end

@inline function get_neighborhood_search(system, neighbor_system, semi)
    (; neighborhood_search_handler) = semi

    system_index = system_indices(system, semi)
    neighbor_index = system_indices(neighbor_system, semi)
    search_radius = compact_support(system, neighbor_system)

    return get_neighborhood_search(neighborhood_search_handler, system_index,
                                   neighbor_index, search_radius)
end

@inline function get_neighborhood_search(system::TotalLagrangianSPHSystem,
                                         neighbor_system::TotalLagrangianSPHSystem, semi)
    (; neighborhood_search_handler) = semi

    system_index = system_indices(system, semi)
    neighbor_index = system_indices(neighbor_system, semi)

    if system_index == neighbor_index
        # For TLSPH, use the specialized self-interaction neighborhood search
        # for finding neighbors in the initial configuration.
        return system.self_interaction_nhs
    end

    search_radius = compact_support(system, neighbor_system)

    return get_neighborhood_search(neighborhood_search_handler, system_index,
                                   neighbor_index, search_radius)
end

# === Initialization ===

function initialize_neighborhood_searches!(semi, u0_ode, restart_with::Nothing)
    initialize_neighborhood_searches!(semi)
end

function initialize_neighborhood_searches!(semi)
    foreach_system(semi) do system
        foreach_system(semi) do neighbor
            initialize_neighborhood_search!(semi, system, neighbor)
        end
    end

    return semi
end

function initialize_neighborhood_search!(semi, system, neighbor)
    # TODO Initialize after adapting to the GPU.
    # Currently, this cannot use `semi.parallelization_backend`
    # because data is still on the CPU.
    PointNeighbors.initialize!(get_neighborhood_search(system, neighbor, semi),
                               initial_coordinates(system),
                               initial_coordinates(neighbor),
                               eachindex_y=each_active_particle(neighbor),
                               parallelization_backend=PolyesterBackend())

    return semi
end

function initialize_neighborhood_search!(semi, system::TotalLagrangianSPHSystem,
                                         neighbor::TotalLagrangianSPHSystem)
    # For TLSPH, the self-interaction NHS is already initialized in the system constructor
    return semi
end

# For non-TLSPH systems, do nothing
function initialize_self_interaction_nhs(system, neighborhood_search,
                                         parallelization_backend)
    return system
end

# === Neighborhood search updates (per-system) ===
function update_nhs!(semi, u_ode)
    # Update NHS for each pair of systems
    foreach_system(semi) do system
        u_system = wrap_u(u_ode, system, semi)

        foreach_system(semi) do neighbor
            u_neighbor = wrap_u(u_ode, neighbor, semi)
            neighborhood_search = get_neighborhood_search(system, neighbor, semi)

            update_nhs!(neighborhood_search, system, neighbor, u_system, u_neighbor, semi)
        end
    end
end

# === Neighborhood search updates (per-pair dispatch) ===
# To prevent hard-to-find bugs, there is no default version
# -- Fluid / structure interactions
function update_nhs!(neighborhood_search,
                     system::AbstractFluidSystem,
                     neighbor::Union{AbstractFluidSystem, TotalLagrangianSPHSystem,
                                     RigidBodySystem},
                     u_system, u_neighbor, semi)
    # The current coordinates of fluids and structures change over time
    update!(neighborhood_search,
            current_coordinates(u_system, system),
            current_coordinates(u_neighbor, neighbor),
            semi, points_moving=(true, true), eachindex_y=each_active_particle(neighbor))
end

# -- Fluid / wall interactions
function update_nhs!(neighborhood_search,
                     system::Union{AbstractFluidSystem,
                                   OpenBoundarySystem{<:BoundaryModelDynamicalPressureZhang}},
                     neighbor::WallBoundarySystem,
                     u_system, u_neighbor, semi)
    # Boundary coordinates only change over time when `neighbor.ismoving[]`
    update!(neighborhood_search,
            current_coordinates(u_system, system),
            current_coordinates(u_neighbor, neighbor),
            semi, points_moving=(true, neighbor.ismoving[]))
end

# -- Open boundary interactions
function update_nhs!(neighborhood_search,
                     system::AbstractFluidSystem, neighbor::OpenBoundarySystem,
                     u_system, u_neighbor, semi)
    # The current coordinates of fluids and open boundaries change over time.

    # TODO: Update only `active_coordinates` of open boundaries.
    # Problem: Removing inactive particles from neighboring lists is necessary.
    update!(neighborhood_search,
            current_coordinates(u_system, system),
            current_coordinates(u_neighbor, neighbor),
            semi, points_moving=(true, true), eachindex_y=each_active_particle(neighbor))
end

function update_nhs!(neighborhood_search,
                     system::OpenBoundarySystem, neighbor::AbstractFluidSystem,
                     u_system, u_neighbor, semi)
    # The current coordinates of both open boundaries and fluids change over time.

    # TODO: Update only `active_coordinates` of open boundaries.
    # Problem: Removing inactive particles from neighboring lists is necessary.
    update!(neighborhood_search,
            current_coordinates(u_system, system),
            current_coordinates(u_neighbor, neighbor),
            semi, points_moving=(true, true), eachindex_y=each_active_particle(neighbor))
end

function update_nhs!(neighborhood_search,
                     system::OpenBoundarySystem{<:BoundaryModelDynamicalPressureZhang},
                     neighbor::OpenBoundarySystem{<:BoundaryModelDynamicalPressureZhang},
                     u_system, u_neighbor, semi)
    update!(neighborhood_search,
            current_coordinates(u_system, system),
            current_coordinates(u_neighbor, neighbor),
            semi, points_moving=(true, true), eachindex_y=each_active_particle(neighbor))
end

function update_nhs!(neighborhood_search,
                     system::OpenBoundarySystem{<:BoundaryModelDynamicalPressureZhang},
                     neighbor::TotalLagrangianSPHSystem,
                     u_system, u_neighbor, semi)
    update!(neighborhood_search,
            current_coordinates(u_system, system),
            current_coordinates(u_neighbor, neighbor),
            semi, points_moving=(true, true), eachindex_y=each_active_particle(neighbor))
end

function update_nhs!(neighborhood_search,
                     system::TotalLagrangianSPHSystem,
                     neighbor::OpenBoundarySystem{<:BoundaryModelDynamicalPressureZhang},
                     u_system, u_neighbor, semi)
    update!(neighborhood_search,
            current_coordinates(u_system, system),
            current_coordinates(u_neighbor, neighbor),
            semi, points_moving=(true, true), eachindex_y=each_active_particle(neighbor))
end

function update_nhs!(neighborhood_search,
                     system::RigidBodySystem,
                     neighbor::OpenBoundarySystem,
                     u_system, u_neighbor, semi)
    # Don't update. This NHS is never used.
    return neighborhood_search
end

# -- Open boundary combinations that are never used
function update_nhs!(neighborhood_search,
                     system::OpenBoundarySystem,
                     neighbor::TotalLagrangianSPHSystem,
                     u_system, u_neighbor, semi)
    # Don't update. This NHS is never used.
    return neighborhood_search
end

function update_nhs!(neighborhood_search,
                     system::TotalLagrangianSPHSystem,
                     neighbor::OpenBoundarySystem,
                     u_system, u_neighbor, semi)
    # Don't update. This NHS is never used.
    return neighborhood_search
end

# -- TLSPH interactions
function update_nhs!(neighborhood_search,
                     system::TotalLagrangianSPHSystem, neighbor::AbstractFluidSystem,
                     u_system, u_neighbor, semi)
    # The current coordinates of fluids and structured change over time
    update!(neighborhood_search,
            current_coordinates(u_system, system),
            current_coordinates(u_neighbor, neighbor),
            semi, points_moving=(true, true), eachindex_y=each_active_particle(neighbor))
end

function update_nhs!(neighborhood_search,
                     system::TotalLagrangianSPHSystem, neighbor::RigidBodySystem,
                     u_system, u_neighbor, semi)
    # Don't update. This NHS is never used.
    return neighborhood_search
end

function update_nhs!(neighborhood_search,
                     system::TotalLagrangianSPHSystem, neighbor::WallBoundarySystem,
                     u_system, u_neighbor, semi)
    # The current coordinates of structured change over time.
    # Boundary coordinates only change over time when `neighbor.ismoving[]`.
    update!(neighborhood_search,
            current_coordinates(u_system, system),
            current_coordinates(u_neighbor, neighbor),
            semi, points_moving=(true, neighbor.ismoving[]))
end

function update_nhs!(neighborhood_search,
                     system::TotalLagrangianSPHSystem, neighbor::TotalLagrangianSPHSystem,
                     u_system, u_neighbor, semi)
    # Don't update. This NHS is never used.
    # TLSPH systems have their own self-interaction NHS.
    return neighborhood_search
end

function update_nhs!(neighborhood_search,
                     system::RigidBodySystem,
                     neighbor::Union{AbstractFluidSystem, RigidBodySystem},
                     u_system, u_neighbor, semi)
    # The current coordinates of fluids and structures change over time.
    update!(neighborhood_search,
            current_coordinates(u_system, system),
            current_coordinates(u_neighbor, neighbor),
            semi, points_moving=(true, true), eachindex_y=each_active_particle(neighbor))
end

function update_nhs!(neighborhood_search,
                     system::RigidBodySystem, neighbor::TotalLagrangianSPHSystem,
                     u_system, u_neighbor, semi)
    # Don't update. This NHS is never used.
    return neighborhood_search
end

function update_nhs!(neighborhood_search,
                     system::RigidBodySystem, neighbor::WallBoundarySystem,
                     u_system, u_neighbor, semi)
    # The current coordinates of structures change over time.
    # Boundary coordinates only change over time when `neighbor.ismoving[]`.
    update!(neighborhood_search,
            current_coordinates(u_system, system),
            current_coordinates(u_neighbor, neighbor),
            semi, points_moving=(true, neighbor.ismoving[]))
end

# -- Wall dummy particle interactions
# This function is the same as the one below to avoid ambiguous dispatch when using `Union`
function update_nhs!(neighborhood_search,
                     system::WallBoundarySystem{<:BoundaryModelDummyParticles},
                     neighbor::AbstractFluidSystem, u_system, u_neighbor, semi)
    # Depending on the density calculator of the boundary model, this NHS is used for
    # - kernel summation (`SummationDensity`)
    # - continuity equation (`ContinuityDensity`)
    # - pressure extrapolation (`AdamiPressureExtrapolation`)
    #
    # Boundary coordinates only change over time when `neighbor.ismoving[]`.
    # The current coordinates of fluids and structured change over time.
    update!(neighborhood_search,
            current_coordinates(u_system, system),
            current_coordinates(u_neighbor, neighbor),
            semi, points_moving=(system.ismoving[], true),
            eachindex_y=each_active_particle(neighbor))
end

# This function is the same as the one above to avoid ambiguous dispatch when using `Union`
function update_nhs!(neighborhood_search,
                     system::WallBoundarySystem{<:BoundaryModelDummyParticles},
                     neighbor::OpenBoundarySystem{<:BoundaryModelDynamicalPressureZhang},
                     u_system, u_neighbor, semi)
    # Depending on the density calculator of the boundary model, this NHS is used for
    # - kernel summation (`SummationDensity`)
    # - continuity equation (`ContinuityDensity`)
    # - pressure extrapolation (`AdamiPressureExtrapolation`)
    #
    # Boundary coordinates only change over time when `neighbor.ismoving[]`.
    # The current coordinates of open boundaries change over time.
    update!(neighborhood_search,
            current_coordinates(u_system, system),
            current_coordinates(u_neighbor, neighbor),
            semi, points_moving=(system.ismoving[], true),
            eachindex_y=each_active_particle(neighbor))
end

# This function is the same as the one above to avoid ambiguous dispatch when using `Union`
function update_nhs!(neighborhood_search,
                     system::WallBoundarySystem{<:BoundaryModelDummyParticles},
                     neighbor::TotalLagrangianSPHSystem,
                     u_system, u_neighbor, semi)
    # Depending on the density calculator of the boundary model, this NHS is used for
    # - kernel summation (`SummationDensity`)
    # - continuity equation (`ContinuityDensity`)
    # - pressure extrapolation (`AdamiPressureExtrapolation`)
    #
    # Boundary coordinates only change over time when `neighbor.ismoving[]`.
    # The current coordinates of fluids and structured change over time.
    update!(neighborhood_search,
            current_coordinates(u_system, system),
            current_coordinates(u_neighbor, neighbor),
            semi, points_moving=(system.ismoving[], true))
end

# Rigid-wall contact is only computed from the rigid system side. `WallBoundarySystem`
# does not actively initiate rigid interactions, so keep the reverse-direction NHS idle.
# Explicitly define this method to avoid ambiguity with the generic no-op method below.
function update_nhs!(neighborhood_search,
                     system::WallBoundarySystem{<:BoundaryModelDummyParticles},
                     neighbor::RigidBodySystem,
                     u_system, u_neighbor, semi)
    # Don't update. This NHS is never used.
    return neighborhood_search
end

# -- Wall / wall interactions
function update_nhs!(neighborhood_search,
                     system::WallBoundarySystem{<:BoundaryModelDummyParticles},
                     neighbor::WallBoundarySystem,
                     u_system, u_neighbor, semi)
    # `system` coordinates only change over time when `system.ismoving[]`.
    # `neighbor` coordinates only change over time when `neighbor.ismoving[]`.
    update!(neighborhood_search,
            current_coordinates(u_system, system),
            current_coordinates(u_neighbor, neighbor),
            semi, points_moving=(system.ismoving[], neighbor.ismoving[]))
end

# -- DEM interactions
function update_nhs!(neighborhood_search,
                     system::DEMSystem, neighbor::DEMSystem,
                     u_system, u_neighbor, semi)
    # Both coordinates change over time
    update!(neighborhood_search,
            current_coordinates(u_system, system),
            current_coordinates(u_neighbor, neighbor),
            semi, points_moving=(true, true))
end

function update_nhs!(neighborhood_search,
                     system::DEMSystem, neighbor::BoundaryDEMSystem,
                     u_system, u_neighbor, semi)
    # DEM coordinates change over time, the boundary coordinates don't
    update!(neighborhood_search,
            current_coordinates(u_system, system),
            current_coordinates(u_neighbor, neighbor),
            semi, points_moving=(true, false))
end

# -- Combinations that are never used
function update_nhs!(neighborhood_search,
                     system::WallBoundarySystem,
                     neighbor::Union{AbstractFluidSystem, RigidBodySystem},
                     u_system, u_neighbor, semi)
    # Don't update. This NHS is never used.
    return neighborhood_search
end

function update_nhs!(neighborhood_search,
                     system::BoundaryDEMSystem,
                     neighbor::Union{DEMSystem, BoundaryDEMSystem},
                     u_system, u_neighbor, semi)
    # Don't update. This NHS is never used.
    return neighborhood_search
end

function update_nhs!(neighborhood_search,
                     system::Union{WallBoundarySystem, OpenBoundarySystem},
                     neighbor::Union{WallBoundarySystem, OpenBoundarySystem},
                     u_system, u_neighbor, semi)
    # Don't update. This NHS is never used.
    return neighborhood_search
end

function update_nhs!(neighborhood_search,
                     system::OpenBoundarySystem,
                     neighbor::RigidBodySystem,
                     u_system, u_neighbor, semi)
    # Don't update. This NHS is never used.
    return neighborhood_search
end

# === PointNeighbors forwarding ===
function update!(neighborhood_search, x, y, semi; points_moving=(true, true),
                 eachindex_y=axes(y, 2))
    PointNeighbors.update!(neighborhood_search, x, y; points_moving, eachindex_y,
                           parallelization_backend=semi.parallelization_backend)
end

# === Pairs with variable smoothing lengths ===
# With variable smoothing lengths, the neighborhood search can return pairs that are outside
# of the compact supports of both particles. The interactions use the safe kernel functions
# (e.g., `kernel_grad`), which are zero outside of the compact support, so these pairs
# don't contribute. A pair within the larger of both compact supports interacts, also
# beyond the compact support of the particle with the smaller smoothing length.

# Wrap `f` to skip pairs outside of the larger of both compact supports
@inline function skip_unsupported_pairs(f::F, system, neighbor_system,
                                        skip_value) where {F}
    return @inline function (particle, neighbor, pos_diff, distance)
        # The neighborhood search makes sure that `particle` and `neighbor` are in bounds
        if !(@inbounds pair_in_support(system, neighbor_system, particle, neighbor,
                                       distance))
            return skip_value
        end

        return f(particle, neighbor, pos_diff, distance)
    end
end

# Whether a pair is within the larger of both compact supports
@propagate_inbounds function pair_in_support(system, neighbor_system, particle, neighbor,
                                             distance)
    return pair_in_support(Val(has_variable_smoothing_length(system, neighbor_system)),
                           system, neighbor_system, particle, neighbor, distance)
end

@inline function pair_in_support(::Val{false}, system, neighbor_system,
                                 particle, neighbor, distance)
    return true
end

@propagate_inbounds function pair_in_support(::Val{true}, system, neighbor_system,
                                             particle, neighbor, distance)
    h_a, h_b = pair_smoothing_lengths(system, neighbor_system, particle, neighbor)

    return distance <= compact_support(pair_smoothing_kernel(system, neighbor_system),
                           max(h_a, h_b))
end

# The smoothing lengths used for the hydrodynamic interaction of a pair
@propagate_inbounds function pair_smoothing_lengths(system, neighbor_system, particle,
                                                    neighbor)
    h_a_ = pair_smoothing_length(system, particle, nothing)
    h_b = pair_smoothing_length(neighbor_system, neighbor, h_a_)
    h_a = isnothing(h_a_) ? h_b : h_a_

    return h_a, h_b
end

# The average of two smoothing lengths, which weights a pair of an open boundary particle
@inline average_smoothing_length(h_a, h_b) = (h_a + h_b) / 2

@propagate_inbounds function pair_average_smoothing_length(system, neighbor_system,
                                                           particle, neighbor)
    h_a, h_b = pair_smoothing_lengths(system, neighbor_system, particle, neighbor)

    return average_smoothing_length(h_a, h_b)
end

@propagate_inbounds function pair_smoothing_length(system, particle, h_other)
    return smoothing_length(system, particle)
end

# The smoothing length of a TLSPH system is only used for solid mechanics
@propagate_inbounds function pair_smoothing_length(system::TotalLagrangianSPHSystem,
                                                   particle, h_other)
    return smoothing_length(system.boundary_model, particle)
end

# This model has no smoothing length, so the pair uses the compact support of the fluid
@inline function pair_smoothing_length(::Union{WallBoundarySystem{<:BoundaryModelMonaghanKajtar},
                                               RigidBodySystem{<:BoundaryModelMonaghanKajtar},
                                               TotalLagrangianSPHSystem{<:BoundaryModelMonaghanKajtar}},
                                       particle, h_other)
    return h_other
end

@inline pair_smoothing_kernel(system) = system_smoothing_kernel(system)

@inline function pair_smoothing_kernel(system::TotalLagrangianSPHSystem)
    return system.boundary_model.smoothing_kernel
end

@inline function pair_smoothing_kernel(::Union{WallBoundarySystem{<:BoundaryModelMonaghanKajtar},
                                               RigidBodySystem{<:BoundaryModelMonaghanKajtar},
                                               TotalLagrangianSPHSystem{<:BoundaryModelMonaghanKajtar}})
    return nothing
end

@inline function pair_smoothing_kernel(system, neighbor_system)
    kernel_ = pair_smoothing_kernel(system)
    return isnothing(kernel_) ? pair_smoothing_kernel(neighbor_system) : kernel_
end
