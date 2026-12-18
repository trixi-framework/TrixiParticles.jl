"""
    Semidiscretization(systems...;
                       neighborhood_search=GridNeighborhoodSearch{NDIMS}(),
                       neighborhood_search_handler=default_neighborhood_search_handler(neighborhood_search),
                       parallelization_backend=PolyesterBackend(),
                       interaction_matrix=nothing)

The semidiscretization couples the passed systems to one simulation.

# Arguments
- `systems`: Systems to be coupled in this semidiscretization. Any `nothing` entries are
             ignored.

# Keywords
- `neighborhood_search=GridNeighborhoodSearch{NDIMS}()`: The neighborhood search used in
    the simulation. Use `nothing` to loop over all particles without a neighborhood search.
    To use another neighborhood search implementation, pass a template of a neighborhood
    search. See [`copy_neighborhood_search`](@ref) and the examples below for more details.
    To use a periodic domain, pass a [`PeriodicBox`](@ref) to the neighborhood search.
- `neighborhood_search_handler`: The handler type used to store and look up neighborhood
    searches internally. By default, [`SharedNHSHandler`](@ref) is used whenever possible
    and [`PairsNHSHandler`](@ref) otherwise. See
    [neighborhood search handlers](@ref neighborhood_search_handlers) for more details.
- `parallelization_backend=PolyesterBackend()`: Backend used for parallel loops. Pass
    `SerialBackend()` to disable parallelization. See [GPU support](@ref gpu_support) for
    information on using GPU backends.
- `interaction_matrix=nothing`: Matrix controlling ordered system-pair interactions after
    filtering out `nothing` systems. With `n_systems` remaining systems, `nothing` creates
    `trues(n_systems, n_systems)`, enabling every interaction. Rows refer to the system being
    updated and columns to the neighbor system. `interaction_matrix[i, j] == true` uses the
    default interaction for computing forces on system `i` by particles of system `j`, while
    `interaction_matrix[i, j] == false` disables it. Set an entry to a callable with the
    signature `interaction(dv, v_system, u_system, v_neighbor, u_neighbor, system, neighbor,
    semi; kwargs...)` to use a custom interaction function. Disabled pairs are also skipped
    in auxiliary neighbor loops such as density summation, correction factors, surface
    normals, pressure extrapolation, and particle shifting. Disabled pairs remain available
    through the neighborhood search handler for APIs such as point interpolation, which use
    neighborhood searches independently of force interactions.

# Examples
```jldoctest; output = false, setup = :(trixi_include(@__MODULE__, joinpath(examples_dir(), "fluid", "hydrostatic_water_column_2d.jl"), sol=nothing); ref_system = fluid_system)
semi = Semidiscretization(fluid_system, boundary_system)

semi = Semidiscretization(fluid_system, boundary_system,
                          neighborhood_search=GridNeighborhoodSearch{2}(update_strategy=SerialUpdate()))

periodic_box = PeriodicBox(min_corner = [0.0, 0.0], max_corner = [1.0, 1.0])
semi = Semidiscretization(fluid_system, boundary_system,
                          neighborhood_search=GridNeighborhoodSearch{2}(; periodic_box))

semi = Semidiscretization(fluid_system, boundary_system,
                          neighborhood_search=PrecomputedNeighborhoodSearch{2}())

semi = Semidiscretization(fluid_system, boundary_system,
                          neighborhood_search=nothing)

interaction_matrix = trues(2, 2)
interaction_matrix[1, 2] = false # `fluid_system` skips interactions with `boundary_system`
semi = Semidiscretization(fluid_system, boundary_system;
                          neighborhood_search=nothing,
                          interaction_matrix=interaction_matrix)

# output
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│ Semidiscretization                                                                               │
│ ══════════════════                                                                               │
│ #spatial dimensions: ………………………… 2                                                                │
│ #systems: ……………………………………………………… 2                                                                │
│ neighborhood search: ………………………… TrivialNeighborhoodSearch                                        │
│ total #particles: ………………………………… 636                                                              │
│ eltype: …………………………………………………………… Float64                                                          │
│ coordinates eltype: …………………………… Float64                                                          │
│ interaction matrix: …………………………… 1 disabled, 0 custom                                             │
│ disabled interactions: …………………… 1 -> 2                                                           │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
```
"""
struct Semidiscretization{BACKEND, S, RU, RV, NSH, IM, UCU, IT}
    systems                     :: S
    ranges_u                    :: RU
    ranges_v                    :: RV
    neighborhood_search_handler :: NSH
    interaction_matrix          :: IM
    parallelization_backend     :: BACKEND
    update_callback_used        :: UCU
    integrate_tlsph             :: IT # `false` if TLSPH integration is decoupled

    # Dispatch at `systems` to distinguish this constructor from the one below when
    # 4 systems are passed.
    # This internal constructor is used by tests that replace runtime state.
    function Semidiscretization(systems::Tuple, ranges_u, ranges_v,
                                neighborhood_search_handler,
                                interaction_matrix,
                                parallelization_backend::PointNeighbors.ParallelizationBackend,
                                update_callback_used, integrate_tlsph)
        new{typeof(parallelization_backend), typeof(systems), typeof(ranges_u),
            typeof(ranges_v), typeof(neighborhood_search_handler),
            typeof(interaction_matrix), typeof(update_callback_used),
            typeof(integrate_tlsph)}(systems, ranges_u, ranges_v,
                                     neighborhood_search_handler, interaction_matrix,
                                     parallelization_backend,
                                     update_callback_used, integrate_tlsph)
    end
end

function Semidiscretization(systems::Union{AbstractSystem, Nothing}...;
                            neighborhood_search=GridNeighborhoodSearch{ndims(first(systems))}(),
                            neighborhood_search_handler=default_neighborhood_search_handler(neighborhood_search),
                            parallelization_backend=PolyesterBackend(),
                            interaction_matrix=nothing)
    systems = filter(system -> !isnothing(system), systems)

    if isempty(systems)
        throw(ArgumentError("Semidiscretization requires at least one non-nothing system"))
    end

    # For `TotalLagrangianSPHSystem`s, create specialized self-interaction NHS.
    # For other systems, do nothing.
    systems = map(system -> initialize_self_interaction_nhs(system, neighborhood_search,
                                                            parallelization_backend),
                  systems)
    interaction_matrix = create_interaction_matrix(interaction_matrix, systems)

    # Check e.g. that the boundary systems are using a state equation if EDAC is not used.
    # Other checks might be added here later.
    check_configuration(systems, neighborhood_search)

    ranges_u, ranges_v = ranges_uv(systems)

    neighborhood_search_handler = create_neighborhood_search_handler(neighborhood_search_handler,
                                                                     neighborhood_search,
                                                                     systems)

    # These will be set to true inside the `UpdateCallback`.
    # Some techniques require the use of this callback, and this flag can be used
    # to determine if the callback is used in a simulation.
    update_callback_used = Ref(false)

    # Always integrate TLSPH systems together with other systems.
    # For split integration, a copy of the semidiscretization will be created
    # with this set to false.
    integrate_tlsph = Ref(true)

    semi = Semidiscretization(systems, ranges_u, ranges_v, neighborhood_search_handler,
                              interaction_matrix,
                              parallelization_backend, update_callback_used,
                              integrate_tlsph)

    # This needs the neighborhood searches, so it cannot be done in `check_configuration`
    check_refinement_search_radii(semi)

    return semi
end

# Number of entries of each system in `u_ode` and `v_ode`. Returns `(sizes_u, sizes_v)`.
function sizes_uv(systems)
    sizes_u = [u_nvariables(system) * n_integrated_particles(system)
               for system in systems]
    sizes_v = [v_nvariables(system) * n_integrated_particles(system)
               for system in systems]

    return sizes_u, sizes_v
end

# Index range of each system in `u_ode` and `v_ode`. Returns `(ranges_u, ranges_v)`.
# A system without integrated particles gets an empty range, e.g. `7:6`.
# The ranges are vectors and not tuples because particle refinement changes the number of
# particles and then updates the ranges in place (`resize_systems!`). The copies of `semi`
# made with `@set` (e.g. in `semidiscretize`) share these vectors, so they see the update.
function ranges_uv(systems)
    sizes_u, sizes_v = sizes_uv(systems)

    return consecutive_ranges(sizes_u), consecutive_ranges(sizes_v)
end

# Consecutive ranges with the given lengths, starting at 1
function consecutive_ranges(sizes)
    stops = cumsum(sizes)

    return [(stop - size + 1):stop for (size, stop) in zip(sizes, stops)]
end

function create_interaction_matrix(::Nothing, systems)
    n_systems = length(systems)
    return trues(n_systems, n_systems)
end

function create_interaction_matrix(interaction_matrix, systems)
    n_systems = length(systems)
    if size(interaction_matrix) != (n_systems, n_systems)
        throw(ArgumentError("`interaction_matrix` must have size " *
                            "($n_systems, $n_systems), but has size " *
                            "$(size(interaction_matrix))"))
    end

    # Validate values before looking at the declared element type. This lets users pass
    # abstract containers such as `Matrix{Any}` while still rejecting invalid entries.
    for entry in interaction_matrix
        if !is_interaction_entry(entry)
            throw(ArgumentError("`interaction_matrix` entries must be `true`, `false`, " *
                                "or methods, but found `$(typeof(entry))`"))
        end
    end

    # Rebuild abstractly typed matrices from the concrete entry types
    # to avoid dynamic dispatch and allocations in pairwise loops.
    if !all(isconcretetype, Base.uniontypes(eltype(interaction_matrix)))
        entry_types = unique(map(typeof, interaction_matrix))
        return Matrix{Union{entry_types...}}(interaction_matrix)
    end

    return Matrix{eltype(interaction_matrix)}(interaction_matrix)
end

@inline is_interaction_entry(entry::Bool) = true

function is_interaction_entry(entry)
    return !isempty(methods(entry))
end

@inline function system_indices(system, semi)
    # Note that this takes only about 5 ns, while mapping systems to indices with a `Dict`
    # is ~30x slower because `hash(::System)` is very slow.
    index = findfirst(s -> s === system, semi.systems)

    if isnothing(index)
        throw(ArgumentError("system is not in the semidiscretization"))
    end

    return index
end

@inline is_enabled_interaction(entry::Bool) = entry
@inline is_enabled_interaction(entry) = true

@inline function has_system_interaction(system, neighbor_system, semi::Semidiscretization)
    return is_enabled_interaction(system_interaction(system, neighbor_system, semi))
end

@inline function system_interaction(system, neighbor_system, semi::Semidiscretization)
    return semi.interaction_matrix[system_indices(system, semi),
                                   system_indices(neighbor_system, semi)]
end

# This is just for readability to loop over all systems without allocations
@inline function foreach_system(f, semi::Union{NamedTuple, Semidiscretization})
    return foreach_noalloc(f, semi.systems)
end

@inline foreach_system(f, systems) = foreach_noalloc(f, systems)

# Loop over all systems and pass the corresponding wrapped `v` and `u` arrays to `f`.
@inline function foreach_system_wrapped(f, semi::Union{NamedTuple, Semidiscretization},
                                        v_ode, u_ode)
    foreach_system_wrapped(f, semi.systems, semi, v_ode, u_ode)
end

# All our efforts to use `foreach_noalloc` here failed. They were either allocating
# in Julia 1.10 or in Julia 1.12.
# Instead, we duplicate and modify the contents of `foreach_noalloc` here.
@inline function foreach_system_wrapped(f, systems, semi, v_ode, u_ode)
    system = first(systems)
    remaining_systems = Base.tail(systems)

    v = wrap_v(v_ode, system, semi)
    u = wrap_u(u_ode, system, semi)
    @inline f(system, v, u)

    # Process remaining collection.
    return foreach_system_wrapped(f, remaining_systems, semi, v_ode, u_ode)
end

@inline foreach_system_wrapped(f, systems::Tuple{}, semi, v_ode, u_ode) = nothing

"""
    semidiscretize(semi, tspan; reset_threads=true, restart_with=nothing)

Create an `ODEProblem` from the semidiscretization with the specified `tspan`.

# Arguments
- `semi`: A [`Semidiscretization`](@ref TrixiParticles.Semidiscretization)
  holding the systems involved in the simulation.
- `tspan`: The time span over which the simulation will be run.

# Keywords
- `reset_threads=true`: Reset Polyester.jl threads before the simulation. After an error
    within a threaded loop, threading might be disabled; resetting the threads ensures that
    threading is enabled again for the simulation.
    See also
    [trixi-framework/Trixi.jl#1583](https://github.com/trixi-framework/Trixi.jl/issues/1583).
- `restart_with=nothing`: Restart the simulation from VTK solution files created by
    [`SolutionSavingCallback`](@ref). This can be either `nothing` (default, no restart) or
    a tuple of filenames, one for each system in the
    [`Semidiscretization`](@ref TrixiParticles.Semidiscretization). The tuple order must match
    the system order. When restarting, `semidiscretize` replaces the initial time (`tspan[1]`)
    with the timestamp read from the VTK files. If the provided `tspan[1]` does not match the
    restart time, it is adjusted and an info message is logged. Timestamps in multiple files
    must match.
    Systems with [`ParticleRefinement`](@ref) can be restarted from files written by a
    simulation with particle refinement, which contain the masses, smoothing lengths and
    target spacings of the particles. Such a system is resized when the files contain more
    particles than it can hold, and the [`ParticleRefinementCallback`](@ref) skips its
    startup rounds, since the particles are already graded.
    Callbacks that count time steps, such as the `ParticleRefinementCallback` with
    `interval`, start counting again at the restart.

# Returns
A `DynamicalODEProblem` (see [the OrdinaryDiffEq.jl docs](https://docs.sciml.ai/DiffEqDocs/stable/types/dynamical_types/))
to be integrated with [OrdinaryDiffEq.jl](https://github.com/SciML/OrdinaryDiffEq.jl).
Note that this is not a true `DynamicalODEProblem` where the acceleration does not depend on the velocity.
Therefore, not all integrators designed for `DynamicalODEProblem`s will work properly.
However, all integrators designed for `ODEProblem`s can be used.
See [time integration](@ref time_integration) for more details.

# Examples
```jldoctest; output = false, filter = r"u0: .*", setup = :(trixi_include(@__MODULE__, joinpath(examples_dir(), "fluid", "hydrostatic_water_column_2d.jl"), sol=nothing); ref_system = fluid_system)
semi = Semidiscretization(fluid_system, boundary_system)
tspan = (0.0, 1.0)
ode_problem = semidiscretize(semi, tspan)

# output
ODEProblem with uType RecursiveArrayTools.ArrayPartition{Float64, Tuple{TrixiParticles.ThreadedBroadcastArray{Float64, 1, Vector{Float64}, PolyesterBackend}, TrixiParticles.ThreadedBroadcastArray{Float64, 1, Vector{Float64}, PolyesterBackend}}} and tType Float64. In-place: true
Non-trivial mass matrix: false
timespan: (0.0, 1.0)
u0: ([...], [...]) *this line is ignored by filter*
```
"""
function semidiscretize(semi, tspan; reset_threads=true, restart_with=nothing)
    (; systems) = semi

    if restart_with isa String
        restart_with = (restart_with,)
    elseif !isnothing(restart_with) && !(restart_with isa NTuple{<:Any, String})
        throw(ArgumentError("`restart_with` must be `nothing`, a string, or a tuple of strings, " *
                            "got $(typeof(restart_with))"))
    end

    # Check that all systems have the same eltype
    first_system = first(systems)
    if !all(system -> eltype(system) === eltype(first_system), systems)
        throw(ArgumentError("`eltype(system)` must be the same for all systems in the " *
                            "`Semidiscretization`"))
    end
    ELTYPE = eltype(first_system)

    # Check that all systems have the same coordinates eltype
    if !all(system -> coordinates_eltype(system) === coordinates_eltype(first_system),
            systems)
        throw(ArgumentError("`coordinates_eltype(system)` must be the same " *
                            "for all systems in the `Semidiscretization`"))
    end
    cELTYPE = coordinates_eltype(first_system)

    # Optionally reset Polyester.jl threads. See
    # https://github.com/trixi-framework/Trixi.jl/issues/1583
    # https://github.com/JuliaSIMD/Polyester.jl/issues/30
    if reset_threads
        Polyester.reset_threads!()
    end

    # Check the restart files before they are read.
    # Systems with particle refinement can have more particles in the restart files
    # than they were created with, so they are resized before the allocation.
    check_restart_files(semi, restart_with)
    resize_systems_for_restart!(semi, restart_with)

    sizes_u = (u_nvariables(system) * n_integrated_particles(system) for system in systems)
    sizes_v = (v_nvariables(system) * n_integrated_particles(system) for system in systems)

    # Use either the specified backend, e.g., `CUDABackend` or `MetalBackend` or
    # use CPU vectors for all CPU backends.
    u0_ode_ = allocate(semi.parallelization_backend, cELTYPE, sum(sizes_u))
    v0_ode_ = allocate(semi.parallelization_backend, ELTYPE, sum(sizes_v))

    if semi.parallelization_backend isa KernelAbstractions.GPU
        u0_ode = u0_ode_
        v0_ode = v0_ode_
    else
        # CPU vectors are wrapped in `ThreadedBroadcastArray`s
        # to make broadcasting (which is done by OrdinaryDiffEq.jl) multithreaded.
        # See https://github.com/trixi-framework/TrixiParticles.jl/pull/722 for more details.
        u0_ode = ThreadedBroadcastArray(u0_ode_;
                                        parallelization_backend=semi.parallelization_backend)
        v0_ode = ThreadedBroadcastArray(v0_ode_;
                                        parallelization_backend=semi.parallelization_backend)
    end

    # Set initial condition
    set_initial_conditions!(v0_ode, u0_ode, semi, restart_with)

    # TODO initialize after adapting to the GPU.
    # Requires https://github.com/trixi-framework/PointNeighbors.jl/pull/86.
    initialize_neighborhood_searches!(semi, u0_ode, restart_with)

    if semi.parallelization_backend isa KernelAbstractions.GPU
        # Convert all arrays in the systems to the correct array type.
        # When e.g. `parallelization_backend=CUDABackend()`, this will convert all `Array`s
        # to `CuArray`s, moving data to the GPU.
        # See the comments in general/gpu.jl for more details.
        systems = Adapt.adapt(semi.parallelization_backend, semi.systems)
        semi_ = @set semi.systems = systems

        # Also convert the neighborhood searches to the GPU, while keeping the
        # handler containers on the CPU.
        neighborhood_search_handler = adapt_neighborhood_search_handler(semi.parallelization_backend,
                                                                        semi_.neighborhood_search_handler)
        semi__ = @set semi_.neighborhood_search_handler = neighborhood_search_handler

        # We now have a new `Semidiscretization` with new systems.
        # This means that systems linking to other systems still point to old systems.
        # Therefore, we have to re-link them, which yields yet another `Semidiscretization`.
        # Note that this re-creates systems containing links, so it only works as long
        # as systems don't link to other systems containing links.
        semi_new = @set semi__.systems = set_system_links.(semi__.systems, Ref(semi__))

        @info "To move data to the GPU, `semidiscretize` creates a deep copy of the passed " *
              "`Semidiscretization`. Use `semi = ode.p.semi` to access simulation data."
    else
        semi_new = semi
    end

    # Initialize all particle systems
    initialize!(semi_new, restart_with)

    # Reset callback flag that will be set by the `UpdateCallback`
    semi_new.update_callback_used[] = false

    # Store the semidiscretization in `p.semi` to make it accessible during time integration.
    # In case that a `SplitIntegrationCallback` is used, we will also need to store
    # extra split integration data in `p`, for which we create a placeholder (`nothing`)
    # here, since we cannot change `p` from within the callback (only its contents).
    p = @NamedTuple{semi::typeof(semi_new), split_integration_data::Any}((semi_new,
                                                                          nothing))

    return DynamicalODEProblem(kick!, drift!, v0_ode, u0_ode,
                               time_span(tspan, restart_with), p)
end

function set_initial_conditions!(v0_ode, u0_ode, semi, restart_with::Nothing)
    foreach_system_wrapped(semi, v0_ode, u0_ode) do system, v0_system, u0_system
        write_u0!(u0_system, system)
        write_v0!(v0_system, system)

        # The initial condition is graded by the startup of the refinement callback
        set_needs_refinement_startup!(system, true)
    end
end

time_span(tspan, restart_with::Nothing) = tspan

function initialize!(semi::Semidiscretization, restart_with::Nothing)
    foreach_system(semi) do system
        # Initialize this system
        initialize!(system, semi)
    end

    return semi
end

"""
    restart_with!(semi, sol; reset_threads=true)

Set the restartable state of all systems in `semi` to the final values in the solution
`sol`. This includes coordinates and velocities as well as integrated state variables such
as density or pressure where applicable.
[`semidiscretize`](@ref) has to be called again afterwards, or another
[`Semidiscretization`](@ref TrixiParticles.Semidiscretization) can be created
with the updated systems.

# Arguments
- `semi`: The semidiscretization to update.
- `sol`:  The `ODESolution` returned by `solve` from OrdinaryDiffEq.jl.

# Keywords
- `reset_threads=true`: Reset Polyester.jl threads before updating the systems. After an
    error within a threaded loop, threading might be disabled; resetting the threads ensures
    that threading is enabled again.
"""
function restart_with!(semi, sol; reset_threads=true)
    # Optionally reset Polyester.jl threads. See
    # https://github.com/trixi-framework/Trixi.jl/issues/1583
    # https://github.com/JuliaSIMD/Polyester.jl/issues/30
    if reset_threads
        Polyester.reset_threads!()
    end

    if any(system -> !isnothing(get_refinement(system)), semi.systems)
        throw(ArgumentError("`restart_with!` is not supported with particle refinement. " *
                            "Restart from the VTK files of the simulation with " *
                            "`semidiscretize(semi, tspan; restart_with)` instead."))
    end

    initialize_neighborhood_searches!(semi)

    v_ode, u_ode = sol.u[end].x
    foreach_system_wrapped(semi, v_ode, u_ode) do system, v, u
        restart_with!(system, v, u)
    end

    # Reset callback flag that will be set by the `UpdateCallback`
    semi.update_callback_used[] = false

    return semi
end

# We have to pass `system` here for type stability,
# since the type of `system` determines the return type.
@inline function wrap_v(v_ode, system, semi)
    (; ranges_v) = semi

    range = ranges_v[system_indices(system, semi)]

    @boundscheck begin
        expected = v_nvariables(system) * n_integrated_particles(system)
        if length(range) != expected
            throw(DimensionMismatch("`v_ode` range length $(length(range)) does not match " *
                                    "expected number of entries $expected"))
        end
    end

    return wrap_array(v_ode, range,
                      (StaticInt(v_nvariables(system)), n_integrated_particles(system)))
end

@inline function wrap_u(u_ode, system, semi)
    (; ranges_u) = semi

    range = ranges_u[system_indices(system, semi)]

    @boundscheck begin
        expected = u_nvariables(system) * n_integrated_particles(system)
        range_length = length(range)
        range_length == expected ||
            throw(DimensionMismatch("u range length $range_length does not match expected $expected"))
    end

    return wrap_array(u_ode, range,
                      (StaticInt(u_nvariables(system)), n_integrated_particles(system)))
end

@inline function wrap_array(array::Array, range, size)
    # This is a non-allocating version of:
    # return unsafe_wrap(Array{eltype(array), 2}, pointer(view(array, range)), size)
    return PtrArray(pointer(view(array, range)), size)
end

@inline function wrap_array(array::ThreadedBroadcastArray, range, size)
    return ThreadedBroadcastArray(wrap_array(parent(array), range, size);
                                  parallelization_backend=array.parallelization_backend)
end

@inline function wrap_array(array, range, size)
    # For non-`Array`s (typically GPU arrays), just reshape. Calling the `PtrArray` code
    # above for a `CuArray` yields another `CuArray` (instead of a `PtrArray`)
    # and is 8 times slower with double the allocations.
    #
    # Note that `size` might contain `StaticInt`s, so convert to `Int` first.
    return reshape(view(array, range), Int.(size))
end

function check_configuration(systems::Union{Tuple, AbstractVector},
                             nhs::Union{Nothing, AbstractNeighborhoodSearch})
    foreach_system(systems) do system
        check_configuration(system, systems, nhs)
    end

    check_system_color(systems)
end

check_configuration(system::AbstractSystem, systems, nhs) = nothing

function check_system_color(systems)
    requires_color_check = any(systems) do system
        system isa AbstractFluidSystem || return false
        system isa ParticlePackingSystem && return false

        return !isnothing(system.surface_tension) ||
               system.surface_normal_method isa ColorfieldSurfaceNormal
    end

    if requires_color_check

        # Systems that contribute to the colorfield/contact logic.
        system_ids = findall(system -> (system isa AbstractFluidSystem &&
                                        !(system isa ParticlePackingSystem)) ||
                                       system isa WallBoundarySystem ||
                                       system isa
                                       RigidBodySystem{<:BoundaryModelDummyParticles},
                             systems)

        if length(system_ids) > 1 && sum(i -> systems[i].cache.color, system_ids) == 0
            throw(ArgumentError("If `ColorfieldSurfaceNormal` or a surface tension model is used, at least one participating system must have a color different from 0."))
        end
    end
end

# After `adapt`, the system type information may change.
# This means that systems linking to other systems still point to old systems.
# Therefore, we have to re-link them based on the stored system index.
function set_system_links(system::OpenBoundarySystem, semi)
    fluid_system = semi.systems[system.fluid_system_index[]]

    return @set system.fluid_system = fluid_system
end

set_system_links(system, semi) = system

# Inline show function e.g. Semidiscretization(neighborhood_search=...)
function Base.show(io::IO, semi::Semidiscretization)
    @nospecialize semi # reduce precompilation time

    print(io, "Semidiscretization(")
    for system in semi.systems
        print(io, system, ", ")
    end
    print(io, "neighborhood_search=")
    print(io, neighborhood_search_name(semi.neighborhood_search_handler))
    interaction_summary = interaction_matrix_summary(semi)
    if !isnothing(interaction_summary)
        print(io, ", interaction_matrix=", interaction_summary)
    end
    print(io, ")")
end

# Show used during summary printout
function Base.show(io::IO, ::MIME"text/plain", semi::Semidiscretization)
    @nospecialize semi # reduce precompilation time

    if get(io, :compact, false)
        show(io, semi)
    else
        summary_header(io, "Semidiscretization")
        summary_line(io, "#spatial dimensions", ndims(semi.systems[1]))
        summary_line(io, "#systems", length(semi.systems))
        summary_line(io, "neighborhood search",
                     neighborhood_search_name(semi.neighborhood_search_handler))
        summary_line(io, "total #particles", sum(nparticles.(semi.systems)))
        summary_line(io, "eltype", eltype(semi.systems[1]))
        summary_line(io, "coordinates eltype", coordinates_eltype(semi.systems[1]))
        interaction_summary = interaction_matrix_summary(semi)
        if !isnothing(interaction_summary)
            summary_line(io, "interaction matrix", interaction_summary)
            disabled_pairs = disabled_interaction_pairs(semi)
            if !isnothing(disabled_pairs)
                summary_line(io, "disabled interactions", disabled_pairs)
            end

            custom_pairs = custom_interaction_pairs(semi)
            if !isnothing(custom_pairs)
                summary_line(io, "custom pairs", custom_pairs)
            end
        end
        summary_footer(io)
    end
end

function interaction_matrix_summary(semi)
    disabled = count(entry -> entry === false, semi.interaction_matrix)
    custom = count(entry -> !(entry isa Bool), semi.interaction_matrix)

    if disabled == 0 && custom == 0
        return nothing
    end

    return "$disabled disabled, $custom custom"
end

function disabled_interaction_pairs(semi)
    pairs = String[]
    for system_index in axes(semi.interaction_matrix, 1),
        neighbor_index in axes(semi.interaction_matrix, 2)
        semi.interaction_matrix[system_index, neighbor_index] === false || continue
        push!(pairs, "$system_index -> $neighbor_index")
    end

    return isempty(pairs) ? nothing : join(pairs, ", ")
end

function custom_interaction_pairs(semi)
    pairs = String[]
    for system_index in axes(semi.interaction_matrix, 1),
        neighbor_index in axes(semi.interaction_matrix, 2)
        interaction = semi.interaction_matrix[system_index, neighbor_index]
        interaction isa Bool && continue
        push!(pairs, "$system_index -> $neighbor_index ($(nameof(typeof(interaction))))")
    end

    return isempty(pairs) ? nothing : join(pairs, ", ")
end
