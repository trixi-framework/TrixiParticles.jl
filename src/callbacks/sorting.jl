# These are the systems that require sorting.
# TODO: The `DEMSystem` should be added here in the future.
# Boundary particles always stay fixed relative to each other, TLSPH computes in the
# initial configuration.
const RequiresSortingSystem = AbstractFluidSystem

mutable struct SortingCallback{I}
    interval::I
    last_t::Float64
end

"""
    SortingCallback(; interval=-1, dt=0.0, initial_sort=true)

Reorders particles according to neighborhood-search cells for performance optimization.

When particles become very unordered throughout a long-running simulation, performance
degrades due to increased cache-misses (on CPUs) and lack of block structure (on GPUs).

When the neighborhood search sorts the particles in every update
(e.g., a [`SortingGridNeighborhoodSearch`](@ref)), this callback only reorders the time
integration arrays to match the current sorted order.
This makes copying them to sorted arrays in every evaluation of the right-hand side faster.

On GPUs, a fully shuffled particle ordering causes a 3-4x slowdown compared to a sorted configuration.
On CPUs the performance penalty grows linearly with the problem size and can reach up to a
10x slowdown for very large problems (65M particles).
See [#1044](https://github.com/trixi-framework/TrixiParticles.jl/pull/1044) for more details.

# Keywords
- `interval`: Sort particles at the end of every `interval` time steps.
- `dt`: Sort particles in regular intervals of `dt` in terms of integration time.
        This callback does not add extra time steps / `tstops`; instead, sorting is
        triggered at the first solver step after each `dt` interval has elapsed.
- `initial_sort=true`: When enabled, particles are sorted at the beginning of the simulation.
                       When the initial configuration is a perfect grid of particles,
                       sorting at the beginning is not necessary and might even slightly
                       slow down the first time steps, since a perfect grid is even better
                       than sorting by NHS cell index.
"""
function SortingCallback(; interval::Integer=-1, dt=0.0, initial_sort=true)
    if dt > 0 && interval > 0
        throw(ArgumentError("setting both `interval` and `dt` is not supported"))
    end

    # Sort in intervals in terms of simulation time
    if dt > 0
        interval = Float64(dt)

        # Sort every time step (default)
    elseif interval <= 0
        throw(ArgumentError("either `interval` or `dt` must be set to a positive value"))
    end

    sorting_callback! = SortingCallback(interval, 0.0)

    # The first one is the `condition`, the second the `affect!`
    return DiscreteCallback(sorting_callback!, sorting_callback!,
                            initialize=initial_sort ? initial_sort! :
                                       initialize_sorting_callback!,
                            save_positions=(false, false))
end

# `initialize`
function initial_sort!(cb::DiscreteCallback{<:Any, <:SortingCallback}, u, t, integrator)
    cb.affect!(integrator)

    return cb
end

# `initialize` with `initial_sort=false` should not trigger sorting.
function initialize_sorting_callback!(cb::DiscreteCallback{<:Any, <:SortingCallback},
                                      u, t, integrator)
    sorting_callback = cb.affect!

    # Only update the last sorting time, but don't trigger sorting.
    sorting_callback.last_t = integrator.t

    return cb
end

# `condition` with `interval`
function (sorting_callback!::SortingCallback{Int})(u, t, integrator)
    (; interval) = sorting_callback!

    # Don't sort when the simulation is finished.
    return !isfinished(integrator) && condition_integrator_interval(integrator, interval)
end

# `condition` with `dt`
function (sorting_callback!::SortingCallback)(u, t, integrator)
    (; interval, last_t) = sorting_callback!

    # Sort in the next time step after `dt` has elapsed since the last sorting.
    # Don't sort when the simulation is finished.
    return !isfinished(integrator) && (t - last_t) > interval
end

# `affect!`
function (sorting_callback!::SortingCallback)(integrator)
    semi = integrator.p.semi
    v_ode, u_ode = integrator.u.x

    @trixi_timeit timer() "sorting callback" begin
        sort_particles_callback!(v_ode, u_ode, semi, particle_sorting(semi))
    end

    # Update the last sorting time in the callback struct.
    sorting_callback!.last_t = integrator.t

    # Sorting changes the ODE state ordering and introduces a derivative discontinuity.
    derivative_discontinuity!(integrator, true)

    return integrator
end

# Particles are not sorted by the neighborhood search, so sort them here.
function sort_particles_callback!(v_ode, u_ode, semi, ::Nothing)
    foreach_system(semi) do system
        v = wrap_v(v_ode, system, semi)
        u = wrap_u(u_ode, system, semi)

        sort_particles!(system, v, u, semi)
    end
end

# When the neighborhood search sorts the particles in every update,
# the system arrays are already sorted. Reorder the integration arrays
# to the (sorted) order of the system arrays, so that copying them to sorted arrays
# in every `kick!` is faster (see `particle_sorting.jl`).
function sort_particles_callback!(v_ode, u_ode, semi, ::ParticleSorting)
    apply_system_order!(v_ode, u_ode, semi)
end

sort_particles!(system, v, u, semi) = system

function sort_particles!(system::RequiresSortingSystem, v, u, semi)
    nhs = get_neighborhood_search(system, semi)

    sort_particles!(system, v, u, nhs, semi)
end

function sort_particles!(system::RequiresSortingSystem, v, u, nhs, semi)
    throw(ArgumentError("`SortingCallback` can only be used with a `GridNeighborhoodSearch`"))
end

# The `CombinedNHSHandler` returns a `GridNHSPair`. Sort by the grid of the neighbor search,
# since each NHS in the `CombinedGridNeighborhoodSearch` uses the same grid.
function sort_particles!(system::RequiresSortingSystem, v, u,
                         nhs::PointNeighbors.GridNHSPair, semi)
    sort_particles!(system, v, u, nhs.neighbor_search, semi)
end

# TODO: Sort also masses and particle spacings for variable smoothing lengths.
function sort_particles!(system::RequiresSortingSystem, v, u,
                         nhs::GridNeighborhoodSearch, semi)
    cell_coords = allocate(semi.parallelization_backend, SVector{ndims(system), Int},
                           nparticles(system))
    @threaded semi for particle in each_active_particle(system)
        point_coords = current_coords(u, system, particle)
        cell_coords[particle] = PointNeighbors.cell_coords(point_coords, nhs)
    end

    # Sort the cells in column-major order (the first coordinate varies fastest), which is
    # the order of the cell indices of a `FullGridCellList` and therefore the order of
    # a neighborhood search that sorts the points in every update.
    # Note that `reverse` reverses the order of the coordinates, not the sorting order.
    # TODO `sortperm` works on CUDA but not (yet) on Metal
    perm = sortperm(transfer2cpu(cell_coords), by=reverse)

    sort_system!(system, v, u, perm, system.buffer)

    return system
end

function sort_system!(system, v, u, perm, buffer::Nothing)
    system_coords = current_coordinates(u, system)
    system_velocity = current_velocity(v, system)
    system_density = current_density(v, system)
    system_pressure = current_pressure(v, system)

    system_coords .= system_coords[:, perm]
    system_velocity .= system_velocity[:, perm]
    system_pressure .= system_pressure[perm]
    system_density .= system_density[perm]

    return system
end

function initial_sort(::DiscreteCallback{<:Any, <:SortingCallback, typeof(initial_sort!)})
    return true
end

function initial_sort(::DiscreteCallback{<:Any, <:SortingCallback,
                                         typeof(initialize_sorting_callback!)})
    return false
end

function Base.show(io::IO, cb::DiscreteCallback{<:Any, <:SortingCallback{Int}})
    @nospecialize cb # reduce precompilation time
    print(io, "SortingCallback(interval=", cb.affect!.interval, ", initial_sort=",
          initial_sort(cb), ")")
end

function Base.show(io::IO,
                   cb::DiscreteCallback{<:Any, <:SortingCallback})
    @nospecialize cb # reduce precompilation time
    print(io, "SortingCallback(dt=", cb.affect!.interval, ", initial_sort=",
          initial_sort(cb), ")")
end

function Base.show(io::IO, ::MIME"text/plain",
                   cb::DiscreteCallback{<:Any, <:SortingCallback{Int}})
    @nospecialize cb # reduce precompilation time

    if get(io, :compact, false)
        show(io, cb)
    else
        sorting_cb = cb.affect!
        setup = [
            "interval" => sorting_cb.interval,
            "initial_sort" => initial_sort(cb) ? "yes" : "no"
        ]
        summary_box(io, "SortingCallback", setup)
    end
end

function Base.show(io::IO, ::MIME"text/plain",
                   cb::DiscreteCallback{<:Any, <:SortingCallback})
    @nospecialize cb # reduce precompilation time

    if get(io, :compact, false)
        show(io, cb)
    else
        sorting_cb = cb.affect!
        setup = [
            "dt" => sorting_cb.interval,
            "initial_sort" => initial_sort(cb) ? "yes" : "no"
        ]
        summary_box(io, "SortingCallback", setup)
    end
end
