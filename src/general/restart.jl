# Check that there is one restart file for each system with the name of the system.
# This is checked before the files are read.
check_restart_files(semi, restart_with::Nothing) = semi

function check_restart_files(semi, restart_with::Tuple{Vararg{String}})
    # Check number of systems
    if length(semi.systems) != length(restart_with)
        throw(ArgumentError("number of systems in `semi` does not match number of restart files provided " *
                            "in `restart_with`"))
    end

    # Check that systems match
    expected_system_names = system_names(semi.systems)
    foreach_system(semi) do system
        system_index = system_indices(system, semi)
        filename = restart_with[system_index]
        expected_system_name = expected_system_names[system_index]
        if !occursin(expected_system_name, basename(splitext(filename)[1]))
            throw(ArgumentError("Filename '$filename' for system $system_index does not contain expected name '$expected_system_name'. " *
                                "Expected a VTK file for system of type $(nameof(typeof(system)))."))
        end
    end

    return semi
end

# Update `v0_ode` and `u0_ode` with the data from the restart files
function set_initial_conditions!(v0_ode, u0_ode, semi, restart_with::Tuple{Vararg{String}})
    foreach_noalloc_zip(semi.systems, restart_with) do (system, restart_file)
        v0_system = wrap_v(v0_ode, system, semi)
        u0_system = wrap_u(u0_ode, system, semi)

        restart_data = vtk2trixi(restart_file; create_initial_condition=false)
        v_restart = restart_v(system, restart_data)
        u_restart = restart_u(system, restart_data)

        v0_system .= Adapt.adapt(semi.parallelization_backend, v_restart)
        u0_system .= Adapt.adapt(semi.parallelization_backend, u_restart)

        restore_previous_state!(system, restart_file)
    end
end

# Compute a new `tspan` based on the restart files
function time_span(tspan, restart_with::Tuple{Vararg{String}})
    # Read restart times from all files.
    # The `InitialCondition` is not needed and cannot be created from files written with
    # particle refinement, which have a different particle spacing for each particle.
    restart_times = [vtk2trixi(file; create_initial_condition=false).time
                     for file in restart_with]
    t_restart = convert(eltype(tspan), first(restart_times))

    # Check if all restart files have the same time
    if !all(isapprox(t, t_restart) for t in restart_times)
        throw(ArgumentError("all restart files must start from the same time"))
    end

    if !isapprox(tspan[1], t_restart)
        @info "Adjusting initial time from $(tspan[1]) to restart time $t_restart"
    end

    return (t_restart, tspan[2])
end

function write_density_and_pressure!(v_restart, system, density_calculator,
                                     pressure, density)
    return v_restart
end

function write_density_and_pressure!(v_restart, system,
                                     density_calculator::ContinuityDensity,
                                     pressure, density)
    v_restart[end, :] = density

    return v_restart
end

function write_density_and_pressure!(v_restart, system::EntropicallyDampedSPHSystem,
                                     density_calculator::ContinuityDensity,
                                     pressure, density)
    v_restart[end, :] = density
    v_restart[ndims(system) + 1, :] = pressure

    return v_restart
end

function write_density_and_pressure!(v_restart, system::EntropicallyDampedSPHSystem,
                                     density_calculator::SummationDensity,
                                     pressure, density)
    v_restart[ndims(system) + 1, :] = pressure

    return v_restart
end

restore_previous_state!(system, restart_file) = system

function restore_previous_state!(system::AbstractFluidSystem, restart_file)
    return restore_previous_state!(system, get_refinement(system), restart_file)
end

restore_previous_state!(system, ::Nothing, restart_file) = system

# Restore the data that changes with particle refinement (see `write2vtk_refinement!`).
# `restart_u` has already placed the particles of the file at the beginning of the system.
function restore_previous_state!(system, refinement, restart_file)
    (; reference_density) = refinement
    (; target_spacing) = system.cache

    data = vtk2trixi(restart_file; create_initial_condition=false)
    check_refinement_restart_data(data, (:mass, :smoothing_length, :target_spacing),
                                  restart_file)
    restore_masses_and_smoothing_lengths!(system, data)

    n_restart = length(data.mass)
    target_spacing[1:n_restart] .= data.target_spacing

    # The inactive particles are initialized as in `resize_system!`.
    # Their values are set when they are activated.
    spacing_inactive = system.initial_condition.particle_spacing
    mass_inactive = reference_density * spacing_inactive^ndims(system)
    for particle in (n_restart + 1):nparticles(system)
        set_particle_mass!(system, particle, mass_inactive)
        set_particle_smoothing_length!(system, particle, initial_smoothing_length(system))
        target_spacing[particle] = spacing_inactive
    end

    # The particles are already graded, so the startup rounds are skipped
    system.cache.needs_startup[] = false

    return system
end

# Restore the masses and smoothing lengths of the particles of the restart file, which
# `restart_u` has placed at the beginning of the system
function restore_masses_and_smoothing_lengths!(system, data)
    for particle in eachindex(data.mass)
        set_particle_mass!(system, particle, data.mass[particle])
        set_particle_smoothing_length!(system, particle, data.smoothing_length[particle])
    end

    return system
end

function check_refinement_restart_data(data, fields, restart_file)
    missing_fields = filter(field -> !haskey(data, field), fields)
    isempty(missing_fields) && return data

    throw(ArgumentError("restart file '$restart_file' has no field(s) " *
                        join(("'$field'" for field in missing_fields), ", ") * ". " *
                        "Systems with particle refinement can only be restarted from " *
                        "files that were written by a simulation with particle refinement"))
end

function initialize_neighborhood_searches!(semi, u0_ode,
                                           restart_with::Tuple{Vararg{String}})
    foreach_system(semi) do system
        foreach_system(semi) do neighbor
            initialize_neighborhood_search!(semi, system, neighbor, u0_ode)
        end
    end

    return semi
end

function initialize_neighborhood_search!(semi, system, neighbor, u0_ode)
    # TODO Initialize after adapting to the GPU.
    # Currently, this cannot use `semi.parallelization_backend`
    # because data is still on the CPU.
    PointNeighbors.initialize!(get_neighborhood_search(system, neighbor, semi),
                               initial_restart_coordinates(system, u0_ode, semi),
                               initial_restart_coordinates(neighbor, u0_ode, semi),
                               eachindex_y=each_active_particle(neighbor),
                               parallelization_backend=PolyesterBackend())
    return semi
end

function initialize_neighborhood_search!(semi, system::TotalLagrangianSPHSystem,
                                         neighbor::TotalLagrangianSPHSystem, u0_ode)
    # For TLSPH, the self-interaction NHS is already initialized in the system constructor
    return semi
end

function initial_restart_coordinates(system, u0_ode, semi)
    # Transfer to CPU if data is on the GPU. Do nothing if already on CPU.
    return transfer2cpu(wrap_u(u0_ode, system, semi))
end

function initial_restart_coordinates(system::Union{WallBoundarySystem,
                                                   AbstractStructureSystem}, u0_ode, semi)
    return initial_coordinates(system)
end

function initialize!(semi::Semidiscretization, restart_with::Tuple{Vararg{String}})
    foreach_system(semi) do system
        # Initialize this system
        initialize_restart!(system, semi)
    end

    return semi
end

initialize_restart!(system, semi) = initialize!(system, semi)
