@doc raw"""
    OpenBoundarySystem(boundary_zone::BoundaryZone;
                       fluid_system::AbstractFluidSystem, buffer_size::Integer,
                       boundary_model, calculate_flow_rate=false)

Open boundary system for in- and outflow particles.

# Arguments
- `boundary_zone`: See [`BoundaryZone`](@ref).

# Keywords
- `fluid_system`: The corresponding fluid system
- `boundary_model`: Boundary model (see [Open Boundary Models](@ref open_boundary_models))
- `calculate_flow_rate=false`: Set to `true` to calculate the volumetric flow rate through each boundary zone.
                               This value is automatically enabled when using [`RCRWindkesselModel`](@ref).
                               Otherwise, it is useful only for postprocessing.
                               When enabled, velocities are interpolated at the sampling points
                               defined in each [`BoundaryZone`](@ref) and integrated to compute the flow rate.
                               Requires `sample_points` to be configured in all boundary zones.
                               Disable flow rate computation to save computational cost (default).
- `pressure_acceleration`: Pressure acceleration formulation for the system. Required only
                           when using [`BoundaryModelDynamicalPressureZhang`](@ref).
                           Defaults to the formulation from `fluid_system` if applicable; otherwise, `nothing`.
- `shifting_technique`: [Shifting technique](@ref shifting) or [transport velocity formulation](@ref transport_velocity_formulation)
                        for this system. Defaults to the technique used by `fluid_system`.
                        As of now, only supported for [`BoundaryModelDynamicalPressureZhang`](@ref).

!!! warning "Experimental Implementation"
    This is an experimental feature and may change in any future releases.
"""
struct OpenBoundarySystem{BM, ELTYPE, NDIMS, IC, FS, FSI, K, SL, ARRAY1D, BC, FC, BZI, BZ,
                          B, PF, ST, C} <: AbstractSystem{NDIMS}
    boundary_model                    :: BM
    initial_condition                 :: IC
    fluid_system                      :: FS
    fluid_system_index                :: FSI
    smoothing_kernel                  :: K
    smoothing_length                  :: SL
    mass                              :: ARRAY1D # Array{ELTYPE, 1}: [particle]
    volume                            :: ARRAY1D # Array{ELTYPE, 1}: [particle]
    boundary_candidates               :: BC      # Array{Bool, 1}: [particle]
    fluid_candidates                  :: FC      # Array{Bool, 1}: [particle]
    boundary_zone_indices             :: BZI     # Array{UInt8, 1}: [particle]
    boundary_zones                    :: BZ
    buffer                            :: B
    pressure_acceleration_formulation :: PF
    shifting_technique                :: ST
    calculate_flow_rate               :: Bool
    cache                             :: C
end

function OpenBoundarySystem(boundary_model, initial_condition, fluid_system,
                            fluid_system_index, smoothing_kernel, smoothing_length, mass,
                            volume, boundary_candidates, fluid_candidates,
                            boundary_zone_indices, boundary_zone, buffer,
                            pressure_acceleration, shifting_technique, calculate_flow_rate,
                            cache)
    OpenBoundarySystem{typeof(boundary_model), eltype(mass), ndims(initial_condition),
                       typeof(initial_condition), typeof(fluid_system),
                       typeof(fluid_system_index), typeof(smoothing_kernel),
                       typeof(smoothing_length), typeof(mass),
                       typeof(boundary_candidates), typeof(fluid_candidates),
                       typeof(boundary_zone_indices), typeof(boundary_zone), typeof(buffer),
                       typeof(pressure_acceleration), typeof(shifting_technique),
                       typeof(cache)}(boundary_model, initial_condition, fluid_system,
                                      fluid_system_index, smoothing_kernel,
                                      smoothing_length, mass, volume, boundary_candidates,
                                      fluid_candidates, boundary_zone_indices,
                                      boundary_zone, buffer, pressure_acceleration,
                                      shifting_technique, calculate_flow_rate, cache)
end

function OpenBoundarySystem(boundary_zones::Union{BoundaryZone, Nothing}...;
                            fluid_system::AbstractFluidSystem, buffer_size::Integer,
                            boundary_model, calculate_flow_rate=false,
                            pressure_acceleration=fluid_system.pressure_acceleration_formulation,
                            shifting_technique=boundary_model isa
                                               BoundaryModelDynamicalPressureZhang ?
                                               shifting_technique(fluid_system) : nothing,
                            density_diffusion=boundary_model isa
                                              BoundaryModelDynamicalPressureZhang ?
                                              density_diffusion(fluid_system) : nothing)
    boundary_zones_ = filter(bz -> !isnothing(bz), boundary_zones)

    if boundary_model isa BoundaryModelDynamicalPressureZhang &&
       !isnothing(shifting_technique)
        # When dynamical pressure is used with shifting, the shifting is ramped up until
        # it reaches the full value at two compact supports away from the free surface
        # of the boundary zone.
        # In order to prevent discontinuities in the shifting velocity, the boundary zone
        # must be wide enough to accommodate this ramping region.
        check_boundary_zone_widths(boundary_zones_, fluid_system)
    end

    initial_conditions = union((bz.initial_condition for bz in boundary_zones_)...)

    if any(<=(0), initial_conditions.mass)
        throw(ArgumentError("open boundary particle masses must be positive"))
    end
    initial_volume = vcat(initial_conditions.mass ./ initial_conditions.density,
                          zeros(eltype(initial_conditions), buffer_size))

    buffer = SystemBuffer(nparticles(initial_conditions), buffer_size)

    initial_conditions = allocate_buffer(initial_conditions, buffer)

    mass = copy(initial_conditions.mass)
    volume = similar(initial_conditions.density)

    cache = (; initial_volume,
             create_cache_shifting(initial_conditions, shifting_technique)...,
             create_cache_open_boundary(boundary_model, fluid_system, initial_conditions,
                                        density_diffusion, calculate_flow_rate,
                                        boundary_zones_)...)

    if any(pr -> isa(pr, RCRWindkesselModel), cache.pressure_reference_values)
        calculate_flow_rate = true
    end

    fluid_system_index = Ref(0)

    smoothing_kernel = system_smoothing_kernel(fluid_system)
    smoothing_length = initial_smoothing_length(fluid_system)

    if has_variable_smoothing_length(fluid_system)
        refinement = get_refinement(fluid_system)
        NDIMS = ndims(initial_conditions)
        smoothing_length = map(mass) do m
            spacing = root_ndims(m / refinement.reference_density, Val(NDIMS))
            spacing_to_smoothing_length(fluid_system, spacing)
        end
    end

    boundary_candidates = fill(false, nparticles(initial_conditions))
    fluid_candidates = fill(false, nparticles(fluid_system))

    boundary_zone_indices = zeros(Int, nparticles(initial_conditions))

    # Create new `BoundaryZone`s with `reference_values` set to `nothing` for type stability.
    # `reference_values` are only used as API feature to temporarily store the reference values
    # in the `BoundaryZone`, but they are not used in the actual simulation.
    # The reference values are extracted above in the "create cache" function
    # and then stored in `system.cache` as a `Tuple`.
    boundary_zones_new = map(zone -> @set(zone.reference_values = nothing), boundary_zones_)

    return OpenBoundarySystem(boundary_model, initial_conditions, fluid_system,
                              fluid_system_index, smoothing_kernel, smoothing_length, mass,
                              volume, boundary_candidates, fluid_candidates,
                              boundary_zone_indices, boundary_zones_new, buffer,
                              pressure_acceleration, shifting_technique,
                              calculate_flow_rate, cache)
end

function initialize!(system::OpenBoundarySystem, semi)
    (; boundary_zones) = system

    update_boundary_zone_indices!(system, initial_coordinates(system), boundary_zones, semi)

    return system
end

# Skip during restart, as boundary zone indices are updated in `restore_previous_state!`
initialize_restart!(system::OpenBoundarySystem, semi) = system

function create_cache_open_boundary(boundary_model, fluid_system, initial_condition,
                                    density_diffusion, calculate_flow_rate, boundary_zones)
    reference_values = map(bz -> bz.reference_values, boundary_zones)
    ELTYPE = eltype(initial_condition)

    # Separate `reference_values` into pressure, density and velocity reference values
    pressure_reference_values = map(ref -> ref.reference_pressure, reference_values)
    density_reference_values = map(ref -> ref.reference_density, reference_values)
    velocity_reference_values = map(ref -> ref.reference_velocity, reference_values)

    cache = (; pressure_reference_values, density_reference_values,
             velocity_reference_values)

    if calculate_flow_rate ||
       any(pr -> isa(pr, RCRWindkesselModel), cache.pressure_reference_values)
        if any(zone -> isnothing(zone.cache.sample_points), boundary_zones)
            throw(ArgumentError("`sample_points` must be specified for all boundary zones when " *
                                "`calculate_flow_rate` is true.\n" *
                                "Use `sample_points=:default` to automatically generate sample points."))
        end

        boundary_zones_flow_rate = ntuple(i -> Ref(zero(ELTYPE)),
                                          Val(length(boundary_zones)))
        cache = (; boundary_zones_flow_rate, cache...)
    end

    if boundary_model isa BoundaryModelCharacteristicsLastiwka
        characteristics = zeros(ELTYPE, 3, nparticles(initial_condition))
        previous_characteristics = zeros(ELTYPE, 3, nparticles(initial_condition))

        return (; characteristics, previous_characteristics,
                pressure=copy(initial_condition.pressure),
                density=copy(initial_condition.density), cache...)

    elseif boundary_model isa BoundaryModelDynamicalPressureZhang
        # A separate array for the boundary pressure is required,
        # since it is specified independently from the computed pressure for the momentum equation.
        pressure_boundary = copy(initial_condition.pressure)

        # The first entry of the density vector can be used,
        # as it was already verified in `allocate_buffer` that the density array is constant.
        density_rest = first(initial_condition.density)

        cache = (; density_diffusion,
                 create_cache_density_diffusion(initial_condition, density_diffusion)...,
                 pressure_boundary, density_rest, cache...)

        if fluid_system isa EntropicallyDampedSPHSystem
            # Density and pressure is stored in `v`
            return cache
        else
            # Only density is stored in `v`
            return (; pressure=copy(initial_condition.pressure), cache...)
        end
    else
        return (;
                pressure=copy(initial_condition.pressure),
                density=copy(initial_condition.density), cache...)
    end
end

timer_name(::OpenBoundarySystem) = "open_boundary"
vtkname(system::OpenBoundarySystem) = "open_boundary"

function Base.show(io::IO, system::OpenBoundarySystem)
    @nospecialize system # reduce precompilation time

    print(io, "OpenBoundarySystem{", ndims(system), "}(")
    print(io, ") with ", nparticles(system), " particles")
end

function Base.show(io::IO, ::MIME"text/plain", system::OpenBoundarySystem)
    @nospecialize system # reduce precompilation time

    if get(io, :compact, false)
        show(io, system)
    else
        summary_header(io, "OpenBoundarySystem{$(ndims(system))}")
        summary_line(io, "#particles", nparticles(system))
        summary_line(io, "#buffer_particles", system.buffer.buffer_size)
        summary_line(io, "#boundary_zones", length(system.boundary_zones))
        summary_line(io, "fluid system", type2string(system.fluid_system))
        summary_line(io, "boundary model", type2string(system.boundary_model))
        if system.boundary_model isa BoundaryModelDynamicalPressureZhang
            summary_line(io, "density diffusion", density_diffusion(system))
            summary_line(io, "shifting technique", shifting_technique(system))
        end
        for (i, pm) in enumerate(system.cache.pressure_reference_values)
            !isa(pm, AbstractPressureModel) && continue
            summary_line(io, "pressure model", type2string(pm) * " (in boundary zone $i)")
        end
        summary_footer(io)
    end
end

@inline function Base.eltype(::OpenBoundarySystem{<:Any, ELTYPE}) where {ELTYPE}
    return ELTYPE
end

@inline buffer(system::OpenBoundarySystem) = system.buffer

# The `UpdateCallback` is required to update particle positions between time steps
@inline requires_update_callback(system::OpenBoundarySystem, semi) = true

@inline acceleration_source(system::OpenBoundarySystem) = system.fluid_system.acceleration

@inline function v_nvariables(system::OpenBoundarySystem)
    return ndims(system)
end

@inline function shifting_technique(system::OpenBoundarySystem)
    return system.shifting_technique
end

@inline density_calculator(system::OpenBoundarySystem) = nothing

system_sound_speed(system::OpenBoundarySystem) = system_sound_speed(system.fluid_system)

@inline hydrodynamic_mass(system::OpenBoundarySystem, particle) = system.mass[particle]

@propagate_inbounds function current_velocity(v, system::OpenBoundarySystem)
    return view(v, 1:ndims(system), :)
end

@inline function current_density(v, system::OpenBoundarySystem)
    return system.cache.density
end

@inline function current_pressure(v, system::OpenBoundarySystem)
    return system.cache.pressure
end

@inline function set_particle_pressure!(v, system::OpenBoundarySystem, particle, pressure)
    current_pressure(v, system)[particle] = pressure

    return v
end

@inline function set_particle_density!(v, system::OpenBoundarySystem, particle, density)
    current_density(v, system)[particle] = density

    return v
end

@propagate_inbounds function set_particle_mass!(system::OpenBoundarySystem, particle,
                                                mass)
    system.mass[particle] = mass

    return system
end

function calculate_dt(v_ode, u_ode, cfl_number, system::OpenBoundarySystem, semi)
    # Open boundaries don't affect the timestep calculation
    return Inf
end

@inline function set_velocity!(du, v, u, system::OpenBoundarySystem, semi, t)
    @threaded semi for particle in each_integrated_particle(system)
        boundary_zone = current_boundary_zone(system, particle)

        pos = @inbounds current_coords(u, system, particle)
        v_particle = @inbounds reference_velocity(boundary_zone, v, system,
                                                  particle, pos, t)

        # This is zero unless a shifting technique is used
        delta_v_ = @inbounds delta_v(system, particle)

        for i in 1:ndims(system)
            @inbounds du[i, particle] = v_particle[i] + delta_v_[i]
        end
    end

    return du
end

function update_positions!(system::OpenBoundarySystem, v, u, v_ode, u_ode, semi, t)
    nhs = get_neighborhood_search(system.fluid_system, system, semi)

    # `GridNeighborhoodSearch` with a `FullGridCellList` requires a bounding box.
    # This function deactivates particles that move outside the bounding box to prevent
    # simulation crashes.
    # Note that deactivating particles is only possible in combination with a 'SystemBuffer'.
    deactivate_out_of_bounds_particles!(system, buffer(system), nhs, v_ode, u_ode, semi)
end

function update_boundary_interpolation!(system::OpenBoundarySystem, v, u, v_ode, u_ode,
                                        semi, t)
    update_boundary_model!(system, system.boundary_model, v, u, v_ode, u_ode, semi, t)
    update_shifting!(system, shifting_technique(system), v, u, v_ode, u_ode, semi)

    @trixi_timeit timer() "update density diffusion" update!(density_diffusion(system),
                                                             v, u, system, semi)
end

# This function is called by the `UpdateCallback`, as the integrator array might be modified
function update_open_boundary_eachstep!(system::OpenBoundarySystem, v_ode, u_ode,
                                        semi, t, integrator)
    (; boundary_model) = system

    @trixi_timeit timer() "update open boundary" begin
        u = wrap_u(u_ode, system, semi)
        v = wrap_v(v_ode, system, semi)

        # This must be called before `update_pressure_model!` and `check_domain!`
        # to ensure quantities remain consistent with the current simulation state.
        calculate_flow_rate!(system, v_ode, u_ode, semi)

        @trixi_timeit timer() "check domain" check_domain!(system, v, u, v_ode, u_ode, semi)

        update_pressure_model!(system, v, u, semi, integrator.dt)

        # Update density, pressure and velocity based on the specific boundary model
        @trixi_timeit timer() "update boundary quantities" begin
            update_boundary_quantities!(system, boundary_model, v, u, v_ode, u_ode, semi, t)
        end
    end

    # Activating or deactivating boundary particles introduces a derivative discontinuity.
    derivative_discontinuity!(integrator, true)

    return system
end

update_open_boundary_eachstep!(system, v_ode, u_ode, semi, t, integrator) = system

function calculate_flow_rate!(system::OpenBoundarySystem{<:Any, ELTYPE, NDIMS},
                              v_ode, u_ode, semi) where {ELTYPE, NDIMS}
    system.calculate_flow_rate || return system

    @trixi_timeit timer() "flow rate calculation" begin
        (; boundary_zones) = system
        (; boundary_zones_flow_rate) = system.cache

        foreach_noalloc_zip(boundary_zones,
                            boundary_zones_flow_rate) do (boundary_zone, flow_rate)
            (; face_normal) = boundary_zone
            (; sample_velocity, area_increment) = boundary_zone.cache

            interpolate_velocity!(system, boundary_zone, v_ode, u_ode, semi)

            # Compute volumetric flow rate: Q = ∫ v ⋅ n dA
            velocities = reinterpret(reshape, SVector{NDIMS, ELTYPE}, sample_velocity)
            flow_rate[] = area_increment * sum(v -> dot(v, -face_normal), velocities)
        end
    end

    return system
end

function check_domain!(system, v, u, v_ode, u_ode, semi)
    (; boundary_zones, boundary_candidates, fluid_candidates, fluid_system) = system

    u_fluid = wrap_u(u_ode, fluid_system, semi)
    v_fluid = wrap_v(v_ode, fluid_system, semi)
    periodic_box = get_neighborhood_search(fluid_system, system, semi).periodic_box

    boundary_candidates .= false

    # Check the boundary particles whether they're leaving the boundary zone
    @threaded semi for particle in each_integrated_particle(system)
        particle_coords = PointNeighbors.periodic_coords(current_coords(u, system,
                                                                        particle),
                                                         periodic_box)

        # Check if boundary particle is outside the boundary zone
        boundary_zone = current_boundary_zone(system, particle)
        if !is_in_boundary_zone(boundary_zone, particle_coords)
            boundary_candidates[particle] = true
        end
    end

    crossed_boundary_particles = findall(boundary_candidates)
    available_fluid_particles = findall(==(false), fluid_system.buffer.active_particle)

    @assert length(crossed_boundary_particles)<=length(available_fluid_particles) "Not enough fluid buffer particles available"

    # Convert open boundary particles in the fluid domain to fluid particles
    @threaded semi for i in eachindex(crossed_boundary_particles)
        particle = crossed_boundary_particles[i]
        particle_new = available_fluid_particles[i]

        boundary_zone = current_boundary_zone(system, particle)
        convert_particle!(system, fluid_system, boundary_zone, particle, particle_new,
                          v, u, v_fluid, u_fluid, periodic_box)
    end

    update_system_buffer!(system.buffer)
    update_system_buffer!(fluid_system.buffer)

    fluid_candidates .= false

    # Check the fluid particles whether they're entering the boundary zone
    @threaded semi for fluid_particle in each_integrated_particle(fluid_system)
        fluid_coords = PointNeighbors.periodic_coords(current_coords(u_fluid, fluid_system,
                                                                     fluid_particle),
                                                      periodic_box)

        # Check if fluid particle is in any boundary zone
        for boundary_zone in boundary_zones
            if is_in_boundary_zone(boundary_zone, fluid_coords)
                fluid_candidates[fluid_particle] = true
            end
        end
    end

    crossed_fluid_particles = findall(fluid_candidates)
    available_boundary_particles = findall(==(false), system.buffer.active_particle)

    @assert length(crossed_fluid_particles)<=length(available_boundary_particles) "Not enough boundary buffer particles available"

    # Convert fluid particles in the open boundary zone to open boundary particles
    @threaded semi for i in eachindex(crossed_fluid_particles)
        particle = crossed_fluid_particles[i]
        particle_new = available_boundary_particles[i]

        convert_particle!(fluid_system, system, particle, particle_new,
                          v, u, v_fluid, u_fluid, periodic_box)
    end

    update_system_buffer!(system.buffer)
    update_system_buffer!(fluid_system.buffer)

    # Since particles have been transferred, the neighborhood searches must be updated
    update_nhs!(semi, u_ode)

    update_boundary_zone_indices!(system, u, boundary_zones, semi)

    return system
end

# Buffer particle is outside the boundary zone
@inline function convert_particle!(system::OpenBoundarySystem, fluid_system,
                                   boundary_zone, particle, particle_new,
                                   v, u, v_fluid, u_fluid, periodic_box)
    # Position relative to the origin of the transition face
    nonperiodic_coords = current_coords(u, system, particle)
    particle_coords = PointNeighbors.periodic_coords(nonperiodic_coords, periodic_box)
    relative_position = particle_coords - boundary_zone.zone_origin

    # Check if particle is in- or outside the fluid domain.
    # `face_normal` is always pointing into the fluid domain.
    # Since this function is called for a particle that left the boundary zone,
    # it is sufficient to check if the dot product between the relative position and the face normal is negative
    # to determine if it exited the boundary zone through the free surface (outflow).
    if dot(relative_position, boundary_zone.face_normal) < 0
        # Particle is outside the fluid domain
        deactivate_particle!(system, particle, v, u)

        return system
    end

    # Activate a new particle in simulation domain
    transfer_particle!(fluid_system, system, particle, particle_new,
                       v_fluid, u_fluid, v, u, periodic_box)

    # Set the target spacing of the new fluid particle when using refinement
    initialize_refined_particle!(fluid_system, particle_new)

    # Reset position of boundary particle back to the beginning of the boundary zone.
    # If we translated it by exactly `zone_width` along `-face_normal`, rounding
    # errors could place it just outside the zone. To avoid this, use a slightly
    # shorter distance (`zone_width - eps(zone_width)`), which guarantees the final
    # position stays inside the boundary zone.
    reset_dist = boundary_zone.zone_width - eps(boundary_zone.zone_width)
    reset_vector = -boundary_zone.face_normal * reset_dist
    for dim in 1:ndims(system)
        u[dim, particle] += reset_vector[dim]
    end

    # Verify the particle remains inside the boundary zone after the reset; deactivate it if not.
    particle_coords = current_coords(u, system, particle)
    if !is_in_boundary_zone(boundary_zone, particle_coords)
        deactivate_particle!(system, particle, v, u)

        return system
    end

    impose_rest_density!(v, system, particle, system.boundary_model)

    # Ensure the mass matches the density and the original volume of the open boundary
    # particle (falling back to the zone spacing for buffer slots that received a fluid
    # particle). A recycled particle may carry the mass and smoothing length of a fluid
    # particle that entered the zone, so both must be restored.
    boundary_zone = current_boundary_zone(system, particle)
    initial_vol = @inbounds system.cache.initial_volume[particle]
    volume = initial_vol > 0 ? initial_vol :
             power_ndims(boundary_zone.initial_condition.particle_spacing,
                         Val(ndims(system)))
    set_variable_particle_mass!(system, particle,
                                current_density(v, system, particle) * volume)

    if has_variable_smoothing_length(system)
        spacing = root_ndims(volume, Val(ndims(system)))
        smoothing_length_reset = spacing_to_smoothing_length(system, spacing)
        set_particle_smoothing_length!(system, particle, smoothing_length_reset)
    end

    impose_rest_pressure!(v, system, particle, system.boundary_model)

    return system
end

# Fluid particle is in boundary zone
@inline function convert_particle!(fluid_system::AbstractFluidSystem, system,
                                   particle, particle_new, v, u, v_fluid, u_fluid,
                                   periodic_box)
    # Activate particle in boundary zone
    transfer_particle!(system, fluid_system, particle, particle_new,
                       v, u, v_fluid, u_fluid, periodic_box)

    # This slot now holds a converted fluid particle, so clear any original inflow volume
    @inbounds system.cache.initial_volume[particle_new] = zero(eltype(system))

    # Deactivate particle in interior domain
    deactivate_particle!(fluid_system, particle, v_fluid, u_fluid)

    return fluid_system
end

@inline function transfer_particle!(system_new, system_old, particle_old, particle_new,
                                    v_new, u_new, v_old, u_old, periodic_box)
    # Activate new particle
    system_new.buffer.active_particle[particle_new] = true

    # Transfer densities
    density = current_density(v_old, system_old, particle_old)
    set_particle_density!(v_new, system_new, particle_new, density)

    # Transfer pressure
    pressure = current_pressure(v_old, system_old, particle_old)
    set_particle_pressure!(v_new, system_new, particle_new, pressure)

    # Transfer mass
    mass = hydrodynamic_mass(system_old, particle_old)
    set_variable_particle_mass!(system_new, particle_new, mass)

    # Transfer smoothing length
    h = smoothing_length(system_old, particle_old)
    set_particle_smoothing_length!(system_new, particle_new, h)

    nonperiodic_coords = current_coords(u_old, system_old, particle_old)
    particle_coords = PointNeighbors.periodic_coords(nonperiodic_coords, periodic_box)

    # Exchange position and velocity
    for dim in 1:ndims(system_new)
        u_new[dim, particle_new] = particle_coords[dim]
        v_new[dim, particle_new] = v_old[dim, particle_old]
    end

    return system_new
end

function write_v0!(v0, system::OpenBoundarySystem)
    # This is as fast as a loop with `@inbounds`, but it's GPU-compatible
    indices = CartesianIndices(system.initial_condition.velocity)
    copyto!(v0, indices, system.initial_condition.velocity, indices)

    write_v0!(v0, system, system.boundary_model)

    return v0
end

write_v0!(v0, system::OpenBoundarySystem, boundary_model) = v0

function write_u0!(u0, system::OpenBoundarySystem)
    (; initial_condition) = system

    # This is as fast as a loop with `@inbounds`, but it's GPU-compatible
    indices = CartesianIndices(initial_condition.coordinates)
    copyto!(u0, indices, initial_condition.coordinates, indices)

    return u0
end

# To account for boundary effects in the viscosity term of the RHS, use the viscosity model
# of the neighboring particle systems.
@inline function viscosity_model(system::OpenBoundarySystem,
                                 neighbor_system::AbstractFluidSystem)
    return neighbor_system.viscosity
end

@inline function viscosity_model(system::OpenBoundarySystem,
                                 neighbor_system::AbstractBoundarySystem)
    return neighbor_system.boundary_model.viscosity
end

# When the neighbor is an `OpenBoundarySystem`, just use the viscosity of the `FluidSystem` instead
@inline function viscosity_model(system, neighbor_system::OpenBoundarySystem)
    return neighbor_system.fluid_system.viscosity
end

function system_data(system::OpenBoundarySystem, dv_ode, du_ode, v_ode, u_ode, semi)
    v = wrap_v(v_ode, system, semi)
    u = wrap_u(u_ode, system, semi)

    coordinates = current_coordinates(u, system)
    velocity = current_velocity(v, system)
    density = current_density(v, system)
    pressure = current_pressure(v, system)

    return (; coordinates, velocity, density, pressure)
end

function available_data(::OpenBoundarySystem)
    return (:coordinates, :velocity, :density, :pressure)
end

# One face of the boundary zone is the transition to the fluid domain.
# The face opposite to this transition face is a free surface.
@inline function modify_shifting_at_free_surfaces!(system::OpenBoundarySystem, u, semi)
    (; fluid_system, cache) = system

    @threaded semi for particle in each_integrated_particle(system)
        boundary_zone = current_boundary_zone(system, particle)

        particle_coords = current_coords(u, system, particle)

        # The zone origin lies within the transition plane between boundary zone and fluid domain
        dist_to_transition = dot(particle_coords - boundary_zone.zone_origin,
                                 -boundary_zone.face_normal)
        dist_free_surface = boundary_zone.zone_width - dist_to_transition

        # Width of the free-surface region where shifting is disabled.
        free_surface_region_width = compact_support(system_smoothing_kernel(system),
                                                    initial_smoothing_length(system))
        # Width of the ramp region behind the free-surface region where shifting is ramped
        # from zero to the unmodified value.
        ramp_width = free_surface_region_width

        if dist_free_surface <= free_surface_region_width
            # The free-surface region is the layer within one compact support of the
            # free surface. Shifting is disabled there to avoid shifting particles with
            # incomplete support.
            for dim in 1:ndims(system)
                index = linear_index_vector(dim, particle, Val(ndims(system)))
                cache.delta_v[index] = zero(eltype(system))
            end
        elseif dist_free_surface < free_surface_region_width + ramp_width
            # Between one and two compact supports from the free surface, shifting is
            # ramped from zero to the unmodified shifting velocity with a kernel-weighted
            # transition.
            # According to our experiments, the proposed alternative approaches lead to particle disorder:
            # - Sun et al. 2017: only use surface-tangential component
            # - Zhang et al. 2025: disable shifting entirely
            # Use the smoothing length of the zone, like the region widths above, and not
            # the one of the particle, which can be a carried larger one.
            kernel_ = system_smoothing_kernel(system)
            h_zone = initial_smoothing_length(system)
            kernel_max = kernel(kernel_, 0, h_zone)
            # Distance from the area where full shifting is applied.
            dist_from_ramp_end = free_surface_region_width + ramp_width - dist_free_surface
            shifting_weight = kernel(kernel_, dist_from_ramp_end, h_zone) / kernel_max
            delta_v_ramped = delta_v(system, particle) * shifting_weight
            for dim in 1:ndims(system)
                index = linear_index_vector(dim, particle, Val(ndims(system)))
                cache.delta_v[index] = delta_v_ramped[dim]
            end
        end
    end

    return system
end

function interpolate_velocity!(system::OpenBoundarySystem, boundary_zone,
                               v_ode, u_ode, semi)
    (; sample_points, sample_velocity, shepard_coefficient) = boundary_zone.cache
    h_a = initial_smoothing_length(system)
    smoothing_kernel = system_smoothing_kernel(system)

    set_zero!(shepard_coefficient)
    set_zero!(sample_velocity)

    # Pre-check array bounds before interpolation loop
    points = axes(sample_points, 2)
    @boundscheck checkbounds(shepard_coefficient, points)
    @boundscheck checkbounds(sample_velocity, 1:ndims(system), points)

    # Shepard-normalized interpolation:
    #   v(p) = (Σ_b v_b V_b W_pb) / (Σ_b V_b W_pb)
    foreach_system_wrapped(semi, v_ode,
                           u_ode) do neighbor_system, v_neighbor, u_neighbor
        if !use_open_boundary_interpolation_neighbor(neighbor_system)
            # Not a valid interpolation neighbor, ignore this system.
            return
        end

        if !has_system_interaction(system, neighbor_system, semi)
            # No interaction between these systems.
            return
        end

        neighbor_coords = current_coordinates(u_neighbor, neighbor_system)

        # We can do this because we require the neighborhood search to support querying neighbors
        # of arbitrary positions (see `PointNeighbors.requires_update` and `check_configuration`).
        # Call `PointNeighbors.foreach_point_neighbor` directly because `sample_points`
        # are arbitrary positions, not particles of `system`.
        neighborhood_search = get_neighborhood_search(system, neighbor_system, semi)
        parallelization_backend = semi.parallelization_backend
        foreach_point_neighbor(sample_points, neighbor_coords, neighborhood_search;
                               points,
                               parallelization_backend) do point, neighbor,
                                                           pos_diff, distance
            m_b = @inbounds hydrodynamic_mass(neighbor_system, neighbor)
            rho_b = @inbounds current_density(v_neighbor, neighbor_system, neighbor)
            volume_b = m_b / rho_b

            # Fetch the neighbor's variable smoothing length and calculate the symmetric average
            h_b = @inbounds pair_smoothing_length(neighbor_system, neighbor, h_a)
            h_ab = average_smoothing_length(h_a, h_b)
            W_ab = kernel(smoothing_kernel, distance, h_ab)
            @inbounds shepard_coefficient[point] += volume_b * W_ab

            velocity_neighbor_ = @inbounds current_velocity(v_neighbor, neighbor_system,
                                                            neighbor)
            velocity_neighbor = @inbounds viscous_velocity(v_neighbor, neighbor_system,
                                                           neighbor, velocity_neighbor_)
            for i in axes(velocity_neighbor, 1)
                @inbounds sample_velocity[i,
                                          point] += velocity_neighbor[i] * volume_b * W_ab
            end
        end
    end

    @threaded semi for point in points
        if @inbounds shepard_coefficient[point] > eps(eltype(shepard_coefficient))
            for i in axes(sample_velocity, 1)
                @inbounds sample_velocity[i, point] /= shepard_coefficient[point]
            end
        end
    end

    return system
end

function restart_u(system::OpenBoundarySystem, data)
    coords_total = zeros(coordinates_eltype(system), u_nvariables(system),
                         n_integrated_particles(system))
    coords_total .= coordinates_eltype(system)(1e16)

    # Since only active particles are written during saving, the loaded `data` contains
    # only active particles. These are placed at the beginning of the array, leaving the
    # inactive buffer particles at the end. Thus, we can safely activate the first N particles.
    coords_active = data.coordinates
    for particle in axes(coords_active, 2)
        for dim in 1:ndims(system)
            coords_total[dim, particle] = coords_active[dim, particle]
        end
    end

    system.buffer.active_particle .= false
    system.buffer.active_particle[1:size(coords_active, 2)] .= true

    update_system_buffer!(system.buffer)

    return coords_total
end

function restart_v(system::OpenBoundarySystem, data)
    v_total = zeros(eltype(system), v_nvariables(system),
                    n_integrated_particles(system))

    # Since only active particles are written during saving, the loaded `data` contains
    # only active particles. These are placed at the beginning of the array, leaving the
    # inactive buffer particles at the end. Thus, we can safely activate the first N particles.
    v_active = zeros(eltype(system), v_nvariables(system), size(data.velocity, 2))

    v_active[1:ndims(system), :] = data.velocity
    write_density_and_pressure!(v_active, system.fluid_system,
                                density_calculator(system), data.pressure, data.density)

    for particle in axes(v_active, 2)
        for i in axes(v_active, 1)
            v_total[i, particle] = v_active[i, particle]
        end
    end

    return v_total
end

function restore_previous_state!(system::OpenBoundarySystem, values, file)
    # We cannot simply use `update_boundary_zone_indices!` because rounding errors during file I/O
    # may result in particles being located outside their intended boundary zone, even though they
    # were written as active particles.
    set_zero!(system.boundary_zone_indices)

    system.boundary_zone_indices[each_integrated_particle(system)] .= values.zone_id

    # With a fluid with particle refinement, the particles carry the masses and smoothing
    # lengths of the fluid particles that entered the boundary zones
    if has_variable_smoothing_length(system)
        check_refinement_restart_data(values, (:mass, :smoothing_length), file)
        restore_masses_and_smoothing_lengths!(system, values)
    end

    if any(pm -> isa(pm, AbstractPressureModel), system.cache.pressure_reference_values)
        for (i, pressure_model) in enumerate(system.cache.pressure_reference_values)
            if pressure_model isa AbstractPressureModel
                pressure_model.pressure[] = values[Symbol(:boundary_zone_pressure_, i)]
                pressure_model.flow_rate[] = values[Symbol(:Q_, i)]
            end
        end
    end

    return system
end

# Open-boundary interpolation should reconstruct the surrounding fluid-like velocity field.
# Therefore, only actual fluid systems and other open-boundary particles contribute;
# rigid bodies, walls, and other non-fluid systems are intentionally excluded.
@inline use_open_boundary_interpolation_neighbor(::AbstractFluidSystem) = true

@inline use_open_boundary_interpolation_neighbor(::OpenBoundarySystem) = true

@inline use_open_boundary_interpolation_neighbor(system) = false

function check_configuration(system::OpenBoundarySystem, systems, neighborhood_search)
    (; boundary_model, boundary_zones) = system

    # Store index of the fluid system. This is necessary for re-linking
    # in case we use Adapt.jl to create a new semidiscretization.
    fluid_system_index = findfirst(==(system.fluid_system), systems)
    system.fluid_system_index[] = fluid_system_index

    if boundary_model isa BoundaryModelCharacteristicsLastiwka &&
       any(zone -> zone.is_bidirectional, boundary_zones)
        throw(ArgumentError("`BoundaryModelCharacteristicsLastiwka` needs a directed boundary zone. " *
                            "Please specify `InFlow()` or `OutFlow()` instead of `BidirectionalFlow()`."))
    end

    if first(PointNeighbors.requires_update(neighborhood_search))
        throw(ArgumentError("`OpenBoundarySystem` requires a neighborhood search " *
                            "that does not require an update for the first set of coordinates (e.g. `GridNeighborhoodSearch`). " *
                            "See the PointNeighbors.jl documentation for more details."))
    end
end

function check_boundary_zone_widths(boundary_zones, fluid_system)
    support = compact_support(system_smoothing_kernel(fluid_system),
                              initial_smoothing_length(fluid_system))
    minimum_width = 2 * support

    for (i, zone) in enumerate(boundary_zones)
        if zone.zone_width < minimum_width
            throw(ArgumentError("boundary zone $i has width $(zone.zone_width), " *
                                "but must be at least two compact supports " *
                                "($(minimum_width))"))
        end
    end

    return nothing
end

# The open boundary has no refinement of its own, but it carries the per-particle
# smoothing lengths of the fluid particles that enter it.
@inline function has_variable_smoothing_length(system::OpenBoundarySystem)
    return has_variable_smoothing_length(system.fluid_system)
end

@inline function spacing_to_smoothing_length(system::OpenBoundarySystem, particle_spacing)
    return spacing_to_smoothing_length(system.fluid_system, particle_spacing)
end

# Spacing from the mass, using the reference density of the fluid's refinement
@inline function particle_spacing(system::OpenBoundarySystem, particle)
    return particle_spacing(system, get_refinement(system.fluid_system), particle)
end
