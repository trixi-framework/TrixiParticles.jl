module SlipWallVortex

using TrixiParticles, OrdinaryDiffEqLowStorageRK
using LinearAlgebra: dot
using Random: Xoshiro

const TP = TrixiParticles

# Taylor–Green on the unit square with its symmetry planes at y=0 and y=1.
# Unlike a no-slip vortex, the tangential velocity is nonzero at these walls.
amplitude(t, nu) = exp(-8pi^2 * nu * t)
function velocity(x, t, nu)
    sx, cx = sincospi(2x[1])
    sy, cy = sincospi(2x[2])
    return amplitude(t, nu) * SVector(sx * cy, -cx * sy)
end
function pressure(x, t, nu)
    return amplitude(t, nu)^2 * (cospi(4x[1]) + cospi(4x[2])) / 4
end
pressure_force(x) = pi * SVector(sinpi(4x[1]), sinpi(4x[2])) # at t=0, rho_ref=1

function correction(name)
    name === :none && return nothing
    name === :gradient && return GradientCorrection()
    name === :mixed && return MixedKernelGradientCorrection()
    name === :kernel && return KernelCorrection()
    name === :blended && return BlendedGradientCorrection(0.5)
    throw(ArgumentError("unknown gradient correction: $name"))
end

function problem(n::Integer, solver, density_mode, gradient, nu, sound_speed, t_end;
                 frozen=false, geometry=:wall, h_over_dx=2.5, seed=nothing,
                 constant_pressure=nothing, shepard=true, alpha=0.5, delta=0.1,
                 wall_gradient=gradient, wall_depth=1, reflect_viscosity=false,
                 reflect_continuity=false, reflect_edac=false, reflect_diffusion=false,
                 limit_normal_shift=false,
                 reflect_summation=false, pressure_order=0, prepare_wall_model=nothing,
                 dynamic_mass=false, diffusion_model=:standard, shifting=(!frozen),
                 shifting_technique=shifting ? ConsistentShiftingSun2019() : nothing,
                 viscosity=frozen ? nothing : ViscosityAdami(; nu), source_terms=nothing,
                 backend=SerialBackend(),
                 wall_viscosity=geometry === :stokes ? ViscosityAdami(; nu) : nothing)
    n >= 16 || throw(ArgumentError("use at least 16 particles per axis"))
    solver in (:wcsph, :edac) || throw(ArgumentError("unknown solver: $solver"))
    density_mode in (:continuity, :summation) ||
        throw(ArgumentError("unknown density mode: $density_mode"))
    wall_depth in (1, 2, :auto) || throw(ArgumentError("wall_depth must be 1, 2 or :auto"))
    isfinite(h_over_dx) && 0 < 4h_over_dx < n || throw(ArgumentError("invalid h_over_dx"))
    dynamic_mass && !(solver === :wcsph && density_mode === :summation) &&
        throw(ArgumentError("dynamic mass requires WCSPH summation"))
    use_planes = reflect_viscosity || dynamic_mass || reflect_continuity || reflect_edac ||
                 reflect_diffusion || limit_normal_shift || reflect_summation
    geometry !== :wall && use_planes &&
        throw(ArgumentError("planar slip controls require geometry=:wall"))
    diffusion_model in (:standard, :antuono) ||
        throw(ArgumentError("unknown diffusion model"))
    diffusion_model === :antuono && !(solver===:wcsph && density_mode===:continuity) &&
        throw(ArgumentError("Antuono requires WCSPH continuity"))
    geometry in (:wall, :periodic, :stokes) || throw(ArgumentError("unknown geometry"))
    dx = 1 / n
    h = h_over_dx * dx
    kernel = WendlandC6Kernel{2}()
    radius = TP.compact_support(kernel, h)
    # Corrected dummies within one support radius need their own full stencil.
    depth = wall_depth === :auto ? (wall_gradient === :none ? 1 : 2) : wall_depth
    layers = depth * ceil(Int, radius / dx)
    tank = RectangularTank(dx, (1.0, 1.0), (1.0, 1.0), 1.0;
                           faces=(false, false, true, true),
                           n_layers=layers)
    eos = StateEquationCole(; sound_speed, reference_density=1.0, exponent=1)
    coordinates = tank.fluid.coordinates
    if !isnothing(seed)
        rng = Xoshiro(seed)
        coordinates = coordinates + (rand(rng, Float64, 2, n^2) .- 0.5) .* (0.2dx)
    end
    p0(x) = isnothing(constant_pressure) ?
            (geometry === :stokes ? 0.0 : pressure(x, 0.0, nu)) : constant_pressure
    rho0 = solver === :wcsph ? (x -> TP.inverse_state_equation(eos, p0(x))) : 1.0
    v0 = frozen ? (0.0, 0.0) :
         (x -> geometry === :stokes ? SVector(sinpi(x[2]), 0.0) : velocity(x, 0.0, nu))
    ic = InitialCondition(; coordinates, density=rho0, pressure=p0,
                          velocity=v0, particle_spacing=dx)

    summation = density_mode === :summation
    common = (; smoothing_kernel=kernel, smoothing_length=h,
              density_calculator=summation ? SummationDensity() : ContinuityDensity(),
              density_correction=summation && shepard ? ShepardKernelCorrection() : nothing,
              gradient_correction=correction(gradient),
              viscosity, source_terms,
              shifting_technique,
              pressure_acceleration=TP.inter_particle_averaged_pressure)
    fluid = if solver === :edac
        EntropicallyDampedSPHSystem(ic; sound_speed, alpha,
                                    average_pressure_reduction=true, common...)
    else
        diffusion = if summation || iszero(delta)
            nothing
        elseif diffusion_model === :antuono
            DensityDiffusionAntuono(; delta)
        else
            DensityDiffusionMolteniColagrossi(; delta)
        end
        WeaklyCompressibleSPHSystem(ic; state_equation=eos, density_diffusion=diffusion,
                                    common...)
    end
    if geometry === :periodic
        box = PeriodicBox(min_corner=(0.0, 0.0), max_corner=(1.0, 1.0))
        semi = Semidiscretization(fluid; parallelization_backend=backend,
                                  neighborhood_search=GridNeighborhoodSearch{2}(periodic_box=box))
        return semidiscretize(semi, (0.0, t_end); reset_threads=false)
    end
    model = BoundaryModelDummyParticles(tank.boundary; fluid_system=fluid,
                                        gradient_correction=correction(wall_gradient),
                                        viscosity=wall_viscosity,
                                        boundary_density_calculator=AdamiPressureExtrapolation(reconstruction_order=pressure_order))
    if !isnothing(prepare_wall_model)
        model = prepare_wall_model(model, tank.boundary)
    end
    free_slip = if use_planes
        PlanarFreeSlip(; axis=2, lower=0.0, upper=1.0, reflect_viscosity, dynamic_mass,
                       reflect_continuity, reflect_edac, reflect_diffusion,
                       limit_normal_shift, reflect_summation)
    end
    wall = WallBoundarySystem(tank.boundary, model; free_slip)
    # Periodic in x. Leave enough space beyond the dummy particles that the periodic
    # y images of the two outermost layers cannot interact, even on the coarsest grid.
    pad = layers * dx + radius
    box = PeriodicBox(min_corner=(0.0, -pad), max_corner=(1.0, 1 + pad))
    semi = Semidiscretization(fluid, wall; parallelization_backend=backend,
                              neighborhood_search=GridNeighborhoodSearch{2}(periodic_box=box))
    return semidiscretize(semi, (0.0, t_end); reset_threads=false)
end

distance_to_wall(y) = min(y, 1-y)
function regions(coords, fluid)
    radius = TP.compact_support(fluid.smoothing_kernel, TP.initial_smoothing_length(fluid))
    distance = distance_to_wall.(view(coords, 2, :))
    wall = distance .< radius
    any(wall) && !all(wall) || error("empty wall or interior sample")
    return wall, minimum(distance)
end

function relative_l2(error2, ref2, mass, mask)
    m = view(mass, mask)
    return sqrt(dot(m, view(error2, mask)) / dot(m, view(ref2, mask)))
end

function measure_force(ode)
    semi = ode.p.semi
    fluid = first(semi.systems)
    v, u = ode.u0.x
    dv = zero(v)
    TP.kick!(dv, v, u, ode.p, 0.0)
    GC.@preserve u dv begin
        coords = TP.current_coordinates(TP.wrap_u(u, fluid, semi), fluid)
        wall, _ = regions(coords, fluid)
        df = TP.wrap_v(dv, fluid, semi)
        ref = pressure_force.(eachcol(coords))
        error = [sum(abs2, TP.current_velocity(df, fluid, a) - ref[a])
                 for a in eachindex(ref)]
        norm2 = [sum(abs2, f) for f in ref]
        return (; wall_force_error=relative_l2(error, norm2, fluid.mass, wall),
                interior_force_error=relative_l2(error, norm2, fluid.mass, .!wall))
    end
end

function flow_regions(v, u, semi, t, nu; extra=false, periodic=false, stokes=false)
    fluid = first(semi.systems)
    mass = fluid.mass
    TP.update_systems_and_nhs(v, u, semi, t)
    GC.@preserve v u begin
        vf = TP.wrap_v(v, fluid, semi)
        coords = TP.current_coordinates(TP.wrap_u(u, fluid, semi), fluid)
        y = view(coords, 2, :)
        d = distance_to_wall.(periodic ? mod.(y, 1) : y)
        masks = region_masks(d, fluid; extra)
        v_ref = [stokes ? SVector(exp(-nu * pi^2 * t) * sinpi(x[2]), 0.0) :
                 velocity(x, t, nu) for x in eachcol(coords)]
        err = [TP.current_velocity(vf, fluid, a) - v_ref[a] for a in eachindex(mass)]
        norm2 = [sum(abs2, vel) for vel in v_ref]
        ex2, ey2 = abs2.(first.(err)), abs2.(last.(err))
        ev2 = [sum(abs2, vel) for vel in err]
        p_ref = [stokes ? 0.0 : pressure(x, t, nu) for x in eachcol(coords)]
        dp = TP.current_pressure(vf, fluid) - p_ref
        # One pressure datum for the whole fluid (not one offset per region).
        dp .-= dot(mass, dp) / sum(mass)
        # Stokes has zero exact pressure: report absolute RMS there.
        p2 = stokes ? ones(length(mass)) : abs2.(p_ref)
        dp2 = abs2.(dp)
        return map(masks) do mask
            (; time=t, count=count(mask), mass=sum(view(mass, mask)), clearance=minimum(d),
             tangential=relative_l2(ex2, norm2, mass, mask),
             normal=relative_l2(ey2, norm2, mass, mask),
             velocity=relative_l2(ev2, norm2, mass, mask),
             pressure=relative_l2(dp2, p2, mass, mask))
        end
    end
end

function region_masks(d, fluid; extra=true)
    radius = TP.compact_support(fluid.smoothing_kernel, TP.initial_smoothing_length(fluid))
    wall = d .< radius
    masks = (; wall, interior=(.!wall))
    extra && (masks = (; masks..., whole=trues(length(d)), strip=d .< 1/8, core=d .>= 3/8))
    all(any, masks) || error("empty spatial sample")
    return masks
end

function measure_flow(v, u, semi, t, nu)
    wall, interior = flow_regions(v, u, semi, t, nu)
    return (; time=t, wall_tangential_error=wall.tangential, wall_normal_error=wall.normal,
            interior_velocity_error=interior.velocity, wall_pressure_error=wall.pressure,
            interior_pressure_error=interior.pressure, wall.clearance,
            wall_count=wall.count, interior_count=interior.count)
end

function integrate(ode, nu, sound_speed, times; dt_factor=1.0, tol_factor=1.0)
    h = TP.initial_smoothing_length(first(ode.p.semi.systems))
    cap = min(h / (4 * (sound_speed + 1)), h^2 / (8nu))
    return solve(ode, RDPK3SpFSAL49(); abstol=1e-8 * tol_factor, reltol=1e-4 * tol_factor,
                 dtmax=dt_factor * cap, tstops=times, saveat=times, save_everystep=false,
                 callback=UpdateCallback())
end

function run_case(n, solver, density_mode, gradient, nu, sound_speed, t_end, n_intervals;
                  wall_gradient=gradient, wall_depth=1, h_over_dx=2.5,
                  reflect_viscosity=false, dynamic_mass=false,
                  reflect_continuity=false, reflect_edac=false, reflect_diffusion=false,
                  limit_normal_shift=false, reflect_summation=false, pressure_order=0)
    params = (n, solver, density_mode, gradient, nu, sound_speed, t_end)
    options = (; wall_gradient, wall_depth, h_over_dx, reflect_viscosity, dynamic_mass,
               reflect_continuity, reflect_edac, reflect_diffusion, limit_normal_shift,
               reflect_summation, pressure_order)
    force = measure_force(problem(params...; frozen=true, options...))
    ode = problem(params...; options...)
    times = range(0.0, t_end; length=n_intervals + 1)
    sol = integrate(ode, nu, sound_speed, times)
    sol.retcode == ReturnCode.Success && sol.t ≈ times ||
        error("incomplete slip-wall solve: $(sol.retcode)")
    history = [measure_flow(state.x..., ode.p.semi, t, nu)
               for (state, t) in zip(sol.u, sol.t)]
    summary = (; n, solver, density_mode, gradient, nu, sound_speed, t_end, options...,
               force...,
               max_tangential=maximum(r -> r.wall_tangential_error, history),
               max_normal=maximum(r -> r.wall_normal_error, history),
               max_interior_velocity=maximum(r -> r.interior_velocity_error, history),
               max_wall_pressure=maximum(r -> r.wall_pressure_error, history),
               max_interior_pressure=maximum(r -> r.interior_pressure_error, history),
               min_clearance_dx=n * minimum(r -> r.clearance, history))
    return summary, history
end

function check_case(row, bounds)
    setup = (row.n, row.solver, row.density_mode, row.gradient, row.wall_gradient)
    all(isfinite,
        (row.wall_force_error, row.interior_force_error, row.max_tangential,
         row.max_normal, row.max_interior_velocity, row.max_wall_pressure,
         row.max_interior_pressure, row.min_clearance_dx)) ||
        error("non-finite slip-wall error for $setup")
    row.min_clearance_dx >= 0 || error("a particle crossed a slip wall in $setup")
    if !isnothing(bounds)
        for (metric, limit) in pairs(bounds)
            row[metric] <= limit || error("$setup: $metric = $(row[metric]) exceeds $limit")
        end
    end
    return nothing
end

end # module SlipWallVortex
