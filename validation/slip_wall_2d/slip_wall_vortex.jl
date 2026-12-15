module SlipWallVortex

using TrixiParticles, OrdinaryDiffEqLowStorageRK
using LinearAlgebra: dot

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
                 frozen=false, wall_gradient=gradient, wall_depth=1, h_over_dx=2.5,
                 reflect_viscosity=false, dynamic_mass=false,
                 reflect_continuity=false, reflect_edac=false)
    n >= 16 || throw(ArgumentError("use at least 16 particles per axis"))
    solver in (:wcsph, :edac) || throw(ArgumentError("unknown solver: $solver"))
    density_mode in (:continuity, :summation) ||
        throw(ArgumentError("unknown density mode: $density_mode"))
    wall_depth in (1, 2, :auto) || throw(ArgumentError("wall_depth must be 1, 2 or :auto"))
    isfinite(h_over_dx) && 0 < 4h_over_dx < n || throw(ArgumentError("invalid h_over_dx"))
    dynamic_mass && !(solver === :wcsph && density_mode === :summation) &&
        throw(ArgumentError("dynamic mass requires WCSPH summation"))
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
    p0(x) = pressure(x, 0.0, nu)
    rho0 = solver === :wcsph ? (x -> TP.inverse_state_equation(eos, p0(x))) : 1.0
    v0 = frozen ? (0.0, 0.0) : (x -> velocity(x, 0.0, nu))
    ic = InitialCondition(; coordinates=tank.fluid.coordinates, density=rho0, pressure=p0,
                          velocity=v0, particle_spacing=dx)

    summation = density_mode === :summation
    common = (; smoothing_kernel=kernel, smoothing_length=h,
              density_calculator=summation ? SummationDensity() : ContinuityDensity(),
              density_correction=summation ? ShepardKernelCorrection() : nothing,
              gradient_correction=correction(gradient),
              viscosity=frozen ? nothing : ViscosityAdami(; nu),
              shifting_technique=frozen ? nothing : ConsistentShiftingSun2019(),
              pressure_acceleration=TP.inter_particle_averaged_pressure)
    fluid = if solver === :edac
        EntropicallyDampedSPHSystem(ic; sound_speed, alpha=0.5,
                                    average_pressure_reduction=true, common...)
    else
        diffusion = summation ? nothing : DensityDiffusionMolteniColagrossi(delta=0.1)
        WeaklyCompressibleSPHSystem(ic; state_equation=eos, density_diffusion=diffusion,
                                    common...)
    end
    model = BoundaryModelDummyParticles(tank.boundary; fluid_system=fluid,
                                        gradient_correction=correction(wall_gradient),
                                        viscosity=nothing,
                                        boundary_density_calculator=AdamiPressureExtrapolation())
    free_slip = if reflect_viscosity || dynamic_mass || reflect_continuity || reflect_edac
        PlanarFreeSlip(; axis=2, lower=0.0, upper=1.0, reflect_viscosity, dynamic_mass,
                       reflect_continuity, reflect_edac)
    end
    wall = WallBoundarySystem(tank.boundary, model; free_slip)
    # Periodic in x. Leave enough space beyond the dummy particles that the periodic
    # y images of the two outermost layers cannot interact, even on the coarsest grid.
    pad = layers * dx + radius
    box = PeriodicBox(min_corner=(0.0, -pad), max_corner=(1.0, 1 + pad))
    semi = Semidiscretization(fluid, wall; parallelization_backend=SerialBackend(),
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

function measure_flow(v, u, semi, t, nu)
    fluid = first(semi.systems)
    mass = fluid.mass
    TP.update_systems_and_nhs(v, u, semi, t)
    GC.@preserve v u begin
        vf = TP.wrap_v(v, fluid, semi)
        coords = TP.current_coordinates(TP.wrap_u(u, fluid, semi), fluid)
        wall, clearance = regions(coords, fluid)
        v_ref = [velocity(x, t, nu) for x in eachcol(coords)]
        err = [TP.current_velocity(vf, fluid, a) - v_ref[a] for a in eachindex(mass)]
        norm2 = [sum(abs2, vel) for vel in v_ref]
        tangential = relative_l2(abs2.(first.(err)), norm2, mass, wall)
        normal = relative_l2(abs2.(last.(err)), norm2, mass, wall)
        p_ref = [pressure(x, t, nu) for x in eachcol(coords)]
        dp = TP.current_pressure(vf, fluid) - p_ref
        # One pressure datum for the whole fluid (not one offset per region).
        dp .-= dot(mass, dp) / sum(mass)
        p2 = abs2.(p_ref)
        return (; time=t, wall_tangential_error=tangential, wall_normal_error=normal,
                interior_velocity_error=relative_l2([sum(abs2, v) for v in err], norm2,
                                                    mass, .!wall),
                wall_pressure_error=relative_l2(abs2.(dp), p2, mass, wall),
                interior_pressure_error=relative_l2(abs2.(dp), p2, mass, .!wall),
                clearance, wall_count=count(wall), interior_count=count(!, wall))
    end
end

function run_case(n, solver, density_mode, gradient, nu, sound_speed, t_end, n_intervals;
                  wall_gradient=gradient, wall_depth=1, h_over_dx=2.5,
                  reflect_viscosity=false, dynamic_mass=false,
                  reflect_continuity=false, reflect_edac=false)
    params = (n, solver, density_mode, gradient, nu, sound_speed, t_end)
    options = (; wall_gradient, wall_depth, h_over_dx, reflect_viscosity, dynamic_mass,
               reflect_continuity, reflect_edac)
    force = measure_force(problem(params...; frozen=true, options...))
    ode = problem(params...; options...)
    h = TP.initial_smoothing_length(first(ode.p.semi.systems))
    times = range(0.0, t_end; length=n_intervals + 1)
    sol = solve(ode, RDPK3SpFSAL49(); abstol=1e-8, reltol=1e-4,
                dtmax=min(h / (4 * (sound_speed + 1)), h^2 / (8nu)),
                tstops=times, saveat=times, save_everystep=false, callback=UpdateCallback())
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
