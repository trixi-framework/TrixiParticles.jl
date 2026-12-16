module NoSlipStokesMode

using TrixiParticles, OrdinaryDiffEqLowStorageRK
using LinearAlgebra: dot

const TP = TrixiParticles
amplitude(t, nu) = exp(-nu * pi^2 * t)
velocity(y, t, nu) = amplitude(t, nu) * sinpi(y)

function channel(n, solver, mode, corrected, nu, t_end; no_slip=true)
    n >= 16 || throw(ArgumentError("use at least 16 particles per axis"))
    solver in (:wcsph, :edac) || throw(ArgumentError("unknown solver: $solver"))
    mode in (:continuity, :summation) || throw(ArgumentError("unknown density mode: $mode"))
    dx = 1 / n
    h = 2.5dx
    kernel = WendlandC6Kernel{2}()
    radius = TP.compact_support(kernel, h)
    tank = RectangularTank(dx, (1.0, 1.0), (1.0, 1.0), 1.0;
                           faces=(false, false, true, true),
                           n_layers=ceil(Int, radius / dx),
                           velocity=x -> SVector(velocity(x[2], 0.0, nu), 0.0))
    summation = mode === :summation
    viscosity = ViscosityAdami(; nu)
    common = (; smoothing_kernel=kernel, smoothing_length=h, viscosity,
              density_calculator=summation ? SummationDensity() : ContinuityDensity(),
              density_correction=summation ? ShepardKernelCorrection() : nothing,
              gradient_correction=corrected ? GradientCorrection() : nothing,
              pressure_acceleration=TP.inter_particle_averaged_pressure,
              shifting_technique=ConsistentShiftingSun2019())
    fluid = if solver === :edac
        EntropicallyDampedSPHSystem(tank.fluid; common..., sound_speed=10.0)
    else
        eos = StateEquationCole(sound_speed=10.0, reference_density=1.0, exponent=1)
        diffusion = summation ? nothing : DensityDiffusionMolteniColagrossi(delta=0.1)
        WeaklyCompressibleSPHSystem(tank.fluid; common..., state_equation=eos,
                                    density_diffusion=diffusion)
    end
    model = BoundaryModelDummyParticles(tank.boundary; fluid_system=fluid,
                                        viscosity=no_slip ? viscosity : nothing)
    wall = WallBoundarySystem(tank.boundary, model)
    box = PeriodicBox(min_corner=(0.0, -2radius), max_corner=(1.0, 1 + 2radius))
    search = GridNeighborhoodSearch{2}(; periodic_box=box)
    semi = Semidiscretization(fluid, wall; neighborhood_search=search,
                              parallelization_backend=SerialBackend())
    return semidiscretize(semi, (0.0, t_end); reset_threads=false)
end

# Isolate the fluid RHS due to the two walls. The continuum force on the
# fluid per unit periodic length at t=0 is -2ρνπ, from the two wall shears.
function initial_drag(ode, nu)
    semi = ode.p.semi
    fluid, wall = semi.systems
    v, u = ode.u0.x
    TP.update_systems_and_nhs(v, u, semi, 0.0)
    GC.@preserve v u begin
        vf, uf = TP.wrap_v(v, fluid, semi), TP.wrap_u(u, fluid, semi)
        dv = zeros(eltype(v), size(vf))
        TP.interact!(dv, vf, uf, TP.wrap_v(v, wall, semi), TP.wrap_u(u, wall, semi),
                     fluid, wall, semi)
        return dot(fluid.mass, view(dv, 1, :)) / (-2nu * pi)
    end
end

function run_case(n, solver, mode, corrected, nu, t_end, n_intervals)
    ode = channel(n, solver, mode, corrected, nu, t_end)
    semi = ode.p.semi
    fluid = first(semi.systems)
    drag_ratio = initial_drag(ode, nu)
    times = range(0.0, t_end; length=n_intervals + 1)
    h = TP.initial_smoothing_length(fluid)
    sol = solve(ode, RDPK3SpFSAL49(); abstol=1e-8, reltol=1e-4,
                dtmax=min(h / 44, h^2 / (8nu)), tstops=times, saveat=times,
                save_everystep=false, callback=UpdateCallback())
    sol.retcode == ReturnCode.Success && sol.t ≈ times ||
        error("incomplete no-slip solve: $(sol.retcode)")
    mass = fluid.mass
    initial_momentum = dot(mass, view(fluid.initial_condition.velocity, 1, :))
    radius = TP.compact_support(fluid.smoothing_kernel, h)
    history = map(eachindex(sol.t)) do i
        t = sol.t[i]
        v, u = sol.u[i].x
        GC.@preserve v u begin
            coords = TP.current_coordinates(TP.wrap_u(u, fluid, semi), fluid)
            y = view(coords, 2, :)
            vf = TP.wrap_v(v, fluid, semi)
            clearance = min.(y, 1 .- y)
            band = clearance .< radius
            any(band) && !all(band) || error("empty no-slip sample region")
            exact = velocity.(y, t, nu)
            ux, uy = view(vf, 1, :), view(vf, 2, :)
            err = abs2.(ux - exact) + abs2.(uy)
            rel(mask) = sqrt(dot(mass[mask], err[mask]) /
                             dot(mass[mask], abs2.(exact[mask])))
            momentum = dot(mass, ux) / initial_momentum
            (; t, wall_error=rel(band), interior_error=rel(.!band), momentum,
             exact_momentum=amplitude(t, nu), clearance_dx=n * minimum(clearance))
        end
    end
    summary = (; n, solver, mode, corrected, nu, t_end, drag_ratio,
               wall_error=maximum(r -> r.wall_error, history),
               interior_error=maximum(r -> r.interior_error, history),
               momentum_error=maximum(r -> abs(r.momentum - r.exact_momentum), history),
               clearance_dx=minimum(r -> r.clearance_dx, history))
    return summary, history
end

end # module NoSlipStokesMode
