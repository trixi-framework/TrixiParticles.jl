using TrixiParticles
using OrdinaryDiffEqLowStorageRK
using CSV: CSV

include("tgv_protocol.jl")
include("tgv_transport_comparison.jl")
include("rotating_core.jl")

resolutions = (32, 64, 96)
methods = (:strain, :adami, :global_sun, :projected_sun)
seeds = (1234,)
turns = 2.0
sound_speed = 10.0
dt_scale = 1.0
output_directory = joinpath("out", "corrections_periodic", "rotating_core")

function rotating_core_run(n, method, ic, c, stop, step_factor)
    dx = 1 / n
    shifting = if method === :strain
        SunShiftingStudy.local_sun(3.6, c)
    elseif method === :auto
        SunShiftingStudy.local_sun(:auto, c)
    elseif method === :adami
        TransportVelocityAdami(background_pressure=c^2)
    elseif method === :global_sun
        ConsistentShiftingSun2019(sound_speed_factor=(64 / n) / c)
    elseif method === :projected_sun
        SunShiftingStudy.projected_sun(ConsistentShiftingSun2019(sound_speed_factor=1/c),
                                       5)
    elseif method === :no_shift
        nothing
    else
        throw(ArgumentError("unknown rotating-core shift: $method"))
    end
    eos = StateEquationCole(sound_speed=c, reference_density=1.0, exponent=1)
    fluid = WeaklyCompressibleSPHSystem(ic; state_equation=eos,
                                        smoothing_kernel=WendlandC6Kernel{2}(),
                                        smoothing_length=2.5dx,
                                        density_calculator=SummationDensity(),
                                        density_correction=ShepardKernelCorrection(),
                                        gradient_correction=GradientCorrection(),
                                        shifting_technique=shifting, viscosity=nothing,
                                        pressure_acceleration=TrixiParticles.inter_particle_averaged_pressure)
    box = PeriodicBox(min_corner=[0.0, 0.0], max_corner=[1.0, 1.0])
    semi = Semidiscretization(fluid;
                              neighborhood_search=GridNeighborhoodSearch{2}(periodic_box=box))
    problem = semidiscretize(semi, (0.0, stop))
    times = range(0, stop; length=ceil(Int, 20c * stop) + 1)
    sol = solve(problem, RDPK3SpFSAL49(); abstol=1e-8, reltol=1e-4,
                dtmax=step_factor * 2.5dx / (4 * (c + 2pi * 3 / 8)), saveat=times,
                tstops=times,
                save_everystep=false, callback=UpdateCallback())
    sol.retcode == ReturnCode.Success && sol.t ≈ times ||
        error("incomplete $method run: $(sol.retcode)")
    sim = sol.prob.p.semi
    system = only(sim.systems)
    return map(sol.u, sol.t) do state, t
        v_ode, u_ode = state.x
        fields = GC.@preserve v_ode u_ode begin
            TrixiParticles.update_systems_and_nhs(v_ode, u_ode, sim, t)
            rotating_core_state(system, TrixiParticles.wrap_v(v_ode, system, sim),
                                TrixiParticles.wrap_u(u_ode, system, sim), sim, dx, c)
        end
        (; time=t, fields...)
    end
end

turns > 0 && isfinite(turns) || throw(ArgumentError("turns must be finite and positive"))
sound_speed > 0 && isfinite(sound_speed) ||
    throw(ArgumentError("sound_speed must be finite and positive"))
0 < dt_scale <= 1 || throw(ArgumentError("dt_scale must be in (0, 1]"))
mkpath(output_directory)
summaries = NamedTuple[]
for n in resolutions, seed in seeds
    n >= 16 ||
        throw(ArgumentError("use at least 16 particles per axis for the periodic 5Δx stencil"))
    dx = 1 / n
    coords = RectangularShape(dx, (n, n), (0.0, 0.0); density=1.0).coordinates
    box = PeriodicBox(min_corner=(0.0, 0.0), max_corner=(1.0, 1.0))
    relax_periodic_particles!(coords, dx, box; seed)
    ic = InitialCondition(; coordinates=coords, particle_spacing=dx,
                          density=x -> rotating_core_reference(x, sound_speed).density,
                          pressure=x -> rotating_core_reference(x, sound_speed).pressure,
                          velocity=x -> rotating_core_reference(x, sound_speed).velocity)
    for method in methods
        config = (; n, seed, method, turns, sound_speed, h_over_dx=2.5, dt_scale)
        hist = rotating_core_run(n, method, deepcopy(ic), sound_speed, turns, dt_scale)
        CSV.write(joinpath(output_directory, "history_$(n)_$(seed)_$method.csv"), hist)
        push!(summaries, (; config..., rotating_core_summary(hist)...))
        CSV.write(joinpath(output_directory, "summary.csv"), summaries)
        println(last(summaries))
    end
end
