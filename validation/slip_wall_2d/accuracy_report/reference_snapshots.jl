# Free-surface and elastic-plate snapshots from the local validation cases.
include("snapshots.jl")
using TrixiParticles, OrdinaryDiffEqLowStorageRK
const A = AccuracySnapshots

length(ARGS) == 1 || error("usage: reference_snapshots.jl output_directory")
out = only(ARGS)
mkpath(out)
include(joinpath(validation_dir(), "free_surface_2d", "hydrostatic_surface.jl"))

for solver in (:edac, :wcsph), wave in (false, true)
    k = 2pi
    stop = wave ? pi / (2sqrt(k * tanh(k))) : 0.1
    ode = HydrostaticSurface.column(64, solver, :continuity, true, 1.0, 10.0, stop;
                                    wave_amplitude=wave ? 0.01 : 0.0)
    A.save_flow(out, "$(wave ? "wave" : "surface")_$solver", 64, ode, stop;
                gauge=false, samples=wave ? 13 : 11)
end

for solver in (:edac, :wcsph)
    # Match the Phase 6 startup case with three particles through the plate.
    trixi_include(@__MODULE__,
                  joinpath(examples_dir(), "fsi", "hydrostatic_water_column_2d.jl");
                  use_edac=solver === :edac, n_particles_plate_y=3, tspan=(0.0, 0.01),
                  fluid_density_calculator=ContinuityDensity(), density_correction=nothing,
                  gradient_correction=MixedKernelGradientCorrection(),
                  semi=nothing, ode=nothing, sol=nothing, callbacks=nothing,
                  info_callback=nothing, saving_callback=nothing)
    serial = Semidiscretization(structure_system, fluid_system, boundary_system;
                                neighborhood_search,
                                parallelization_backend=SerialBackend())
    prob = semidiscretize(serial, tspan; reset_threads=false)
    dt_cap = A.TP.initial_smoothing_length(fluid_system) / (4sound_speed)
    dt = 0.0025 / ceil(Int, 0.0025 / dt_cap)
    times = collect(0.0:0.0025:0.01)
    result = solve(prob, RDPK3SpFSAL49(); adaptive=false, dt, callback=split_integration,
                   tstops=times, saveat=times, save_everystep=false)
    A.TP.SciMLBase.successful_retcode(result) && result.t ≈ times ||
        error("plate snapshot failed")
    A.capture(out, "plate_$solver", 3, result; gauge=false)
end
