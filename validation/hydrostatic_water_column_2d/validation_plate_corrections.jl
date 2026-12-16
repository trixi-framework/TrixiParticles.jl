using TrixiParticles
using CSV: CSV

if !isdefined(@__MODULE__, :PlateCorrections)
    include("plate_corrections.jl")
end

resolutions = (3,)
solvers = (:wcsph, :edac)
density_modes = (:continuity, :summation)
summation_shepard = (false, true)
gradient_corrections = (false, true)
check_order = true
t_end = 0.01
sample_interval = 0.0025
late_deflection_bound = 0.06
output_directory = joinpath("out", "fsi_plate_corrections")

all(x -> isfinite(x) && x > 0, (t_end, sample_interval)) ||
    throw(ArgumentError("invalid sampling window"))
mkpath(output_directory)
any(isempty,
    (resolutions, solvers, density_modes, summation_shepard, gradient_corrections)) &&
    throw(ArgumentError("empty plate comparison"))
summaries = NamedTuple[]
for n in resolutions, solver in solvers, mode in density_modes,
    corrected in gradient_corrections,
    shepard in (mode === :summation ? summation_shepard : (false,))
    n >= 3 && isodd(n) ||
        throw(ArgumentError("use an odd number of at least three particles through the plate"))
    solver in (:wcsph, :edac) && mode in (:summation, :continuity) ||
        throw(ArgumentError("invalid FSI configuration"))
    local forward = nothing
    local order_control = check_order && corrected && (mode === :continuity || shepard)
    for reversed in (order_control ? (false, true) : (false,))
        trixi_include(@__MODULE__,
                      joinpath(examples_dir(), "fsi", "hydrostatic_water_column_2d.jl");
                      use_edac=solver === :edac, n_particles_plate_y=n, tspan=(0.0, t_end),
                      fluid_density_calculator=mode === :summation ? SummationDensity() :
                                               ContinuityDensity(),
                      density_correction=shepard ? ShepardKernelCorrection() : nothing,
                      gradient_correction=corrected ? MixedKernelGradientCorrection() :
                                          nothing,
                      semi=nothing, ode=nothing, sol=nothing, callbacks=nothing,
                      info_callback=nothing, saving_callback=nothing)
        local height = maximum(view(tank.fluid.coordinates, 2, :)) +
                       fluid_particle_spacing/2
        local row,
              history = PlateCorrections.run_case(fluid_system, structure_system,
                                                  boundary_system,
                                                  neighborhood_search, split_integration;
                                                  reversed, height,
                                                  gravity, density=fluid_density,
                                                  plate_size,
                                                  dt_sample=sample_interval, t_end,
                                                  analytical=analytical_value)
        local order = if reversed
            PlateCorrections.compare_order(forward, history, analytical_value,
                                           fluid_density * gravity * height, fluid_density)
        else
            forward = history
            (; order_deflection=missing, order_pressure=missing, order_density=missing)
        end
        local file = "history_$(n)_$(solver)_$(mode)_$(shepard)_$(corrected)_$(reversed).csv"
        CSV.write(joinpath(output_directory, file), history)
        push!(summaries,
              (; n, solver, mode, shepard, corrected, reversed, t_end, analytical_value,
               row..., order..., history_file=file))
        CSV.write(joinpath(output_directory, "summary.csv"), summaries)
        row.max_residual < 1e-10 || error("unbalanced interface force: $row")
        (ismissing(row.eos_error) || row.eos_error < 1e-12) ||
            error("stale EOS pressure: $row")
        (!reversed || maximum(order) < 1e-6) || error("system order changed $file")
        if !isnothing(late_deflection_bound) && !ismissing(row.late_deflection_error)
            row.late_deflection_error <= late_deflection_bound ||
                error("$file: late deflection error $(row.late_deflection_error) exceeds $late_deflection_bound")
        end
    end
end
