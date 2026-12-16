using TrixiParticles
using CSV: CSV

if !isdefined(@__MODULE__, :SlipWallVortex)
    include("slip_wall_vortex.jl")
end

resolutions = (16, 32)
solvers = (:wcsph, :edac)
density_modes = (:summation, :continuity)
gradients = (:none, :gradient)
wall_gradients = (:inherit,)
wall_depth = 1
h_over_dx = 2.5
reflect_viscosity = false
reflect_continuity = false
reflect_edac = false
reflect_diffusion = false
limit_normal_shift = false
dynamic_mass = false
reflect_summation = false
pressure_order = 0
nu = 0.01
sound_speed = 10.0
t_end = 0.1
n_intervals = 10
output_directory = joinpath("out", "slip_wall_2d")
error_bounds = (; max_tangential=0.05, max_normal=0.05, max_interior_velocity=0.06,
                max_wall_pressure=1.0, max_interior_pressure=0.95)

all(p -> isfinite(p) && p > 0, (nu, sound_speed, t_end)) && n_intervals isa Integer &&
n_intervals > 0 || throw(ArgumentError("invalid slip-wall parameters"))
any(isempty, (resolutions, solvers, density_modes, gradients, wall_gradients)) &&
    throw(ArgumentError("empty comparison"))
:inherit in wall_gradients && length(wall_gradients) > 1 &&
    throw(ArgumentError("use either (:inherit,) or explicit wall_gradients"))

mkpath(output_directory)
summaries = NamedTuple[]
for n in resolutions, solver in solvers, density_mode in density_modes,
    gradient in gradients, wall_choice in wall_gradients
    wall_gradient = wall_choice === :inherit ? gradient : wall_choice
    summary,
    history = SlipWallVortex.run_case(n, solver, density_mode, gradient,
                                      nu, sound_speed, t_end, n_intervals; wall_gradient,
                                      wall_depth, h_over_dx, reflect_viscosity,
                                      dynamic_mass, reflect_continuity, reflect_edac,
                                      reflect_diffusion, limit_normal_shift,
                                      reflect_summation,
                                      pressure_order)
    suffix = wall_choice === :inherit ? "" : "_wall_$(wall_choice)"
    history_file = "history_$(n)_$(solver)_$(density_mode)_$(gradient)$(suffix).csv"
    CSV.write(joinpath(output_directory, history_file), history)
    push!(summaries, (; summary..., history_file))
    println(summary)
end
summary_file = CSV.write(joinpath(output_directory, "summary.csv"), summaries)
foreach(row -> SlipWallVortex.check_case(row, error_bounds), summaries)
