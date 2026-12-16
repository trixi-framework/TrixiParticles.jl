using TrixiParticles
using CSV: CSV

if !isdefined(@__MODULE__, :NoSlipStokesMode)
    include("stokes_mode.jl")
end

resolutions = (16, 32)
solvers = (:wcsph, :edac)
density_modes = (:continuity, :summation)
gradient_corrections = (false, true)
nu = 0.1
t_end = 0.25
n_intervals = 10
output_directory = joinpath("out", "no_slip_2d")
error_bounds = (; wall_error=0.008, interior_error=0.004, momentum_error=0.002)

isfinite(nu) && nu > 0 && isfinite(t_end) && t_end > 0 && n_intervals isa Integer &&
n_intervals > 0 ||
    throw(ArgumentError("invalid no-slip validation parameters"))
any(isempty, (resolutions, solvers, density_modes, gradient_corrections)) &&
    throw(ArgumentError("empty no-slip comparison"))
mkpath(output_directory)
summaries = NamedTuple[]
for n in resolutions, solver in solvers, mode in density_modes,
    corrected in gradient_corrections
    row,
    history = NoSlipStokesMode.run_case(n, solver, mode, corrected, nu, t_end, n_intervals)
    file = "history_$(n)_$(solver)_$(mode)_$(corrected).csv"
    CSV.write(joinpath(output_directory, file), history)
    all(isfinite,
        (row.drag_ratio, row.wall_error, row.interior_error, row.momentum_error)) &&
    row.drag_ratio > 0 && row.clearance_dx >= 0 || error("invalid no-slip result: $row")
    push!(summaries, (; row..., history_file=file))
end
summary_file = CSV.write(joinpath(output_directory, "summary.csv"), summaries)
if !isnothing(error_bounds)
    for r in summaries, (key, limit) in pairs(error_bounds)
        r[key] <= limit ||
            error("$(r.solver)/$(r.mode) at $(r.n)²: $key=$(r[key]) exceeds $limit")
    end
end
