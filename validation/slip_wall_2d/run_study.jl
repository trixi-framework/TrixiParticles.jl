using TrixiParticles

if !isdefined(@__MODULE__, :SlipWallStudy)
    include("study.jl")
end

protocols = (:core, :tight, :periodic, :quadrature, :jitter, :benchmark, :profile)
resolutions = nothing # each protocol's grid ladder; override to select cases
solvers = (:wcsph, :edac)
density_modes = (:summation, :continuity)
gradients = (:none, :gradient)
wall_gradient = :inherit
wall_depth = 1
support_ratio = 2.5
reflect_viscosity = false
dynamic_mass = false
seeds = (1234, 5678, 9012)
repetitions = 5
t_end = nothing # vortex: 0.1; Stokes: 0.25
n_intervals = 10
output_directory = joinpath("out", "slip_wall_study")

SlipWallStudy.run_study(output_directory, protocols; resolutions, solvers, density_modes,
                        gradients, wall_gradient, wall_depth, support_ratio,
                        reflect_viscosity,
                        dynamic_mass, seeds, repetitions, t_end, n_intervals)
