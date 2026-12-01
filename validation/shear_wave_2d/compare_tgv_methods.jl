# Matched comparison sweep, including no-correction controls. The standalone
# regression runner retains its checked bounds for the original four methods.
using TrixiParticles
include("methods.jl")

resolutions = (32, 64, 128, 192)
methods = keys(shear_cases)
output_directory = joinpath("out", "shear_wave_2d")

trixi_include(@__MODULE__, joinpath(@__DIR__, "validation_shear_wave_2d.jl");
              resolutions, methods, output_directory, error_bounds=nothing)
