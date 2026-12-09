# The same as `plot_vortex_street_reference_2d.jl`, but reading the output from the current
# local simulation from the `out` directory instead of using the provided reference data.
resolution_factor = 0.05
t_start = 6.0
reynolds_number = 200
frequency_max = 6.0
directory = "out"

trixi_include(@__MODULE__, joinpath(@__DIR__, "plot_vortex_street_reference_2d.jl");
              directory, file_prefix="validation_result_vortex_street", resolution_factor,
              t_start, reynolds_number, frequency_max)
