# Note that `abstract_system.jl` has already been included.
# `semidiscretization.jl` depends on the system types and has to be included later.
# `density_calculators.jl` needs to be included before `corrections.jl`.
include("density_calculators.jl")
include("corrections.jl")
include("smoothing_kernels.jl")
# TODO remove in the next major release.
include("deprecated.jl")
include("radial_kernel_gradient.jl")
include("initial_condition.jl")
include("buffer.jl")
include("interpolation.jl")
include("source_terms.jl")
