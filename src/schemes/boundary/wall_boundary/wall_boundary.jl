include("dummy_particles.jl")
include("system.jl")
include("planar_free_slip.jl")
include("oblique_free_slip.jl")
include("planar_scalar_rates.jl")
# Monaghan-Kajtar repulsive boundary particles require the `WallBoundarySystem`
# and the `TotalLagrangianSPHSystem` and are therefore included later.
