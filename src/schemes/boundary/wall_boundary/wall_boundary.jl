include("dummy_particles.jl")
include("system.jl")
include("planar_free_slip.jl")
include("free_slip_geometry.jl")
include("curved_wall_operators.jl")
include("planar_scalar_rates.jl")
include("planar_density_sum.jl")
# Monaghan-Kajtar repulsive boundary particles require the `WallBoundarySystem`
# and the `TotalLagrangianSPHSystem` and are therefore included later.
