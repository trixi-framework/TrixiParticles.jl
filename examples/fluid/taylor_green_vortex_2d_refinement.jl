# ==========================================================================================
# 2D Taylor-Green Vortex Simulation
#
# Based on:
#   P. Ramachandran, K. Puri.
#   "Entropically damped artiﬁcial compressibility for SPH".
#   Computers and Fluids, Volume 179 (2019), pages 579-594.
#   https://doi.org/10.1016/j.compfluid.2018.11.023
#
# This example simulates the Taylor-Green vortex, a classic benchmark case for
# incompressible viscous flow, characterized by an array of decaying vortices.
#
# The fluid is refined (experimental) in a box in the center of the domain
# and coarser outside of it.
# ==========================================================================================

using TrixiParticles
using OrdinaryDiffEqLowStorageRK

# ==========================================================================================
# ==== Resolution
particle_spacing = 0.05
min_spacing = particle_spacing / 2
max_spacing = particle_spacing

# ==========================================================================================
# ==== Experiment Setup
tspan = (0.0, 5.0)
reynolds_number = 100.0

box_length = 1.0

U = 1.0 # m/s
fluid_density = 1.0
sound_speed = 10U

b = -8pi^2 / reynolds_number

# Taylor Green Vortex Pressure Function
function pressure_function(pos, t)
    x = pos[1]
    y = pos[2]

    return -U^2 * exp(2 * b * t) * (cos(4pi * x) + cos(4pi * y)) / 4
end

initial_pressure_function(pos) = pressure_function(pos, 0.0)

# Taylor Green Vortex Velocity Function
function velocity_function(pos, t)
    x = pos[1]
    y = pos[2]

    vel = U * exp(b * t) * [-cos(2pi * x) * sin(2pi * y), sin(2pi * x) * cos(2pi * y)]

    return SVector{2}(vel)
end

initial_velocity_function(pos) = velocity_function(pos, 0.0)

n_particles_xy = round(Int, box_length / particle_spacing)

# ==========================================================================================
# ==== Fluid
nu = U * box_length / reynolds_number

shifting_technique = ConsistentShiftingSun2019(; sound_speed_factor=0.1)

smoothing_length_factor = 1.0
smoothing_length = smoothing_length_factor * particle_spacing
smoothing_kernel = SchoenbergQuinticSplineKernel{2}()

# To be set via `trixi_include`
perturb_coordinates = true
fluid = RectangularShape(particle_spacing, (n_particles_xy, n_particles_xy), (0.0, 0.0),
                         # Perturb particle coordinates to avoid stagnant streamlines without TVF
                         coordinates_perturbation=perturb_coordinates ? 0.1 : nothing,
                         density=fluid_density, pressure=initial_pressure_function,
                         velocity=initial_velocity_function)

# Refine the box `x_min < x < x_max`, `y_min < y < y_max`. The closure captures the
# values, so it is type-stable (global variables are not).
function box_logic(x_min, x_max, y_min, y_max, min_spacing, max_spacing)
    return (system, particle, v, u,
            semi) -> begin
        pos = TrixiParticles.current_coords(u, system, particle)
        if (x_min < pos[1] < x_max) && (y_min < pos[2] < y_max)
            return min_spacing
        else
            return max_spacing
        end
    end
end

box_criterion = TrixiParticles.SolutionRefinementCriterion(box_logic(0.35, 0.65,
                                                                     0.35, 0.65,
                                                                     min_spacing,
                                                                     max_spacing))
refinement_criteria = (box_criterion,)

refinement = TrixiParticles.ParticleRefinement(; spacing_ratio=1.05,
                                               smoothing_length_factor,
                                               min_spacing, max_spacing,
                                               reference_density=fluid_density,
                                               refinement_criteria)

n_buffer_particles = 5000

viscosity = ViscosityAdami(; nu)
density_calculator = ContinuityDensity()

fluid_system = EntropicallyDampedSPHSystem(fluid; smoothing_kernel, smoothing_length,
                                           sound_speed,
                                           density_calculator,
                                           viscosity,
                                           shifting_technique,
                                           particle_refinement=refinement,
                                           buffer_size=n_buffer_particles)
# ==========================================================================================
# ==== Simulation
min_corner = [0.0, 0.0]
max_corner = [box_length, box_length]
periodic_box = PeriodicBox(; min_corner, max_corner)
nhs = GridNeighborhoodSearch{2}(; cell_list=FullGridCellList(; min_corner, max_corner),
                                update_strategy=ParallelUpdate(), periodic_box)

semi = Semidiscretization(fluid_system,
                          neighborhood_search=nhs)

ode = semidiscretize(semi, tspan)

info_callback = InfoCallback(interval=100)

saving_callback = SolutionSavingCallback(dt=0.02)

pp_callback = nothing

# The refinement callback builds the graded particle distribution when it is initialized,
# so it comes before the saving callback and the `UpdateCallback`
refinement_callback = TrixiParticles.ParticleRefinementCallback(interval=10)

callbacks = CallbackSet(refinement_callback, info_callback, saving_callback, pp_callback,
                        UpdateCallback())

# Limit the time step by the smallest smoothing length
h_min = smoothing_length_factor * min_spacing
dt_max = min(h_min / (4 * (sound_speed + U)), h_min^2 / (8 * nu))

sol = solve(ode, RDPK3SpFSAL49(),
            abstol=1e-8, # Default abstol is 1e-6
            reltol=1e-4, # Default reltol is 1e-3
            dtmax=dt_max, save_everystep=false, callback=callbacks);
