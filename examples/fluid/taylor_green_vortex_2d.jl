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
# ==========================================================================================

using TrixiParticles
using OrdinaryDiffEqLowStorageRK

if !isdefined(@__MODULE__, :relax_periodic_particles!)
    include(joinpath(examples_dir(), "preprocessing", "relax_periodic_particles.jl"))
end

# ==========================================================================================
# ==== Resolution
particle_spacing = 0.02

# ==========================================================================================
# ==== Experiment Setup
tspan = (0.0, 5.0)
reynolds_number = 100.0

box_length = 1.0
periodic_box = PeriodicBox(min_corner=[0.0, 0.0], max_corner=[box_length, box_length])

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
wcsph = false
density_calculator = wcsph ? ContinuityDensity() : SummationDensity()

nu = U * box_length / reynolds_number
viscosity = ViscosityAdami(; nu)

background_pressure = sound_speed^2 * fluid_density
shifting_technique = TransportVelocityAdami(; background_pressure)
state_equation = StateEquationCole(; sound_speed, reference_density=fluid_density,
                                   exponent=1)

smoothing_length = 1.0 * particle_spacing
smoothing_kernel = SchoenbergQuinticSplineKernel{2}()
density_correction = nothing
gradient_correction = nothing
edac_alpha = 0.5

# To be set via `trixi_include`
perturb_coordinates = nothing # legacy explicit true / false select perturbed / lattice
particle_layout = isnothing(perturb_coordinates) ?
                  (density_calculator isa SummationDensity ? :relaxed : :perturbed) :
                  (perturb_coordinates ? :perturbed : :lattice)
layout_seed = 1234
initialize_density_from_pressure = false
initial_density = initialize_density_from_pressure ?
                  (x -> TrixiParticles.inverse_state_equation(state_equation,
                                                              initial_pressure_function(x))) :
                  fluid_density
fluid = if particle_layout === :relaxed
    coords = RectangularShape(particle_spacing, (n_particles_xy, n_particles_xy),
                              (0.0, 0.0);
                              density=fluid_density).coordinates
    relax_periodic_particles!(coords, particle_spacing, periodic_box; seed=layout_seed)
    InitialCondition(; particle_spacing, coordinates=coords, density=initial_density,
                     pressure=initial_pressure_function, velocity=initial_velocity_function)
elseif particle_layout in (:lattice, :perturbed)
    RectangularShape(particle_spacing, (n_particles_xy, n_particles_xy), (0.0, 0.0);
                     coordinates_perturbation=particle_layout === :perturbed ? 0.2 :
                                              nothing,
                     density=initial_density, pressure=initial_pressure_function,
                     velocity=initial_velocity_function)
else
    throw(ArgumentError("particle_layout must be :relaxed, :perturbed or :lattice"))
end
if wcsph
    density_diffusion = nothing
    fluid_system = WeaklyCompressibleSPHSystem(fluid;
                                               smoothing_kernel, smoothing_length,
                                               density_calculator, density_diffusion,
                                               state_equation,
                                               density_correction, gradient_correction,
                                               pressure_acceleration=TrixiParticles.inter_particle_averaged_pressure,
                                               viscosity, shifting_technique)
else
    fluid_system = EntropicallyDampedSPHSystem(fluid; smoothing_kernel, smoothing_length,
                                               sound_speed, density_calculator,
                                               alpha=edac_alpha,
                                               density_correction, gradient_correction,
                                               shifting_technique, viscosity)
end

# ==========================================================================================
# ==== Simulation
semi = Semidiscretization(fluid_system,
                          neighborhood_search=GridNeighborhoodSearch{2}(; periodic_box))

ode = semidiscretize(semi, tspan)

info_callback = InfoCallback(interval=100)

saving_callback = SolutionSavingCallback(dt=0.02)

pp_callback = nothing

callbacks = CallbackSet(info_callback, saving_callback, pp_callback, UpdateCallback())

# Acoustic CFL ≤ 0.25; the viscous limit is h² / (8ν).
dt_max = min(smoothing_length / (4 * (sound_speed + U)), smoothing_length^2 / (8 * nu))

# Use a Runge-Kutta method with automatic (error based) time step size control
saveat = ()
solve_options = (; abstol=1e-8, reltol=1e-4, dtmax=dt_max, saveat, tstops=saveat,
                 save_everystep=false, callback=callbacks)
sol = solve(ode, RDPK3SpFSAL49(); solve_options...);
