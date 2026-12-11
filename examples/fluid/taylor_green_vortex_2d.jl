# ==========================================================================================
# 2D Taylor-Green Vortex Simulation
#
# Based on:
#   P. Ramachandran, K. Puri.
#   "Entropically damped artificial compressibility for SPH".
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
sound_speed = 10 * abs(U)

# The analytical decay and the viscous timestep must use the viscosity of the model
# selected via `trixi_include`, even when it overrides the nominal Reynolds number.
nu = abs(U) * box_length / reynolds_number
viscosity = ViscosityAdami(; nu)
if !(isnothing(viscosity) || viscosity isa Union{ViscosityAdami, ViscosityMorris})
    throw(ArgumentError("the Taylor–Green reference requires constant Newtonian viscosity"))
end
physical_nu = isnothing(viscosity) ? zero(U) : viscosity.nu
wave_number = 2pi / box_length
b = -2 * physical_nu * wave_number^2

# Analytical pressure in the zero-mean gauge
function pressure_function(pos, t)
    kx, ky = wave_number * pos[1], wave_number * pos[2]
    return -fluid_density * U^2 * exp(2 * b * t) * (cos(2kx) + cos(2ky)) / 4
end

initial_pressure_function(pos) = pressure_function(pos, 0.0)

function velocity_function(pos, t)
    kx, ky = wave_number * pos[1], wave_number * pos[2]
    return U * exp(b * t) * SVector(-cos(kx) * sin(ky), sin(kx) * cos(ky))
end

initial_velocity_function(pos) = velocity_function(pos, 0.0)

n_particles_xy = round(Int, box_length / particle_spacing)

# ==========================================================================================
# ==== Fluid
wcsph = false
density_calculator = wcsph ? ContinuityDensity() : SummationDensity()

background_pressure = sound_speed^2 * fluid_density
shifting_technique = TransportVelocityAdami(; background_pressure)
state_equation = StateEquationCole(; sound_speed, reference_density=fluid_density,
                                   exponent=1)

smoothing_length = 1.0 * particle_spacing
smoothing_kernel = SchoenbergQuinticSplineKernel{2}()
density_correction = nothing
gradient_correction = nothing
edac_alpha = 0.5

# A relaxed cloud breaks lattice symmetry without the startup density noise of a raw
# perturbation. Use the same placement with either density calculator; `:lattice` and
# `:perturbed` remain available via `trixi_include` for matched comparisons.
particle_layout = :relaxed
relaxation_seed = 1234 # Only used by the relaxation step.
initialize_density_from_pressure = false
initial_density = initialize_density_from_pressure ?
                  (x -> TrixiParticles.inverse_state_equation(state_equation,
                                                              initial_pressure_function(x))) :
                  fluid_density
fluid = if particle_layout === :relaxed
    coords = RectangularShape(particle_spacing, (n_particles_xy, n_particles_xy),
                              (0.0, 0.0);
                              density=fluid_density).coordinates
    relax_periodic_particles!(coords, particle_spacing, periodic_box; seed=relaxation_seed)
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
acoustic_limit = smoothing_length /
                 (4 * (TrixiParticles.system_sound_speed(fluid_system) + abs(U)))
viscous_limit = smoothing_length^2 / (8 * physical_nu)
dt_max = min(acoustic_limit, viscous_limit)

# Use a Runge-Kutta method with automatic (error based) time step size control
saveat = ()
solve_options = (; abstol=1e-8, reltol=1e-4, dtmax=dt_max, saveat, tstops=saveat,
                 save_everystep=false, callback=callbacks)
sol = solve(ode, RDPK3SpFSAL49(); solve_options...);
