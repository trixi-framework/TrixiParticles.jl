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
# Requested spacing. The actual spacing is chosen to tile the periodic box.
particle_spacing = 0.02

# ==========================================================================================
# ==== Experiment Setup
tspan = (0.0, 5.0)
reynolds_number = 100.0

box_length = 1.0
periodic_box = PeriodicBox(min_corner=[0.0, 0.0], max_corner=[box_length, box_length])

reference_velocity = 1.0 # m/s
fluid_density = 1.0
sound_speed = 10 * abs(reference_velocity)

nu = abs(reference_velocity) * box_length / reynolds_number
viscosity = ViscosityAdami(; nu)
# The analytical decay and viscous timestep use the selected model's constant
# kinematic viscosity, or zero for an inviscid run.
kinematic_viscosity = isnothing(viscosity) ? zero(nu) : viscosity.nu
wave_number = 2pi / box_length
decay_rate = 2 * kinematic_viscosity * wave_number^2

# Analytical pressure in the zero-mean gauge
function analytical_pressure(pos, t)
    kx, ky = wave_number * pos[1], wave_number * pos[2]
    return -fluid_density * reference_velocity^2 * exp(-2 * decay_rate * t) *
           (cos(2kx) + cos(2ky)) / 4
end

initial_pressure(pos) = analytical_pressure(pos, 0.0)

function analytical_velocity(pos, t)
    kx, ky = wave_number * pos[1], wave_number * pos[2]
    return reference_velocity * exp(-decay_rate * t) *
           SVector(-cos(kx) * sin(ky), sin(kx) * cos(ky))
end

initial_velocity(pos) = analytical_velocity(pos, 0.0)

n_particles_xy = round(Int, box_length / particle_spacing)
actual_particle_spacing = box_length / n_particles_xy

# ==========================================================================================
# ==== Fluid
wcsph = false
density_calculator = wcsph ? ContinuityDensity() : SummationDensity()

background_pressure = sound_speed^2 * fluid_density
shifting_technique = TransportVelocityAdami(; background_pressure)
state_equation = StateEquationCole(; sound_speed, reference_density=fluid_density,
                                   exponent=1)

smoothing_kernel = SchoenbergQuinticSplineKernel{2}()
# Stay within the nearest-image range of the periodic search on coarse grids.
support_factor = TrixiParticles.compact_support(smoothing_kernel, one(box_length))
smoothing_length = min(actual_particle_spacing,
                       prevfloat(box_length / (2 * support_factor)))
search_radius = TrixiParticles.compact_support(smoothing_kernel, smoothing_length)
alpha = 0.5

# A relaxed cloud breaks lattice symmetry with less startup density noise than a raw
# perturbation. Use the same placement with either density calculator; `:lattice` and
# `:perturbed` remain available via `trixi_include` for matched comparisons.
particle_layout = :relaxed
relaxation_seed = 1234 # Only used by the relaxation step.
# EDAC initializes pressure directly. WCSPH derives it from density; only continuity
# density can start from the pointwise density prescribed by the equation of state.
initial_density = if wcsph && density_calculator isa ContinuityDensity
    x -> TrixiParticles.inverse_state_equation(state_equation, initial_pressure(x))
else
    fluid_density
end
fluid = if particle_layout === :relaxed
    coordinates = RectangularShape(actual_particle_spacing,
                                   (n_particles_xy, n_particles_xy),
                                   (0.0, 0.0);
                                   density=fluid_density).coordinates
    relax_periodic_particles!(coordinates, actual_particle_spacing, periodic_box;
                              seed=relaxation_seed)
    # A computed keyword prevents `trixi_include` from replacing the effective spacing.
    InitialCondition(; :particle_spacing => actual_particle_spacing, coordinates,
                     density=initial_density,
                     pressure=initial_pressure, velocity=initial_velocity)
else
    coordinates_perturbation = (; lattice=nothing, perturbed=0.2)[particle_layout]
    RectangularShape(actual_particle_spacing, (n_particles_xy, n_particles_xy), (0.0, 0.0);
                     coordinates_perturbation,
                     density=initial_density, pressure=initial_pressure,
                     velocity=initial_velocity)
end
if wcsph
    density_diffusion = nothing
    fluid_system = WeaklyCompressibleSPHSystem(fluid;
                                               smoothing_kernel, smoothing_length,
                                               density_calculator, density_diffusion,
                                               state_equation,
                                               pressure_acceleration=TrixiParticles.inter_particle_averaged_pressure,
                                               viscosity, shifting_technique)
else
    fluid_system = EntropicallyDampedSPHSystem(fluid; smoothing_kernel, smoothing_length,
                                               sound_speed, density_calculator,
                                               alpha, shifting_technique, viscosity)
end

# ==========================================================================================
# ==== Simulation
# The periodic grid requires at least three cells per axis.
neighborhood_search = if 3search_radius > box_length
    TrivialNeighborhoodSearch{2}(; periodic_box)
else
    GridNeighborhoodSearch{2}(; periodic_box)
end
semi = Semidiscretization(fluid_system; neighborhood_search)

ode = semidiscretize(semi, tspan)

info_callback = InfoCallback(interval=100)

saving_callback = SolutionSavingCallback(dt=0.02)

pp_callback = nothing

callbacks = CallbackSet(info_callback, saving_callback, pp_callback, UpdateCallback())

# Acoustic CFL ≤ 0.25; the viscous limit is h² / (8ν).
acoustic_limit = smoothing_length /
                 (4 * (TrixiParticles.system_sound_speed(fluid_system) +
                   abs(reference_velocity)))
viscous_limit = smoothing_length^2 / (8 * kinematic_viscosity)
dtmax = min(acoustic_limit, viscous_limit)

# Use a Runge-Kutta method with automatic (error based) time step size control
saveat = ()
sol = solve(ode, RDPK3SpFSAL49(); abstol=1e-8, reltol=1e-4, dtmax, saveat,
            save_everystep=false, callback=callbacks);
