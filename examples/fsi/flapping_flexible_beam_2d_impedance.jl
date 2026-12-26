# ==========================================================================================
# 2D Flapping Flexible Beam
#
# Based on Section 4.4 of:
#   J. O'Connor and B.D. Rogers
#   "A fluid-structure interaction model for free-surface flows and flexible structures
#   using smoothed particle hydrodynamics on a GPU".
#   Journal of Fluids and Structures, Volume 104, 2021.
#   https://doi.org/10.1016/j.jfluidstructs.2021.103312
# ==========================================================================================

using TrixiParticles
# using OrdinaryDiffEqSymplecticRK
using OrdinaryDiffEqLowStorageRK

# ==========================================================================================
# ==== Resolution
# The paper uses `n_particles_y = 17` (`t_s / dp = 16`, about 650,000 particles).
# It also reports results for `n_particles_y = 5` (`t_s / dp = 4`), which is used
# here to keep the runtime suitable for a laptop.
n_particles_y = 5

boundary_layers = 5
open_boundary_layers = 12

# ==========================================================================================
# ==== Experiment Setup
# The provided DualSPHysics setup runs for 15 s. Use a shorter default runtime here.
tspan = (0.0, 15.0)

domain_size = (2.5, 0.41)
cylinder_diameter = 0.1
cylinder_center = (0.2, 0.2)
beam_size = (0.35, 0.02)
beam_min_corner = (cylinder_center[1],
                   cylinder_center[2] - beam_size[2] / 2)

fluid_density = 1000.0
structure_density = 10_000.0
prescribed_velocity = 1.0
flow_direction = SVector(1.0, 0.0)
reynolds_number = 100
kinematic_viscosity = prescribed_velocity * cylinder_diameter / reynolds_number
sound_speed = 50.0

particle_spacing = beam_size[2] / (n_particles_y - 1)
open_boundary_size = (particle_spacing * open_boundary_layers, domain_size[2])

let prescribed_velocity=prescribed_velocity, domain_size=domain_size
    global function inlet_velocity(pos, t)
        # The DualSPHysics setup ramps the parabolic profile from rest to a bulk velocity
        # of 1 m/s over the first two seconds.
        ramp = t < 2 ? 0.5 * (1 - cospi(t / 2)) : 1.0
        y = pos[2]
        profile = 6 * prescribed_velocity * y * (domain_size[2] - y) / domain_size[2]^2

        return SVector(ramp * profile, 0.0)
    end
end

pipe = RectangularTank(particle_spacing, domain_size, domain_size, fluid_density;
                       n_layers=boundary_layers,
                       faces=(false, false, true, true),
                       coordinates_eltype=Float64)

min_coords_inlet = (-open_boundary_layers * particle_spacing, 0.0)
inlet = RectangularTank(particle_spacing, open_boundary_size, open_boundary_size,
                        fluid_density; n_layers=boundary_layers,
                        min_coordinates=min_coords_inlet,
                        faces=(false, false, true, true),
                        coordinates_eltype=Float64)

min_coords_outlet = (domain_size[1], 0.0)
outlet = RectangularTank(particle_spacing, open_boundary_size, open_boundary_size,
                         fluid_density; n_layers=boundary_layers,
                         min_coordinates=min_coords_outlet,
                         faces=(false, false, true, true),
                         coordinates_eltype=Float64)

n_buffer_particles = nparticles(inlet.fluid) * 100

# The cylinder is sampled as a clamped part of the structure, like the clamp in the
# oscillating beam example. The rectangular cutout is occupied by the embedded beam.
clamp_radius = cylinder_diameter / 2
clamped_particles = SphereShape(particle_spacing, clamp_radius + particle_spacing / 2,
                                cylinder_center, structure_density,
                                cutout_min=beam_min_corner,
                                cutout_max=(cylinder_center[1] + clamp_radius,
                                            cylinder_center[2] + beam_size[2] / 2),
                                place_on_shell=true, coordinates_eltype=Float64)

n_particles_clamp_x = round(Int, clamp_radius / particle_spacing)
n_particles_beam_x = round(Int, beam_size[1] / particle_spacing) +
                     n_particles_clamp_x + 1
beam = RectangularShape(particle_spacing, (n_particles_beam_x, n_particles_y),
                        beam_min_corner; density=structure_density, place_on_shell=true,
                        coordinates_eltype=Float64)

structure = union(clamped_particles, beam)
structure.coordinates .+= (particle_spacing / 2, particle_spacing / 2)

fluid = setdiff(pipe.fluid, structure)

# ==========================================================================================
# ==== Fluid
fluid_smoothing_length = sqrt(2) * particle_spacing
fluid_smoothing_kernel = WendlandC2Kernel{2}()

state_equation = StateEquationCole(; sound_speed, reference_density=fluid_density,
                                   exponent=7)
viscosity = ViscosityAdami(nu=kinematic_viscosity)
density_diffusion = DensityDiffusionMolteniColagrossi(delta=0.1)
shifting_technique = ParticleShiftingTechnique(; sound_speed_factor=0.05,
                                               v_max_factor=0.0)

fluid_system = WeaklyCompressibleSPHSystem(fluid;
                                           smoothing_kernel=fluid_smoothing_kernel,
                                           smoothing_length=fluid_smoothing_length,
                                           density_calculator=ContinuityDensity(),
                                           state_equation, density_diffusion, viscosity,
                                           shifting_technique,
                                        #    pressure_acceleration=tensile_instability_control,
                                           buffer_size=n_buffer_particles)

# ==========================================================================================
# ==== Open Boundary
# open_boundary_model = BoundaryModelMirroringTafuni(;
#                                                    mirror_method=FirstOrderMirroring(;
#                                                                                      firstorder_tolerance=1e-3))
open_boundary_model = BoundaryModelDynamicalPressureZhang()
# open_boundary_model = BoundaryModelMirroringTafuni(; mirror_method=ZerothOrderMirroring())

face_in = ([0.0, 0.0], [0.0, domain_size[2]])
inflow = BoundaryZone(; boundary_face=face_in, face_normal=flow_direction,
                      open_boundary_layers, density=fluid_density, particle_spacing,
                      reference_velocity=inlet_velocity,
                      initial_condition=inlet.fluid,
                        boundary_type=BidirectionalFlow()
                      )

face_out = ([domain_size[1], 0.0], [domain_size[1], domain_size[2]])
# Non-reflecting outlet: p' = ρ0 c u' with the characteristic impedance Z = ρ0 c / H
let U=prescribed_velocity, H=domain_size[2]
    global reference_flow_rate(t) = U * H * (t < 2 ? 0.5 * (1 - cospi(t / 2)) : 1.0)
end
impedance_factor = 0.5
impedance_filter_time = 0.01
outlet_pressure_model = TrixiParticles.ImpedanceOutletModel(;
                                                            impedance=impedance_factor *
                                                                      fluid_density *
                                                                      sound_speed /
                                                                      domain_size[2],
                                                            reference_flow_rate,
                                                            filter_time=impedance_filter_time)
outflow = BoundaryZone(; boundary_face=face_out, face_normal=(-flow_direction),
                       open_boundary_layers, density=fluid_density, particle_spacing,
                       reference_pressure=outlet_pressure_model,
                       initial_condition=outlet.fluid,
                         boundary_type=OutFlow()
                       )

open_boundary = OpenBoundarySystem(inflow, outflow; fluid_system,
                                   boundary_model=open_boundary_model,
                                   calculate_flow_rate=true,
                                   buffer_size=n_buffer_particles)

# ==========================================================================================
# ==== Fixed Boundaries
wall = union(pipe.boundary, inlet.boundary, outlet.boundary)
boundary_density_calculator = AdamiPressureExtrapolation()

boundary_model_wall = BoundaryModelDummyParticles(wall.density, wall.mass,
                                                  boundary_density_calculator,
                                                  fluid_smoothing_kernel,
                                                  fluid_smoothing_length;
                                                  state_equation, viscosity)
boundary_system_wall = WallBoundarySystem(wall, boundary_model_wall)

# ==========================================================================================
# ==== Structure
structure_smoothing_kernel = WendlandC2Kernel{2}()
structure_smoothing_length = sqrt(2) * particle_spacing

hydrodynamic_densities = fill(fluid_density, nparticles(structure))
hydrodynamic_masses = hydrodynamic_densities * particle_spacing^2

boundary_model_beam = BoundaryModelDummyParticles(hydrodynamic_densities,
                                                  hydrodynamic_masses,
                                                  boundary_density_calculator,
                                                  fluid_smoothing_kernel,
                                                  fluid_smoothing_length;
                                                  state_equation, viscosity)

structure_system = TotalLagrangianSPHSystem(structure;
                                            smoothing_kernel=structure_smoothing_kernel,
                                            smoothing_length=structure_smoothing_length,
                                            young_modulus=1.4e6,
                                            poisson_ratio=0.4,
                                            boundary_model=boundary_model_beam,
                                            clamped_particles=1:nparticles(clamped_particles),
                                            penalty_force=PenaltyForceGanzenmueller(alpha=0.1),
                                            viscosity=ArtificialViscosityMonaghan(alpha=0.01),
                                            )

# ==========================================================================================
# ==== Simulation
min_corner = minimum(wall.coordinates .- particle_spacing, dims=2)
max_corner = maximum(wall.coordinates .+ particle_spacing, dims=2)
neighborhood_search = GridNeighborhoodSearch{2}(;
                                                cell_list=FullGridCellList(; min_corner,
                                                                           max_corner),
                                                update_strategy=ParallelUpdate())

semi = Semidiscretization(fluid_system, open_boundary, boundary_system_wall,
                          structure_system;
                          neighborhood_search,
                          parallelization_backend=PolyesterBackend())
ode = semidiscretize(semi, tspan)

info_callback = InfoCallback(interval=50)
prefix = ""
saving_callback = SolutionSavingCallback(dt=0.01, prefix=prefix)
extra_callback = nothing

function total_volume(system::WeaklyCompressibleSPHSystem, data, t)
    return sum(data.mass ./ data.density)
end
function total_volume(system, data, t)
    return nothing
end
pp_cb = PostprocessCallback(; total_volume, interval=100,
                            filename="$(prefix)_total_volume", write_file_interval=50)

callbacks = CallbackSet(info_callback, saving_callback, UpdateCallback(), extra_callback,
                        StepsizeCallback(cfl=1.0), pp_cb)

sol = solve(ode, CarpenterKennedy2N54(williamson_condition=false), dt=1.0,
            save_everystep=false, callback=callbacks, maxiters=10^6);
