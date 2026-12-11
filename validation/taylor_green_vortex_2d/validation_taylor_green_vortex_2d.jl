using TrixiParticles
using Statistics: mean
using LinearAlgebra: norm

# ==========================================================================================
# ==== Resolution
# P. Ramachandran, K. Puri
# "Entropically damped artificial compressibility for SPH".
# In: Computers and Fluids, Volume 179 (2019), pages 579-594.
# https://doi.org/10.1016/j.compfluid.2018.11.023
# The paper provides reference data for particle spacings particle_spacings = [0.02, 0.01, 0.005]
particle_spacing = 0.02

# ==========================================================================================
# ==== Experiment Setup
tspan = (0.0, 5.0)
reynolds_number = 100.0
box_length = 1.0
output_root = "out_tgv"

density_calculators = (ContinuityDensity(), SummationDensity())
solvers = (:edac, :wcsph)
# Each layout is run with every selected solver, density calculator, and shift.
# Set to (:lattice, :perturbed, :relaxed) to compare the three initial placements.
particle_layouts = (:relaxed,)
# Set to (:adami, :sun) to compare the example's default with integrated Sun shifting.
# Sun runs are saved under output_root/sun so the reference output paths stay the same.
shifting_methods = (:adami,)

!isempty(solvers) && all(in((:edac, :wcsph)), solvers) ||
    throw(ArgumentError("solvers must contain :edac or :wcsph"))
!isempty(shifting_methods) && all(in((:adami, :sun)), shifting_methods) ||
    throw(ArgumentError("shifting_methods must contain :adami or :sun"))

# Relative L1 error in speed.
function compute_l1v_error(system, data, t)
    exact_speed = [norm(velocity_function(x, t)) for x in eachcol(data.coordinates)]
    speed = norm.(eachcol(data.velocity))
    return sum(abs, speed .- exact_speed) / sum(exact_speed)
end

function compute_l1p_error(system, data, t)
    exact_pressure = [pressure_function(x, t) for x in eachcol(data.coordinates)]
    difference = data.pressure .- exact_pressure
    # Pressure is defined up to one spatially constant offset, even on an irregular cloud.
    return mean(abs, difference .- mean(difference)) / maximum(abs, exact_pressure)
end

function pressure_fluctuation(system, data, t)
    return data.pressure .- mean(data.pressure)
end

for layout in particle_layouts, density_calculator in density_calculators,
    solver in solvers, shifting_method in shifting_methods
    n_particles_xy = round(Int, box_length / particle_spacing)

    name_density_calculator = density_calculator isa SummationDensity ?
                              "summation_density" : "continuity_density"
    layout_suffix = layout === :lattice ? "" : "_$layout"

    shift_root = shifting_method === :sun ? joinpath(output_root, "sun") : output_root
    output_directory = joinpath(shift_root, name_density_calculator * layout_suffix,
                                string(solver),
                                "validation_run_taylor_green_vortex_2d_nparticles_$(n_particles_xy)x$(n_particles_xy)")
    saving_callback = SolutionSavingCallback(; dt=0.02, output_directory,
                                             p_avg=pressure_fluctuation)

    pp_callback = PostprocessCallback(; dt=0.02, L1v=compute_l1v_error,
                                      L1p=compute_l1p_error, output_directory,
                                      filename="errors", write_csv=true,
                                      write_file_interval=1)

    wcsph = solver === :wcsph
    shifting_kwargs = shifting_method === :sun ?
                      (; shifting_technique=ConsistentShiftingSun2019()) : (;)
    trixi_include(@__MODULE__,
                  joinpath(examples_dir(), "fluid", "taylor_green_vortex_2d.jl");
                  density_calculator, particle_layout=layout, wcsph,
                  particle_spacing, box_length, reynolds_number, tspan, saving_callback,
                  pp_callback, shifting_kwargs...)
end
