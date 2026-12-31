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
# Every selected layout is run with both density calculators and both solvers.
# Set to (:lattice, :perturbed, :relaxed) to compare the three initial placements.
# EDAC and WCSPH with continuity density start from the analytical pressure. With
# summation density, WCSPH derives pressure from the kernel density estimate instead.
# See the t=0 L1p in each run's errors.csv before comparing later pressure errors.
particle_layouts = (:relaxed,)

# Relative L1 error in speed (L1v, for comparison with the reference paper).
function compute_l1v_error(system, data, t)
    exact_speed = [norm(analytical_velocity(x, t)) for x in eachcol(data.coordinates)]
    speed = norm.(eachcol(data.velocity))
    return sum(abs, speed .- exact_speed) / sum(exact_speed)
end

function compute_vector_velocity_error(system, data, t)
    exact_velocity = [analytical_velocity(x, t) for x in eachcol(data.coordinates)]
    return sum(norm, eachcol(data.velocity) .- exact_velocity) / sum(norm, exact_velocity)
end

function compute_l1p_error(system, data, t)
    exact_pressure = [analytical_pressure(x, t) for x in eachcol(data.coordinates)]
    difference = data.pressure .- exact_pressure
    # Remove the mean error to compare fluctuations with the incompressible reference.
    return mean(abs, difference .- mean(difference)) / maximum(abs, exact_pressure)
end

function pressure_fluctuation(system, data, t)
    return data.pressure .- mean(data.pressure)
end

n_particles_per_axis = round(Int, box_length / particle_spacing)
for layout in particle_layouts, density_calculator in density_calculators,
    wcsph in (false, true)
    name_density_calculator = density_calculator isa SummationDensity ?
                              "summation_density" : "continuity_density"
    layout_suffix = layout === :lattice ? "" : "_$layout"
    solver = wcsph ? "wcsph" : "edac"

    output_directory = joinpath(output_root, name_density_calculator * layout_suffix,
                                solver,
                                "validation_run_taylor_green_vortex_2d_nparticles_$(n_particles_per_axis)x$(n_particles_per_axis)_Re_$reynolds_number")
    local saving_callback = SolutionSavingCallback(; dt=0.02, output_directory,
                                                   pressure_fluctuation)

    local pp_callback = PostprocessCallback(; dt=0.02, L1v=compute_l1v_error,
                                            L1_velocity=compute_vector_velocity_error,
                                            L1p=compute_l1p_error, output_directory,
                                            filename="errors", write_csv=true,
                                            write_file_interval=1)

    result = trixi_include(@__MODULE__,
                           joinpath(examples_dir(), "fluid", "taylor_green_vortex_2d.jl");
                           density_calculator, particle_layout=layout, wcsph,
                           particle_spacing, box_length, reynolds_number, tspan,
                           saving_callback, pp_callback)
    TrixiParticles.SciMLBase.successful_retcode(result) ||
        error("Taylor–Green run failed ($solver, $name_density_calculator, $layout): $(result.retcode)")
end
