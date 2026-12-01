# Usage: julia -t 4 --project=<env> investigate_tgv_refinement.jl STUDY N [OUTPUT_ROOT]
# Each study writes to its own directory, never replacing the main panel histories.
using TrixiParticles

let
    study = ARGS[1]
    n = parse(Int, ARGS[2])
    root = get(ARGS, 3, joinpath("out", "corrections_periodic", "tgv_2d", "followup"))
    runner = joinpath(@__DIR__, "validation_tgv_decay.jl")
    if study == "timings"
        # Run this study alone on four pinned cores, with no simultaneous solves.
        for k in (0, 5)
            trixi_include(Main, runner; resolutions=(n,), formulations=(:wcsph_summation,),
                          cases=((:shepard_gradient, ShepardKernelCorrection(),
                                  GradientCorrection()),),
                          density_neutral_iterations=k, timing_resolutions=(n,),
                          timing_repeats=5,
                          output_directory=joinpath(root, "timings_$(n)_k$k"))
        end
    elseif startswith(study, "edac_c")
        # e.g., edac_c20_fixedalpha or edac_c20_fixeddiff. Use equal output cadence,
        # initial masses, physical viscosity and shifting speed within the sweep.
        m = match(r"^edac_c(10|20|40)_(fixedalpha|fixeddiff)$", study)
        isnothing(m) && error("unknown sound-speed control: $study")
        c_run = parse(Float64, m[1])
        alpha_run = m[2] == "fixedalpha" ? 0.5 : 0.5 * 10 / c_run
        trixi_include(Main, runner; resolutions=(n,), formulations=(:edac,),
                      cases=((:none, nothing, nothing),), benchmark_sound_speed=c_run,
                      mass_initialization_speed=10.0, edac_alpha=alpha_run,
                      n_intervals=400, timing_repeats=0,
                      output_directory=joinpath(root, "$(study)_$n"))
    elseif study in ("wc_pressure", "wc_pressure_repeat", "wc_pressure_nocorrection")
        seed = study == "wc_pressure_repeat" ? 2026 : 1234
        correction_case = study == "wc_pressure_nocorrection" ? (:none, nothing, nothing) :
                          (:shepard_gradient, ShepardKernelCorrection(),
                           GradientCorrection())
        trixi_include(Main, runner; resolutions=(n,), formulations=(:wcsph_summation,),
                      cases=(correction_case,), pressure_modes=3, relaxation_seed=seed,
                      timing_repeats=0, output_directory=joinpath(root, "$(study)_$n"))
    elseif study in ("edac_burst", "wc_burst")
        form = study == "edac_burst" ? :edac_continuity : :wcsph_continuity
        trixi_include(Main, runner; resolutions=(n,), formulations=(form,),
                      cases=((:none, nothing, nothing),), initial_distribution=:lattice,
                      n_intervals=200, timing_repeats=0,
                      output_directory=joinpath(root, "$(study)_$n"))
    else
        error("unknown study: $study")
    end
end
