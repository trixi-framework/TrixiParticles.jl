# See README.md for batch selection, timing controls and analysis.
include("experiments.jl")
using .SlipWallExperiments: SlipWallExperiments as E

const EXTRA = (40, 44, 48, 56, 72, 80, 84, 96, 112)

function run_batch(dir, phase)
    mkpath(dir)
    if phase === :operators
        for s in (:wcsph, :edac)
            E.operators(joinpath(dir, "slip_operators_$s.csv"), s)
            E.pressure_sweep(joinpath(dir, "slip_pressure_$s.csv"), s)
            E.diffusion_sweep(joinpath(dir, "slip_diffusion_$s.csv"), s)
        end
        E.density_sweep(joinpath(dir, "slip_density.csv"))
    elseif phase === :moving
        for s in (:wcsph, :edac), group in keys(E.GROUPS)
            E.trajectories(joinpath(dir, "slip_trajectory_$(s)_$group.csv"), s, group)
            E.trajectories(joinpath(dir, "slip_tight_$(s)_$group.csv"), s, group;
                           grids=(64, 128), tight=true)
        end
    elseif phase === :accuracy
        E.S.run_study(joinpath(dir, "slip_mid_all"), (:core,); resolutions=EXTRA)
        E.S.run_study(joinpath(dir, "slip_sampling_all"), (:dense,);
                      resolutions=(44, 48, 56, 80, 84, 96), density_modes=(:continuity,))
    elseif phase === :timing
        E.S.run_study(joinpath(dir, "slip_grid_times"), (:benchmark,);
                      resolutions=sort([EXTRA..., 64]), repetitions=5)
    else
        throw(ArgumentError("use operators, moving, accuracy or timing"))
    end
end

length(ARGS)==2 || error("usage: run.jl phase output_directory")
run_batch(ARGS[2], Symbol(ARGS[1]))
