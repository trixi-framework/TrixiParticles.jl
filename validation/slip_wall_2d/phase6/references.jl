# Run the local free-surface and plate reference cases.
using TrixiParticles

length(ARGS)==2 || error("usage: references.jl output_root plate|surface|wave")
root, phase = ARGS
if phase == "plate"
    driver = joinpath(validation_dir(), "hydrostatic_water_column_2d",
                      "validation_plate_corrections.jl")
    for n in (3, 5, 7)
        trixi_include(@__MODULE__, driver; resolutions=(n,), density_modes=(:continuity,),
                      gradient_corrections=(true,), t_end=0.01,
                      output_directory=joinpath(root, "phase6_plate_clean_$n"))
    end
    trixi_include(@__MODULE__, driver; resolutions=(3,), density_modes=(:continuity,),
                  gradient_corrections=(true,), check_order=false, t_end=0.3,
                  late_deflection_bound=nothing,
                  output_directory=joinpath(root, "phase6_plate_late"))
elseif phase == "surface"
    driver = joinpath(validation_dir(), "free_surface_2d",
                      "validation_free_surface_2d.jl")
    trixi_include(@__MODULE__, driver; resolutions=(16, 32, 64),
                  density_modes=(:continuity,),
                  gradient_corrections=(true,),
                  output_directory=joinpath(root, "phase6_surface"),
                  error_bounds=nothing)
elseif phase == "wave"
    driver = joinpath(validation_dir(), "free_surface_2d",
                      "validation_gravity_wave_2d.jl")
    trixi_include(@__MODULE__, driver; resolutions=(16, 32, 64),
                  gradient_corrections=(true,),
                  output_directory=joinpath(root, "phase6_wave"), wave_error_bound=nothing)
else
    error("expected plate, surface or wave")
end
