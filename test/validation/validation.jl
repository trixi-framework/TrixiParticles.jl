@testset verbose=true "Validation" begin
    @trixi_testset "poiseuille_carreau_2d" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(validation_dir(), "poiseuille_carreau_2d",
                                                  "validation_poiseuille_carreau_2d.jl"),
                                         nu0=40.0, reynolds_number=0.05,
                                         ny=8, t_end_factor=0.0002,
                                         relative_l2_error_bounds=Dict(1.0 => 0.06,
                                                                       0.5 => 0.06),
                                         n_values=(1.0, 0.5), output_root=mktempdir()) [
            r"WARNING: Method definition linear_interpolation_clamped.*\n",
            r"WARNING: Method definition carreau_yasuda_kinematic_viscosity.*\n",
            r"WARNING: Method definition solve_shear_rate_from_stress.*\n",
            r"WARNING: Method definition analytical_ux_profile.*\n",
            r"WARNING: Method definition velocity_profile_errors.*\n",
            r"WARNING: Method definition newtonian_ux.*\n"
        ]
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
        @test all(isfinite, values(final_relative_l2_errors))
        @test all(error <= relative_l2_error_bounds[n]
                  for (n, error) in final_relative_l2_errors)
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(validation_dir(), "poiseuille_carreau_2d",
                                                  "plot_carreau_comparison.jl"),
                                         output_directory=output_root) [
            r"WARNING: Method definition linear_interpolation_clamped.*\n",
            r"WARNING: Method definition carreau_yasuda_kinematic_viscosity.*\n",
            r"WARNING: Method definition solve_shear_rate_from_stress.*\n",
            r"WARNING: Method definition analytical_ux_profile.*\n",
            r"WARNING: Method definition velocity_profile_errors.*\n",
            r"WARNING: Method definition newtonian_ux.*\n",
            r"GKS: cannot open display - headless operation mode active\n"
        ]
        @test profile_plot.n == 4
        @test error_plot.n == 2
        @test !any(endswith(file, ".png") for (_, _, files) in walkdir(output_root)
                   for file in files)
    end

    @trixi_testset "general" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(validation_dir(), "general",
                                                  "investigate_relaxation.jl"),
                                         tspan=(0.0, 1.0))
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
        # Verify number of plots
        @test plot1.n == 4
    end

    @trixi_testset "oscillating_beam_2d" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(validation_dir(), "oscillating_beam_2d",
                                                  "validation_oscillating_beam_2d.jl"),
                                         tspan=(0.0, 1.0)) [
            r"\[ Info: To create the self-interaction neighborhood search.*\n"
        ]
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
        @test isapprox(error_deflection_x, 0, atol=eps())
        @test isapprox(error_deflection_y, 0, atol=eps())

        # Ignore method redefinitions from duplicate `include("../validation_util.jl")`
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(validation_dir(), "oscillating_beam_2d",
                                                  "plot_oscillating_beam_results.jl")) [
            r"WARNING: Method definition linear_interpolation.*\n",
            r"WARNING: Method definition interpolated_mse.*\n",
            r"WARNING: Method definition extract_number_from_filename.*\n",
            r"WARNING: Method definition extract_resolution_from_filename.*\n",
            r"WARNING: importing deprecated binding Makie.*\n",
            r"WARNING: Makie.* is deprecated.*\n",
            r"  likely near none:1\n",
            r", use .* instead.\n"
        ]
        # Verify number of plots
        @test length(ax1.scene.plots) >= 6
    end

    @trixi_testset "dam_break_2d" begin
        # Use `SerialUpdate()` to obtain consistent results when using multiple
        # threads and a shorter tspan to speed up CI tests.
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(validation_dir(), "dam_break_2d",
                                                  "validation_dam_break_2d.jl"),
                                         update_strategy=SerialUpdate(),
                                         tspan=(0.0, 4 / sqrt(9.81 / 0.6))) [
            r"┌ Info: The desired tank length in y-direction.*\n",
            r"└ New tank length in y-direction is set to.*\n",
            r"WARNING: Method definition max_x_coord.*\n",
            r"WARNING: Method definition interpolated_pressure.*\n"
        ]
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0

        # Note that pressure values are in the order of 1e5
        @test isapprox(error_wcsph_P1, 0, atol=eps(1e5))
        @test isapprox(error_wcsph_P2, 0, atol=eps(1e5))
        @test isapprox(error_edac_P1, 0, atol=eps(1e5))
        @test isapprox(error_edac_P2, 0, atol=eps(1e5))

        # Ignore method redefinitions from duplicate `include("../validation_util.jl")`
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(validation_dir(), "dam_break_2d",
                                                  "plot_pressure_sensors.jl")) [
            r"WARNING: Method definition linear_interpolation.*\n",
            r"WARNING: Method definition interpolated_mse.*\n",
            r"WARNING: Method definition extract_number_from_filename.*\n"
        ]
        # Verify number of plots
        @test length(axs_edac[1].scene.plots) >= 2
        @test length(axs_wcsph[1].scene.plots) >= 2

        # Ignore method redefinitions from duplicate `include("../validation_util.jl")`
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(validation_dir(), "dam_break_2d",
                                                  "plot_surge_front.jl")) [
            r"WARNING: Method definition linear_interpolation.*\n",
            r"WARNING: Method definition interpolated_mse.*\n",
            r"WARNING: Method definition extract_number_from_filename.*\n"
        ]
        # Verify number of plots
        @test length(axs_edac[1].scene.plots) >= 2
        @test length(axs_wcsph[1].scene.plots) >= 2
    end

    @trixi_testset "hydrostatic_water_column_2d" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(validation_dir(),
                                                  "hydrostatic_water_column_2d",
                                                  "validation.jl"), tspan=(0.0, 0.35),
                                         n_particles_plate_y=3) [
            r"┌ Info: The desired tank length in y-direction.*\n",
            r"└ New tank length in y-direction is set to.*\n",
            r"\[ Info: To create the self-interaction neighborhood search.*\n"
        ]

        # We compare the relative error to the analytical solution
        @test isapprox(errors[:edac][2], 0.0, atol=0.033)
        @test isapprox(errors[:wcsph][2], 0.0, atol=0.045)
    end
    @trixi_testset "TGV_2D" begin
        root = mktempdir()
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(validation_dir(),
                                                  "taylor_green_vortex_2d",
                                                  "validation_taylor_green_vortex_2d.jl"),
                                         particle_spacing=1 / 12, tspan=(0.0, 0.01),
                                         particle_layouts=(:perturbed, :relaxed),
                                         output_root=root) [
            r"WARNING: Method definition pressure_function.*\n",
            r"WARNING: Method definition initial_pressure_function.*\n",
            r"WARNING: Method definition velocity_function.*\n",
            r"WARNING: Method definition initial_velocity_function.*\n"
        ]
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0

        density_errors = Dict{Symbol, Float64}()
        for layout in (:perturbed, :relaxed)
            coords = nothing
            for dc in ("continuity_density", "summation_density"),
                model in ("edac", "wcsph")
                dir = joinpath(root, "$(dc)_$layout", model,
                               "validation_run_taylor_green_vortex_2d_nparticles_12x12")
                data = vtk2trixi(joinpath(dir, "fluid_1_0.vtu");
                                 create_initial_condition=false)
                if isnothing(coords)
                    coords = data.coordinates
                end
                @test data.coordinates == coords
                @test size(data.p_avg) == (12^2,)
                @test data.p_avg ≈ data.pressure .- mean(data.pressure) atol=1e-14
                if model == "edac"
                    history = CSV.read(joinpath(dir, "errors.csv"), DataFrame)
                    @test first(history.L1p_fluid_1) < 1e-14
                    @test last(history.L1p_fluid_1) > 0
                    shifted = merge(data, (; pressure=(data.pressure .+ 3)))
                    @test compute_l1p_error(fluid_system, shifted, 0.0) < 1e-14
                    if dc == "summation_density"
                        density_errors[layout] = norm(data.density .- fluid_density)
                    end
                end
            end
        end
        @test density_errors[:relaxed] < density_errors[:perturbed] / 2
    end

    @trixi_testset "LDC_2D" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(validation_dir(),
                                                  "lid_driven_cavity_2d",
                                                  "validation_lid_driven_cavity_2d.jl"),
                                         tspan=(0.0, 0.02), dt=0.01,
                                         SENSOR_CAPTURE_TIME=0.01) [
            r"WARNING: Method definition lid_movement_function.*\n",
            r"WARNING: Method definition is_moving.*\n"
        ]
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "2D slip-wall vortex" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(validation_dir(), "slip_wall_2d",
                                                  "validation_slip_wall_2d.jl");
                                         resolutions=(16,), t_end=0.05, n_intervals=5,
                                         output_directory=mktempdir())
        @test length(summaries) == 8
        @test allunique(r.history_file for r in summaries)
        for r in summaries
            data = CSV.File(joinpath(output_directory, r.history_file))
            @test first(data.time) == 0 && last(data.time) == t_end && length(data) == 6
            @test data.wall_count + data.interior_count == fill(16^2, length(data))
            @test first(data.wall_count) == 2 * 5 * 16 # a kernel radius at both walls
            @test first(data.wall_tangential_error) == first(data.wall_normal_error) == 0
            @test r.min_clearance_dx > 0.2
            summed_eos = r.solver === :wcsph && r.density_mode === :summation
            @test r.wall_force_error < (summed_eos ? 0.72 : 0.32)
            @test r.max_normal < 0.05 && r.max_tangential < 0.05
        end
        # A slip wall admits nonzero tangential flow. The analytical solution
        # extends evenly in its tangential component and oddly in its normal one.
        for y in (0.0, 1.0)
            @test SlipWallVortex.velocity((0.25, y), 0.0, nu) == SVector(1.0, 0.0)
            plus = SlipWallVortex.velocity((0.125, y + 0.01), t_end, nu)
            minus = SlipWallVortex.velocity((0.125, y - 0.01), t_end, nu)
            @test plus ≈ SVector(minus[1], -minus[2])
        end
        fine = SlipWallVortex.problem(32, :edac, :summation, :gradient, nu, sound_speed,
                                      t_end; frozen=true)
        @test isnothing(last(fine.p.semi.systems).boundary_model.viscosity)
        probe = SlipWallVortex.measure_force(fine)
        coarse = only(filter(r -> r.solver === :edac && r.density_mode === :summation &&
                                  r.gradient === :gradient, summaries))
        @test probe.wall_force_error < coarse.wall_force_error / 3
        @test probe.interior_force_error < coarse.interior_force_error / 3
        crossed = merge(coarse, (; min_clearance_dx=-0.01))
        @test_throws ErrorException SlipWallVortex.check_case(crossed, nothing)

        @testset "Independent gradient endpoints" begin
            @test all(r -> r.gradient === r.wall_gradient, summaries)
            @trixi_test_nowarn trixi_include(@__MODULE__,
                                             joinpath(validation_dir(), "slip_wall_2d",
                                                      "validation_slip_wall_2d.jl");
                                             resolutions=(16,), solvers=(:edac,),
                                             density_modes=(:continuity,),
                                             wall_gradients=(:none, :gradient),
                                             wall_depth=:auto, reflect_viscosity=true,
                                             t_end=0.01, n_intervals=2,
                                             output_directory=mktempdir())
            @test Set((r.gradient, r.wall_gradient) for r in summaries) ==
                  Set(Iterators.product(gradients, wall_gradients))
            @test length(unique(r.history_file for r in summaries)) == 4
            for r in summaries
                ode = SlipWallVortex.problem(r.n, r.solver, r.density_mode, r.gradient,
                                             nu, sound_speed, t_end;
                                             r.wall_gradient, r.wall_depth)
                fluid, wall = ode.p.semi.systems
                @test isnothing(TrixiParticles.system_correction(fluid)) ==
                      (r.gradient === :none)
                @test isnothing(TrixiParticles.system_correction(wall)) ==
                      (r.wall_gradient === :none)
                @test nparticles(wall) == 2 * r.n * (r.wall_gradient === :none ? 5 : 10)
                @test isfile(joinpath(output_directory, r.history_file))
            end
        end

        @testset "WCSPH summation with predicted wall masses" begin
            args = (32, :wcsph, :summation, :gradient, 0.01, 10.0, 0.01, 2)
            row,
            _ = SlipWallVortex.run_case(args...; wall_gradient=:none,
                                        reflect_viscosity=true, dynamic_mass=true)
            @test row.wall_force_error < 0.25
            @test row.min_clearance_dx > 0
            @test isfinite(row.max_wall_pressure)
        end

        @testset "Reflected compression in the moving vortex ($solver)" for solver in
                                                                            (:edac, :wcsph)
            args = (32, solver, :continuity, :gradient, 0.01, 10.0, 0.1, 10)
            common = (; wall_gradient=:none, reflect_viscosity=true)
            baseline, _ = SlipWallVortex.run_case(args...; common...)
            reflected,
            _ = SlipWallVortex.run_case(args...; common...,
                                        reflect_continuity=true,
                                        reflect_edac=solver === :edac)
            @test reflected.wall_force_error ≈ baseline.wall_force_error
            @test reflected.max_normal < 0.75 * baseline.max_normal
            @test reflected.max_wall_pressure < 0.95 * baseline.max_wall_pressure
            @test reflected.min_clearance_dx > 0.2
        end
    end
end
