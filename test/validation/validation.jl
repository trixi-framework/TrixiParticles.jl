@testset verbose=true "Validation" begin
    @trixi_testset "Periodic correction consistency" begin
        for (d, levels) in ((1, (12, 16)), (2, (12, 24, 48)), (3, (12, 16)))
            @trixi_test_nowarn trixi_include(@__MODULE__,
                                             joinpath(validation_dir(), "corrections",
                                                      "validation_corrections.jl");
                                             dimension=d, resolutions=levels,
                                             output_directory=mktempdir())
            @test all(row -> row.dimension == d && isfinite(row.error), results)

            # The first particle sees neighbors through every combination of periodic faces.
            (; system, semi,
             u_ode) = CorrectionConvergence.setup_operator(12, nothing,
                                                           Val(d))
            GC.@preserve u_ode begin
                u = TrixiParticles.wrap_u(u_ode, system, semi)
                coords = TrixiParticles.current_coordinates(u, system)
                wrapped = Set{NTuple{d, Bool}}()
                TrixiParticles.foreach_point_neighbor(system, system, coords, coords, semi;
                                                      points=1:1) do a, b, pos_diff,
                                                                     distance
                    if distance < 1.8 / 12
                        push!(wrapped, Tuple(abs.(coords[:, a] - coords[:, b]) .> 0.5))
                    end
                end
                @test length(wrapped) == 2^d
            end

            for (method, operator) in ((:shepard, :interpolation),
                 (:gradient, :difference_gradient),
                 (:mixed, :pressure_continuity))
                row = only(filter(results) do r
                               r.method == method && r.operator == operator &&
                                   r.resolution == last(levels)
                           end)
                @test 1.85 < row.order < 2.1
            end
            constant_pressure = filter(r -> startswith(string(r.operator),
                                                       "constant_pressure_"),
                                       results)
            @test maximum(r -> r.error, constant_pressure) < 1e-12
            @test CSV.read(csv_file, DataFrame).l2_error == getproperty.(results, :error)
        end
    end

    @trixi_testset "2D periodic decaying shear wave" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(validation_dir(), "shear_wave_2d",
                                                  "validation_shear_wave_2d.jl");
                                         t_end=0.1, n_intervals=10,
                                         output_directory=mktempdir())
        summary = collect(CSV.File(summary_file))
        @test Set((r.solver, r.density_mode) for r in summary) ==
              Set([("wcsph", "summation"), ("wcsph", "continuity"),
                      ("edac", "summation"), ("edac", "continuity")])
        @test length(summary) == 4 && allunique(r.history_file for r in summary)
        for r in summary
            @test isnothing(check_shear_wave_errors(r, error_bounds))
            history = collect(CSV.File(joinpath(output_directory, r.history_file)))
            @test length(history) == 11 && first(history).time == 0 &&
                  last(history).time == t_end
            @test first(history).amplitude ≈ 1.0
            @test last(history).amplitude ≈ exp(-4pi^2 * nu * t_end) rtol=0.0015
        end
        @test_throws ErrorException check_shear_wave_errors(merge(first(summaries),
                                                                  (; pressure_rms=NaN)),
                                                            error_bounds)
    end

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

    @trixi_testset "TGV_2D EDAC summation with Sun shifting" begin
        root = mktempdir()
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(validation_dir(),
                                                  "taylor_green_vortex_2d",
                                                  "validation_taylor_green_vortex_2d.jl");
                                         solvers=(:edac,),
                                         density_calculators=(SummationDensity(),),
                                         shifting_methods=(:sun,), particle_spacing=1 / 16,
                                         tspan=(0.0, 0.1), output_root=root)
        @test sol.retcode == ReturnCode.Success
        @test last(sol.t) == 0.1
        @test count_rhs_allocations(sol) == 0
        @test fluid_system.shifting_technique isa ParticleShiftingTechnique{true}
        @test any(!iszero, fluid_system.cache.delta_v)

        dir = joinpath(root, "sun", "summation_density_relaxed", "edac",
                       "validation_run_taylor_green_vortex_2d_nparticles_16x16")
        history = CSV.read(joinpath(dir, "errors.csv"), DataFrame)
        @test length(history.L1v_fluid_1) > 2
        @test all(e -> 0 <= e < 0.06, history.L1v_fluid_1)
        @test first(history.L1p_fluid_1) < 1e-14
        @test all(e -> 0 <= e < 0.75, history.L1p_fluid_1)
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
end
