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
        if VERSION < v"1.12"
            # Older Julia versions produce allocations because `get_neighborhood_search`
            # is not type-stable with TLSPH.
            @test count_rhs_allocations(sol) < 200
        else
            @test count_rhs_allocations(sol) == 0
        end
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
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(validation_dir(),
                                                  "taylor_green_vortex_2d",
                                                  "validation_taylor_green_vortex_2d.jl"),
                                         tspan=(0.0, 0.01)) [
            r"WARNING: Method definition pressure_function.*\n",
            r"WARNING: Method definition initial_pressure_function.*\n",
            r"WARNING: Method definition velocity_function.*\n",
            r"WARNING: Method definition initial_velocity_function.*\n"
        ]
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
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

    @trixi_testset "vortex_street_2d (smoke test)" begin
        case_dir = joinpath(validation_dir(), "vortex_street_2d")

        # Check the setup at five particle spacings across the cylinder. This short run
        # does not reach periodic vortex shedding. At this resolution, the shedding is
        # chaotic, so floating point differences between platforms change the force
        # statistics considerably, even with `SerialUpdate()`.
        # For a physical comparison, run the validation described in
        # `validation/vortex_street_2d/README.md`.
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(case_dir,
                                                  "validation_vortex_street_2d.jl"),
                                         resolution_factor=0.2, tspan=(0.0, 0.2),
                                         output_directory=mktempdir(),
                                         update_strategy=SerialUpdate()) [
            r"\[ Info: To create the self-interaction neighborhood search.*\n"
        ]
        @test sol.retcode == ReturnCode.Success
        @test sol.t[end] == 0.2
        @test count_rhs_allocations(sol) == 0

        # The reader checks that drag, lift and wake samples are finite and aligned.
        # Sampling every 0.02 s, including both endpoints, gives eleven samples.
        include(joinpath(case_dir, "vortex_street_utils.jl"))
        data = JSON.parsefile(joinpath(output_directory, output_filename * ".json"))
        result = vortex_street_result(data)
        @test length(result.times) == 11
        @test isapprox(result.times, collect(0.0:0.02:0.2), rtol=1e-8)

        # Compare the startup window with the reference at the same resolution.
        # The shedding is chaotic, but perturbations of the order of the machine precision
        # only grow to about 1e-9 until `t = 0.2`.
        reference_file = joinpath(case_dir, "validation_reference_5.json")
        reference = vortex_street_result(JSON.parsefile(reference_file))
        startup = eachindex(result.times)
        @test isapprox(result.times, reference.times[startup], rtol=1e-8)
        @test isapprox(result.drag, reference.drag[startup], atol=1e-4)
        @test isapprox(result.lift, reference.lift[startup], atol=1e-5)
        @test isapprox(result.wake, reference.wake[startup], atol=1e-6)
    end

    @trixi_testset "vortex_street_2d (reference data)" begin
        # Analyze the committed reference data with the default parameters.
        # No simulation is involved, so the results are deterministic and we can use
        # tight tolerances.
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(validation_dir(), "vortex_street_2d",
                                                  "plot_vortex_street_reference_2d.jl")) [
            r"┌ Info: .*\n",
            r"└ .*\n"
        ]

        @test isapprox(analysis.strouhal_lift, 0.20684736091298148, rtol=1e-8)
        @test isapprox(analysis.strouhal_wake, 0.20684736091298148, rtol=1e-8)
        @test isapprox(analysis.mean_drag, 1.592874195484588, rtol=1e-8)
        @test isapprox(analysis.lift_amplitude, 0.8373496986802798, rtol=1e-8)

        # The spectra each sum to one over the non-DC bins.
        @test first(analysis.lift_power) == first(analysis.wake_power) == 0
        @test isapprox(sum(analysis.lift_power), 1, rtol=1e-8)
        @test isapprox(sum(analysis.wake_power), 1, rtol=1e-8)
        @test isapprox(analysis.lift_band_fraction, 0.9867795445851467, rtol=1e-8)
        @test isapprox(analysis.wake_band_fraction, 0.9840428930449491, rtol=1e-8)
    end

    @trixi_testset "vortex_street_2d (reference data convergence)" begin
        # Catch errors when regenerating the reference files. The results at
        # `d / Δx = 20, 50, 100` must approach the finest run at `d / Δx = 200`.
        # The coarser runs do not converge monotonically, so they are not checked here.
        case_dir = joinpath(validation_dir(), "vortex_street_2d")
        include(joinpath(case_dir, "vortex_street_utils.jl"))

        function read_analysis(n)
            data = JSON.parsefile(joinpath(case_dir, "validation_reference_$n.json"))
            return analyze_vortex_street(vortex_street_result(data))
        end

        reference = read_analysis(200)
        analyses = read_analysis.((20, 50, 100))
        relative_error(a, quantity) = abs(a[quantity] / reference[quantity] - 1)

        for quantity in (:mean_drag, :lift_amplitude)
            errors = relative_error.(analyses, quantity)
            @test issorted(errors, rev=true)
            @test errors[1] < 0.15
        end

        # The Strouhal numbers must agree up to one bin of the frequency spectrum.
        # With `d = 0.1` and `U = 1`, the Strouhal number is `St = f * d / U = 0.1 * f`.
        strouhal_bin = 0.1 * reference.frequencies[2]
        for analysis in analyses, quantity in (:strouhal_lift, :strouhal_wake)
            @test abs(analysis[quantity] - reference[quantity]) <= strouhal_bin
        end
    end
end
