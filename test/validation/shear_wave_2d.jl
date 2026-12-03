@trixi_testset "2D periodic decaying shear wave" begin
    # Coarse CI run: a non-negligible decay, both pressure formulations, and
    # explicit error limits appropriate for the shorter time window/coarser grid.
    wc_limits = (; velocity_error=0.012, amplitude_error=0.002, cross_stream=0.01,
                 pressure_rms=0.08)
    edac_limits = (; velocity_error=0.006, amplitude_error=0.002, cross_stream=0.003,
                   pressure_rms=0.01)
    @trixi_test_nowarn trixi_include(@__MODULE__,
                                     joinpath(validation_dir(), "shear_wave_2d",
                                              "validation_shear_wave_2d.jl");
                                     resolutions=(32,), methods=(:projected, :edac),
                                     t_end=0.2,
                                     n_intervals=40, probe_iterations=(0, 5, 50),
                                     error_bounds=Dict(:projected => wc_limits,
                                                       :edac => edac_limits),
                                     output_directory=mktempdir())
    # Independent check that the analytical field solves the viscous PDE.
    x = SVector(0.13, 0.21)
    dt = 1e-5
    dy = SVector(0.0, 1e-4)
    speed(y, t) = shear_velocity(y, t, nu)[1]
    @test (speed(x, 0.3 + dt) - speed(x, 0.3 - dt)) / (2dt) ≈
          nu * (speed(x + dy, 0.3) - 2speed(x, 0.3) + speed(x - dy, 0.3)) / dy[2]^2 rtol=1e-6

    summary = collect(CSV.File(joinpath(output_directory, "summary.csv")))
    @test Set(r.method for r in summary) == Set(["projected", "edac"])
    for r in summary
        hist = collect(CSV.File(joinpath(output_directory,
                                         "history_$(r.method)_32_1234.csv")))
        @test length(hist) == 41 && first(hist).time == 0 && last(hist).time == 0.2
        @test last(hist).amplitude ≈ exp(-4pi^2 * nu * t_end) rtol=0.003
        @test all(s -> isapprox(s.velocity_error^2,
                                s.amplitude_error^2 + s.cross_stream^2 +
                                s.streamwise_residual^2; atol=1e-14), hist)
        @test all(s -> isapprox(s.pressure_rms^2, s.pressure_mean^2 + s.pressure_noise^2),
                  hist)
        @test isnothing(check_shear_wave_errors(r, error_bounds))
    end
    @test_throws ErrorException check_shear_wave_errors(merge(first(summaries),
                                                              (; pressure_rms=NaN)),
                                                        error_bounds)

    hist = collect(CSV.File(joinpath(output_directory, "history_projected_32_1234.csv")))
    probes = collect(CSV.File(joinpath(output_directory, "probe_projected_32_1234.csv")))
    for r in hist[[1, 21, 41]]
        before, applied, tighter = filter(s -> s.time == r.time, probes)
        @test before.raw ≈ r.raw_before && before.shepard ≈ r.shepard_before
        @test applied.raw ≈ r.raw_shift && applied.shepard ≈ r.shepard_shift
        @test tighter.raw < before.raw
    end
end

@trixi_testset "Shear-wave TGV controls" begin
    @trixi_test_nowarn trixi_include(@__MODULE__,
                                     joinpath(validation_dir(), "shear_wave_2d",
                                              "validation_shear_wave_2d.jl");
                                     methods=(:wc_none, :edac_none, :wc_cont_none, :ec_none,
                                              :ec_mixed, :wc_cont_gradient, :projected2,
                                              :tvf),
                                     resolutions=(16,), t_end=0.01, n_intervals=2,
                                     probe_iterations=(), error_bounds=nothing,
                                     output_directory=mktempdir())
    @test Set(r.formulation for r in summaries if r.correction === :none) ==
          Set((:wcsph_summation, :edac_summation, :wcsph_continuity, :edac_continuity))
    for r in summaries
        @test r.initial_distribution === :relaxed && r.min_spacing_p01_dx > 0
        @test isfinite(r.velocity_error) && isfinite(r.pressure_rms)
        if r.formulation in (:wcsph_continuity, :edac_continuity)
            @test ismissing(r.raw_shift) && ismissing(r.shepard_shift)
        elseif r.correction === :none
            @test isfinite(r.raw_shift) && ismissing(r.shepard_shift)
        end
    end
    projected = only(filter(r -> r.method === :projected2, summaries))
    @test projected.shift === :projection2 && projected.raw_shift < projected.raw_before
end
