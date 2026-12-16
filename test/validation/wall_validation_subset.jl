@trixi_testset "Selected wall validations with continuity density" begin
    cases = joinpath(validation_dir(), "slip_wall_2d")
    include(joinpath(cases, "slip_wall_vortex.jl"))
    include(joinpath(cases, "phase6", "run.jl"))
    include(joinpath(cases, "phase5", "ellipse.jl"))
    include(joinpath(validation_dir(), "free_surface_2d", "hydrostatic_surface.jl"))
    P6 = SlipWallPhase6
    P5 = P6.P5

    @testset "Planar reflected vortex ($solver)" for solver in (:edac, :wcsph)
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(cases, "validation_slip_wall_2d.jl");
                                         resolutions=(32,), solvers=(solver,),
                                         density_modes=(:continuity,),
                                         gradients=(:gradient,),
                                         wall_gradients=(:none,), reflect_viscosity=true,
                                         reflect_continuity=true,
                                         reflect_edac=solver === :edac,
                                         output_directory=mktempdir())
        r = only(summaries)
        history = CSV.File(joinpath(output_directory, r.history_file))
        @test collect(history.time) ≈ range(0.0, 0.1; length=11)
        @test history.wall_count + history.interior_count == fill(32^2, length(history))
        @test r.wall_force_error < 0.09
        @test r.max_normal < 0.0065
        @test r.max_wall_pressure < 0.21
        @test r.min_clearance_dx > 0.2
    end

    @testset "Reflected acoustic compression" begin
        row, history = P5.wave(32, :edac, :geometry, false; end_time=0.1, samples=21)
        @test last(history).t ≈ 0.1
        @test row.max_phase < 0.03
        @test abs(row.amplitude - 1) < 0.005
        @test row.pressure < 0.02
        @test row.clearance > 0.4
    end

    @testset "Reflected planar no slip" begin
        row, _ = P6.stokes(16, :edac, :image; end_time=0.1)
        @test 0.98 < row.drag_ratio < 1.01
        @test row.velocity < 0.002
        @test row.momentum_error < 0.002
        @test row.clearance > 0.4
    end

    @testset "Curved pressure with viscous images" begin
        row, _ = P5.curved(16, :geometry, false; curvature_pressure=true)
        @test row.velocity < 0.005
        @test row.pressure < 0.06
        @test abs(row.angular_drift) < 0.005
        @test row.clearance > 0.2
    end

    @testset "Sampled normals in the ellipse" begin
        geometry = SlipWallEllipse.sample_wall(192, 1 / 128)
        row, _ = SlipWallEllipse.experiment(24, geometry)
        @test row.velocity < 0.001
        @test row.pressure < 0.004
        @test row.clearance > 0.2
    end

    @testset "Free-surface gravity wave" begin
        row, _ = HydrostaticSurface.standing_wave(16, :edac, true, 1.0, 10.0, 0.01, 12)
        @test row.max_error < 0.12
        @test 0.88 < row.crest_ratio < 1.12
    end

    @testset "Rigid-body interface" begin
        row, _ = P6.rigid_case(16)
        @test row.closure < 1e-12
        @test row.initial_buoyancy_ratio ≈ 1 atol=0.01
        @test row.material_mass / row.hydrodynamic_mass ≈ 1.2
    end
end
