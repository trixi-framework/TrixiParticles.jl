using Test, TrixiParticles
using LinearAlgebra: norm

include(joinpath(validation_dir(), "slip_wall_2d", "phase6", "run.jl"))
using .SlipWallPhase6: SlipWallPhase6 as P6

@testset "Rotating no-slip wall uses velocity at the physical surface" begin
    g = RadialShell((0.0, 0.0), 1.0; inner=0.5)
    omega = 0.7
    velocity(x) = omega * P6.turn(x)
    slip = NoSlip(g; wall_velocity=velocity)
    for r in (0.55, 0.93)
        x = SVector(r, 0.0)
        q = wall_state(g, x)
        positions = reshape(collect(x), 2, 1)
        image = P6.TP.image_pair(slip, q, positions, 1, zero(x), 0.15)
        @test P6.TP.reflected_image_velocity(slip, velocity(x), image, q, positions, 1) ≈
              velocity(x - image.offset)
    end
    image = P6.stokes(16, :edac, :image)[1]
    @test 0.98 < image.drag_ratio < 1.01
    @test image.momentum_error < 0.005
    @test P6.stokes(16, :edac, :zero)[1].drag_ratio ≈ 0 atol=1e-12
end

@testset "Hydrodynamic interface load uses material mass for rigid mechanics" begin
    r, _ = P6.rigid_case(16)
    @test r.closure < 1e-12
    @test r.material_mass / r.hydrodynamic_mass ≈ 1.2
    @test r.initial_buoyancy_ratio ≈ 1 atol=0.01
    @test abs(r.body_work - r.body_energy_change) < 0.01abs(r.body_work)
end
