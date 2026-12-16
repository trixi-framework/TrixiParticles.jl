using Test, TrixiParticles
using LinearAlgebra: I, dot, norm

include(joinpath(validation_dir(), "slip_wall_2d", "phase5", "mesh_curvature.jl"))
using .SlipWallMeshCurvature: SlipWallMeshCurvature as C

@testset "Mesh curvature recovers unequal tangent stretches" begin
    b, c = 0.8, 0.65
    wall = C.sampled_sphere(16, 1 / 28; axes=SVector(1.0, b, c))
    d = 0.06
    x = SVector(1 - d, 0.0, 0.0)
    s = wall_state(wall, x)
    # Principal curvatures at the pole on the parallel surface through x.
    k1, k2 = -1 / (b^2 - d), -1 / (c^2 - d)
    @test s.distance ≈ d atol=0.01
    @test s.normal ≈ SVector(-1.0, 0.0, 0.0) atol=0.008
    @test s.curvature[2, 2] ≈ k1 rtol=0.1
    @test s.curvature[3, 3] ≈ k2 rtol=0.1
    @test norm(s.curvature * s.normal) < 1e-12
    @test s.curvature ≈ s.curvature'
    stretch = C.TP.reflection_tangent_map(s.curvature, s.distance)
    # Compare the stretch separately from the independently tested distance.
    @test C.TP.det(stretch) ≈ (1 - 2s.distance*k1) * (1 - 2s.distance*k2) rtol=0.04
    @test norm(stretch * s.normal - s.normal) < 1e-12
    @test FreeSlip(wall).reflect_viscosity

    outside = SampledWall(wall.sdf; fluid_inside=false, curvature=true,
                          smoothing_length=wall.smoothing_length)
    x_out = SVector(1 + d, 0.0, 0.0)
    s_out = wall_state(outside, x_out)
    # Reversing the fluid side changes curvature sign and contracts its image.
    @test s_out.distance > 0 && s_out.curvature[3, 3] > 0
    @test 0 < C.TP.det(C.TP.reflection_tangent_map(s_out.curvature, s_out.distance)) < 1
    @test_throws ArgumentError C.TP.reflection_tangent_map(C.TP.SMatrix{2, 2}(0.0, 0.0, 0.0,
                                                                              4.0), 0.2)
end

@testset "Manufactured ellipse is impermeable and shear free" begin
    for theta in range(0.0, 2pi; length=17)[1:16]
        q = C.E.ellipse_point(theta)
        n = -C.E.outward_normal(q)
        tau = C.turn(n)
        v = C.ellipse_velocity(q)
        G = C.FD.jacobian(C.ellipse_velocity, q)
        @test abs(dot(n, v)) < 1e-12
        @test abs(dot(tau, (G + G') * n)) < 1e-11
    end
    exact = C.CurvedEllipse()
    sampled = C.ellipse_mesh(384, 1 / 192)
    reference = C.operators(C.ellipse_problem(24, exact), exact, C.ellipse_viscosity)
    measured = C.operators(C.ellipse_problem(24, sampled), exact, C.ellipse_viscosity)
    truncated = C.operators(C.ellipse_problem(24, nothing), exact, C.ellipse_viscosity)
    @test measured.residual ≈ reference.residual rtol=0.12
    @test measured.residual < 0.1truncated.residual
end
