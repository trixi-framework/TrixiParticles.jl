using Test, TrixiParticles
using LinearAlgebra: norm

include(joinpath(validation_dir(), "slip_wall_2d", "phase5", "curved_discretization.jl"))
using .CurvedWallDiscretization: CurvedWallDiscretization as D

@testset "Quadratic viscous consistency" begin
    # The tilted, asymmetric cloud has a nonzero first moment. Test all six
    # Hessian components together, including mixed terms and affine rotation.
    TP = TrixiParticles
    h = 0.13
    offsets = [SVector(i + 0.2j, j - 0.16k, k + 0.12i) / 3
               for i in -1:2, j in 0:2, k in -2:1 if (i, j, k) != (0, 0, 0)]
    polynomial(x) = SVector(2x[2] + x[1]^2 - x[3]^2 + 2x[2]*x[3],
                            -2x[1] + x[2]^2 + 3x[3]^2 - x[1]*x[2],
                            x[1] + 2x[1]^2 + x[1]*x[3])
    moments, rhs = mapreduce((a, b) -> map(+, a, b), offsets) do off
        q = TP.laplacian_basis(off)
        TP.viscous_moments(q, polynomial(h*off), exp(-sum(abs2, off)))
    end
    @test TP.quadratic_laplacian(moments, rhs, Val(3), h) ≈ SVector(0, 8, 4) atol=1e-12
    @test_throws ArgumentError TP.quadratic_laplacian(zero(moments), zero(rhs), Val(3), h)

    exact = RadialShell((0.0, 0.0, 0.0), 1.0)
    original = D.C.operators(D.C.sphere_problem(12, exact), exact, zero)
    quadratic = D.C.operators(D.C.sphere_problem(12, exact; viscous_operator=:quadratic),
                              exact, zero)
    @test original.residual > 0.01
    @test quadratic.residual < 1e-12
    @test quadratic.divergence == original.divergence
end

@testset "Centrifugal extrapolation reproduces solid rotation" begin
    for n in (16, 32)
        native, supplied = D.pressure_replay(n, false)
        corrected = only(D.pressure_replay(n, false; curvature_pressure=true))
        @test corrected.radial ≈ supplied.radial atol=1e-12
        @test corrected.tangent ≈ supplied.tangent atol=1e-12
        @test corrected.radial < 0.01native.radial
    end
end
