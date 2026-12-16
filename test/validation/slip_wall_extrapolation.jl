using Test, TrixiParticles
using LinearAlgebra: dot

include(joinpath(validation_dir(), "slip_wall_2d", "phase3", "compare_extrapolation.jl"))
using .SlipWallExtrapolation: SlipWallExtrapolation as E

@testset "Marrone fixed-ghost pressure comparator" begin
    TP = TrixiParticles
    @testset "Rank-deficient and empty stencils" begin
        b = SVector(1.0, 0.1, -0.2)
        moment = 2 * b * transpose(b)
        coeff, affine = E.marrone_coefficients(moment)
        @test !affine
        @test dot(coeff, 2 * 7 * b) ≈ 7
        coeff, affine = E.marrone_coefficients(zero(moment))
        @test !affine && iszero(coeff)
    end

    @testset "Ghost geometry and affine pressure" begin
        ode = E.problem(32, :marrone, :continuity; frozen=true)
        f, wall = E.prepare(ode)
        model = wall.boundary_model
        ghosts = model.cache.ghosts
        @test ghosts.coordinates[1, :] == wall.coordinates[1, :]
        @test all(0 .< ghosts.coordinates[2, :] .< 1)
        @test all(E.V.distance_to_wall.(ghosts.coordinates[2, :]) .≈
                  abs.(E.V.distance_to_wall.(wall.coordinates[2, :])))
        @test all(ghosts.affine) && minimum(ghosts.support) > 0

        # Affine in x and even across the two y walls. Exclude the x seam.
        field(x) = 0.2 + 0.3x[1]
        samples = field.(eachcol(f.initial_condition.coordinates))
        rho = f.initial_condition.density
        E.reconstruct!(ode, samples, rho)
        mask = 5 / 32 .< wall.coordinates[1, :] .< 1 - 5 / 32
        @test model.pressure[mask] ≈ field.(eachcol(wall.coordinates[:, mask])) atol=1e-12
        @test model.cache.density ≈
              [TP.inverse_state_equation(f.state_equation, p) for p in model.pressure]
        expected = copy(model.pressure)
        E.reconstruct!(ode, fill(0.1, length(samples)), rho)
        @test model.pressure ≈ fill(0.1, length(expected)) atol=1e-12
        E.reconstruct!(ode, samples, rho)
        @test model.pressure == expected
    end
end
