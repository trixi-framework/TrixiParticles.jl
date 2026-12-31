@testset verbose=true "Periodic particle relaxation" begin
    @testset "Periodic seams" begin
        # Relax particles near opposite corners along every axis, regardless of origin.
        for dims in 1:3
            widths = Float32[2, 1, 1.5][1:dims]
            lower = Float32[-2, 3, -4][1:dims]
            box = PeriodicBox(min_corner=lower, max_corner=lower + widths)
            x = hcat(lower .+ 0.02f0, lower + widths .- 0.02f0)
            translated = x .+ widths
            original = copy(x)
            for cloud in (x, translated)
                @test relax_periodic_particles!(cloud, 0.1f0, box; iterations=1,
                                                perturbation=0,
                                                smoothing_kernel=SchoenbergCubicSplineKernel{dims}()) ===
                      cloud
            end
            @test all(original[:, 1] .< x[:, 1] .< x[:, 2] .< original[:, 2])
            @test translated ≈ x
        end

        # On coarse grids the capped support includes only the image across the seam.
        box = PeriodicBox(min_corner=(0.0,), max_corner=(1.0,))
        x = [0.2 0.8]
        relax_periodic_particles!(x, 0.15, box; iterations=1, perturbation=0)
        @test 0.2 < x[1] < x[2] < 0.8

        lattice = [0.125 0.375 0.625 0.875]
        x = copy(lattice)
        relax_periodic_particles!(x, 0.25, box; iterations=4, perturbation=0)
        @test x ≈ lattice

        # A pair separated by half the shortest side or more is outside the support.
        box2 = PeriodicBox(min_corner=(0.0, 0.0), max_corner=(1.0, 1.0))
        x = [0.25 0.75; 0.4 0.6]
        original = copy(x)
        relax_periodic_particles!(x, 0.2, box2; iterations=1, perturbation=0,
                                  smoothing_length=0.5)
        @test x == original
    end

    @testset "Displacement limit" begin
        # Use a wide box so a large displacement cannot wrap around to a small one.
        box = PeriodicBox(min_corner=(-2048.0,), max_corner=(2048.0,))
        x = [-0.05 0.05]
        relax_periodic_particles!(x, 0.2, box; smoothing_length=0.16,
                                  iterations=1, perturbation=0)
        @test x ≈ [-0.07 0.07]

        # A spacing near the support boundary gives a tiny weight at the spacing.
        x = Float32[-0.02 0.02]
        relax_periodic_particles!(x, 0.1f0, box; smoothing_length=0.051f0,
                                  iterations=1, perturbation=0)
        @test x ≈ Float32[-0.03 0.03] atol=2eps(Float32(2048))
    end

    @testset "Perturbation and invalid input" begin
        box = PeriodicBox(min_corner=(0.0,), max_corner=(1.0,))
        coordinates = [0.8 1.1]
        x = relax_periodic_particles!(copy(coordinates), 0.2, box; seed=42, iterations=0)
        @test x == relax_periodic_particles!(copy(coordinates), 0.2, box;
                                        seed=42, iterations=0)
        @test x != relax_periodic_particles!(copy(coordinates), 0.2, box;
                                        seed=43, iterations=0)
        @test all(0 .<= x .< 1)

        @test_throws DimensionMismatch relax_periodic_particles!(zeros(2, 2), 0.2, box)
        @test_throws ArgumentError relax_periodic_particles!(copy(coordinates), 0.0, box)
        x = copy(coordinates)
        @test_throws ArgumentError relax_periodic_particles!(x, 0.2, box;
                                                             smoothing_length=0.05)
        @test x == coordinates
    end
end
