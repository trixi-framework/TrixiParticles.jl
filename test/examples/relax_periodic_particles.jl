@trixi_testset "Periodic particle relaxation" begin
    include(joinpath(examples_dir(), "preprocessing", "relax_periodic_particles.jl"))

    # Two particles near opposite corners are close neighbors across every periodic
    # seam. Relaxation should separate them along *every* axis, regardless of origin.
    for dims in 1:3
        widths = Float32[2, 1, 1.5][1:dims]
        lower = Float32[-2, 3, -4][1:dims]
        box = PeriodicBox(min_corner=lower, max_corner=lower + widths)
        x = hcat(lower .+ 0.02f0, lower + widths .- 0.02f0)
        # Equivalent coordinates one box away must give the same relaxed positions.
        translated = x .+ widths
        original = copy(x)
        for cloud in (x, translated)
            @test relax_periodic_particles!(cloud, 0.1f0, box; iterations=1, perturbation=0,
                                            smoothing_kernel=SchoenbergCubicSplineKernel{dims}()) ===
                  cloud
        end
        @test all(original[:, 1] .< x[:, 1] .< x[:, 2] .< original[:, 2])
        @test translated ≈ x
    end

    # Both images lie inside the kernel support. The pair must repel across the seam.
    box = PeriodicBox(min_corner=(0.0,), max_corner=(1.0,))
    x = [0.2 0.8]
    relax_periodic_particles!(x, 0.15, box; iterations=1, perturbation=0)
    @test 0.2 < x[1] < x[2] < 0.8
end
