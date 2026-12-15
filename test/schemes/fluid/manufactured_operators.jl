@trixi_testset "Manufactured SPH operators" begin
    TP = TrixiParticles

    # Uniform density and zero pressure isolate viscosity in the momentum rows.
    # With no shifting or diffusion the last row is the physical density rate.
    function periodic_problem(n, solver; gradient_correction=GradientCorrection(),
                              perturb=false)
        dx = 1 / n
        patch = RectangularShape(dx, (n, n), (0.0, 0.0); density=1.0)
        if perturb
            rng = Random.Xoshiro(1234)
            patch.coordinates .+= (rand(rng, 2, n^2) .- 0.5) .* (0.2dx)
        end
        common = (; smoothing_kernel=WendlandC6Kernel{2}(), smoothing_length=1.6dx,
                  density_calculator=ContinuityDensity(), gradient_correction,
                  viscosity=ViscosityAdami(nu=0.01))
        if solver === :edac
            fluid = EntropicallyDampedSPHSystem(patch; sound_speed=10.0, alpha=0.0,
                                                common...)
        else
            eos = StateEquationCole(; sound_speed=10.0, reference_density=1.0, exponent=1)
            fluid = WeaklyCompressibleSPHSystem(patch; state_equation=eos, common...)
        end
        box = PeriodicBox(min_corner=(0.0, 0.0), max_corner=(1.0, 1.0))
        search = GridNeighborhoodSearch{2}(periodic_box=box)
        semi = Semidiscretization(fluid; neighborhood_search=search,
                                  parallelization_backend=SerialBackend())
        return semidiscretize(semi, (0.0, 0.1); reset_threads=false)
    end

    function rates(ode, velocity)
        semi = ode.p.semi
        fluid = first(semi.systems)
        v, u = ode.u0.x
        dv = zero(v)
        GC.@preserve v dv begin
            vf = TP.wrap_v(v, fluid, semi)
            for (i, x) in enumerate(eachcol(fluid.initial_condition.coordinates))
                vf[1:2, i] .= velocity(x)
            end
            TP.kick!(dv, v, u, ode.p, 0.0)
            df = TP.wrap_v(dv, fluid, semi)
            return Array(df)
        end
    end

    compression(x) = SVector(sinpi(2x[1]), 0.5sinpi(2x[2]))
    density_rate(x) = -2pi * (cospi(2x[1]) + 0.5cospi(2x[2]))
    vortex(x) = SVector(sinpi(2x[1]) * cospi(2x[2]), -cospi(2x[1]) * sinpi(2x[2]))

    @testset "Periodic refinement ($solver)" for solver in (:wcsph, :edac)
        errors = map((16, 32, 64)) do n
            ode = periodic_problem(n, solver)
            x = eachcol(only(ode.p.semi.systems).initial_condition.coordinates)
            dv = rates(ode, compression)
            exact = density_rate.(x)
            if solver === :edac
                # The acoustic pressure rate is c² times the density rate.
                @test dv[3, :] ≈ 100 .* dv[end, :]
            end
            flow = rates(ode, vortex)
            @test maximum(abs, flow[end, :]) < 1e-12
            viscous = (-8pi^2 * 0.01) .* reduce(hcat, vortex.(x))
            return (norm(dv[end, :] - exact) / norm(exact),
                    norm(flow[1:2, :] - viscous) / norm(viscous))
        end
        for i in 1:2, j in 1:2
            @test 1.9 < log2(errors[j][i] / errors[j + 1][i]) < 2.1
        end
    end

    @testset "Affine reproduction on perturbed particles" begin
        affine(x) = SVector(x[1] + 0.3x[2], 0.2x[1] + 0.5x[2])
        for correction in (GradientCorrection(), MixedKernelGradientCorrection())
            ode = periodic_problem(16, :edac; gradient_correction=correction, perturb=true)
            fluid = only(ode.p.semi.systems)
            # An affine field is not periodic. Exclude stencils crossing the seam.
            radius = TP.compact_support(fluid, fluid)
            interior = [all(z -> radius < z < 1 - radius, x)
                        for x in eachcol(fluid.initial_condition.coordinates)]
            @test any(interior)
            @test all(iszero, rates(ode, _ -> SVector(1.0, 0.0)))
            @test maximum(abs, rates(ode, affine)[end, interior] .+ 1.5) < 1e-12
        end
    end
end
