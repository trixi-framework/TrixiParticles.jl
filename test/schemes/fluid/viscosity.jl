@testset verbose=true "Viscosity" begin
    particle_spacing = 0.2
    smoothing_length = 1.2 * particle_spacing
    smoothing_kernel = SchoenbergCubicSplineKernel{2}()
    sound_speed = 10 * sqrt(9.81 * 0.9)

    state_equation = StateEquationCole(; sound_speed, reference_density=1000.0,
                                       exponent=7, clip_negative_pressure=false)

    fluid = rectangular_patch(particle_spacing, (3, 3), seed=1)

    v_diff = [0.3, -1.0]
    pos_diff = [-0.25 * smoothing_length, 0.375 * smoothing_length]
    distance = norm(pos_diff)
    rho_a = rho_b = rho_mean = 1000.0

    # We only test here that the values don't change
    @testset verbose=true "`ArtificialViscosityMonaghan`" begin
        viscosity = ArtificialViscosityMonaghan(alpha=0.02, beta=0.0)

        system_wcsph = WeaklyCompressibleSPHSystem(fluid; smoothing_kernel,
                                                   smoothing_length,
                                                   density_calculator=ContinuityDensity(),
                                                   state_equation, viscosity)

        grad_kernel = TrixiParticles.smoothing_kernel_grad(system_wcsph, pos_diff,
                                                           distance, 1)

        v = nothing
        v_a = v_diff
        v_b = zeros(2)
        m_a = 1.0
        m_b = 1.0

        dv = viscosity(zero(v_diff), system_wcsph, system_wcsph,
                       v, v, 1, 2, pos_diff, distance,
                       sound_speed, m_a, m_b, rho_a, rho_b, v_a, v_b, grad_kernel)

        @test isapprox(dv[1], -0.02049217623299368, atol=6e-15)
        @test isapprox(dv[2], 0.03073826434949052, atol=6e-15)

        # Test that `viscosity` accumulates correctly.
        dv0 = 2 * v_diff
        dv = viscosity(dv0, system_wcsph, system_wcsph,
                       v, v, 1, 2, pos_diff, distance,
                       sound_speed, m_a, m_b, rho_a, rho_b, v_a, v_b, grad_kernel)

        @test isapprox(dv[1], -0.02049217623299368 + dv0[1], atol=6e-15)
        @test isapprox(dv[2], 0.03073826434949052 + dv0[2], atol=6e-15)

        # The quadratic term must dissipate kinetic energy.
        # This test verifies its sign, which is not covered above since `beta=0`.
        viscosity_beta = ArtificialViscosityMonaghan(alpha=0.0, beta=2.0)
        dv_beta = zero(v_diff)
        dv_beta = viscosity_beta(dv_beta, system_wcsph, system_wcsph,
                                 v, v, 1, 2, pos_diff, distance,
                                 sound_speed, m_a, m_b, rho_a, rho_b, v_a, v_b, grad_kernel)
        @test dot(dv_beta, v_diff) < 0
    end

    @testset verbose=true "`ViscosityMorris`" begin
        nu = 7e-3
        viscosity = ViscosityMorris(; nu)
        system_wcsph = WeaklyCompressibleSPHSystem(fluid; smoothing_kernel,
                                                   smoothing_length,
                                                   density_calculator=ContinuityDensity(),
                                                   state_equation, viscosity)

        grad_kernel = TrixiParticles.smoothing_kernel_grad(system_wcsph, pos_diff,
                                                           distance, 1)
        v = fluid.velocity

        m_a = 0.01
        m_b = 0.01

        v[1, 1] = v_diff[1]
        v[2, 1] = v_diff[2]
        v[1, 2] = 0.0
        v[2, 2] = 0.0

        v_a = v[:, 1]
        v_b = v[:, 2]

        dv = viscosity(zero(pos_diff), system_wcsph, system_wcsph,
                       v, v, 1, 2, pos_diff, distance,
                       sound_speed, m_a, m_b, rho_a, rho_b, v_a, v_b, grad_kernel)

        @test isapprox(dv[1], -1.1432000918092537e-5, atol=6e-15)
        @test isapprox(dv[2], 3.810666972697512e-5, atol=6e-15)

        # Pairs farther apart than `sqrt(epsilon) * h` are not regularized.
        mu = nu * rho_a
        unregularized = m_b * 2mu * dot(pos_diff, grad_kernel) /
                        (rho_a * rho_b * distance^2) * v_diff
        @test dv ≈ unregularized

        # A near-coincident pair uses the bounded denominator and stays finite.
        close_diff = pos_diff / distance * 1e-3 * smoothing_length
        close_distance = norm(close_diff)
        close_grad = TrixiParticles.smoothing_kernel_grad(system_wcsph, close_diff,
                                                          close_distance, 1)
        dv_close = viscosity(zero(pos_diff), system_wcsph, system_wcsph,
                             v, v, 1, 2, close_diff, close_distance,
                             sound_speed, m_a, m_b, rho_a, rho_b, v_a, v_b, close_grad)
        @test all(isfinite, dv_close)
        @test dv_close ≈
              m_b * 2mu * dot(close_diff, close_grad) /
              (rho_a * rho_b * viscosity.epsilon * smoothing_length^2) * v_diff
    end
    @testset verbose=true "`ViscosityAdami`" begin
        viscosity = ViscosityAdami(nu=7e-3)
        system_wcsph = WeaklyCompressibleSPHSystem(fluid; smoothing_kernel,
                                                   smoothing_length,
                                                   density_calculator=ContinuityDensity(),
                                                   state_equation, viscosity)

        grad_kernel = TrixiParticles.smoothing_kernel_grad(system_wcsph, pos_diff,
                                                           distance, 1)
        v = fluid.velocity

        m_a = 0.01
        m_b = 0.01

        v[1, 1] = v_diff[1]
        v[2, 1] = v_diff[2]
        v[1, 2] = 0.0
        v[2, 2] = 0.0

        v_a = v[:, 1]
        v_b = v[:, 2]

        dv = viscosity(zero(pos_diff), system_wcsph, system_wcsph,
                       v, v, 1, 2, pos_diff, distance,
                       sound_speed, m_a, m_b, rho_a, rho_b, v_a, v_b, grad_kernel)

        @test isapprox(dv[1], -1.143200091809254e-5, atol=6e-15)
        @test isapprox(dv[2], 3.8106669726975135e-5, atol=6e-15)

        # Exercise the near-pair branch also used by Adami SGS and Carreau–Yasuda.
        # Unequal particle volumes distinguish this force from the Morris average.
        close_distance = sqrt(viscosity.epsilon) * smoothing_length / 2
        close_diff = close_distance * (pos_diff / distance)
        close_grad = TrixiParticles.smoothing_kernel_grad(system_wcsph, close_diff,
                                                          close_distance, 1)
        neighbor_density = rho_b / 2
        dv_close = viscosity(zero(pos_diff), system_wcsph, system_wcsph, v, v, 1, 2,
                             close_diff, close_distance, sound_speed, m_a, m_b, rho_a,
                             neighbor_density, v_a, v_b, close_grad)
        volumes_squared = (m_a / rho_a)^2 + (m_b / neighbor_density)^2
        mean_mu = 2 * viscosity.nu / (1 / rho_a + 1 / neighbor_density)
        @test dv_close ≈
              volumes_squared * mean_mu * dot(close_grad, close_diff) /
              (m_a * viscosity.epsilon * smoothing_length^2) * v_diff
    end

    @testset "Shear-mode decay on a periodic lattice" begin
        # At y=0 the exact viscous acceleration of v=(cos(2πy), 0) is (-4π²ν, 0).
        # Sum one complete kernel stencil, with unit density and h = Δx.
        dx = 1 / 64
        nu = 0.01
        kernel = SchoenbergQuinticSplineKernel{2}()
        acceleration = SVector(0.0, 0.0)
        for i in -3:3, j in -3:3
            offset = dx * SVector(i, j)
            r = norm(offset)
            0 < r < 3dx || continue
            grad = TrixiParticles.kernel_grad(kernel, offset, r, dx)
            velocity_difference = SVector(1 - cospi(2j * dx), 0.0)
            acceleration = TrixiParticles.add_dv_adami_viscosity(acceleration, dx, offset,
                                                                 r, grad, dx^2, dx^2,
                                                                 1.0, 1.0,
                                                                 velocity_difference,
                                                                 nu, nu, 0.01)
        end
        @test acceleration ≈ SVector(-4pi^2 * nu, 0.0) rtol=1e-3
    end
    @testset verbose=true "`ViscosityMorrisSGS`" begin
        nu = 7e-3
        viscosity = ViscosityMorrisSGS(; nu)
        system_wcsph = WeaklyCompressibleSPHSystem(fluid; smoothing_kernel,
                                                   smoothing_length,
                                                   density_calculator=ContinuityDensity(),
                                                   state_equation, viscosity)

        grad_kernel = TrixiParticles.smoothing_kernel_grad(system_wcsph, pos_diff,
                                                           distance, 1)

        v = fluid.velocity

        m_a = 0.01
        m_b = 0.01

        v[1, 1] = v_diff[1]
        v[2, 1] = v_diff[2]
        v[1, 2] = 0.0
        v[2, 2] = 0.0

        v_a = v[:, 1]
        v_b = v[:, 2]

        dv = viscosity(zero(pos_diff), system_wcsph, system_wcsph,
                       v, v, 1, 2, pos_diff, distance,
                       sound_speed, m_a, m_b, rho_a, rho_b, v_a, v_b, grad_kernel)

        @test isapprox(dv[1], -2.0428435043163696e-5, atol=6e-15)
        @test isapprox(dv[2], 6.809478347721232e-5, atol=6e-15)
    end
    @testset verbose=true "`ViscosityAdamiSGS`" begin
        viscosity = ViscosityAdamiSGS(nu=7e-3)
        system_wcsph = WeaklyCompressibleSPHSystem(fluid; smoothing_kernel,
                                                   smoothing_length,
                                                   density_calculator=ContinuityDensity(),
                                                   state_equation, viscosity)

        grad_kernel = TrixiParticles.smoothing_kernel_grad(system_wcsph, pos_diff,
                                                           distance, 1)
        v = fluid.velocity

        m_a = 0.01
        m_b = 0.01

        v[1, 1] = v_diff[1]
        v[2, 1] = v_diff[2]
        v[1, 2] = 0.0
        v[2, 2] = 0.0

        v_a = v[:, 1]
        v_b = v[:, 2]

        dv = viscosity(zero(pos_diff), system_wcsph, system_wcsph,
                       v, v, 1, 2, pos_diff, distance,
                       sound_speed, m_a, m_b, rho_a, rho_b, v_a, v_b, grad_kernel)

        @test isapprox(dv[1], -2.0428435043163696e-5, atol=6e-15)
        @test isapprox(dv[2], 6.809478347721232e-5, atol=6e-15)
    end

    @testset verbose=true "`ViscosityCarreauYasuda`" begin
        v = fluid.velocity
        v .= 0.0
        v[1, 1] = v_diff[1]
        v[2, 1] = v_diff[2]

        m_a = 0.01
        m_b = 0.01

        # ------------------------------------------------------------------
        # 1) Newtonian limit: should match the constant-viscosity behavior
        # ------------------------------------------------------------------
        nu = 7e-3
        viscosity = ViscosityCarreauYasuda(nu0=nu,
                                           nu_inf=nu,
                                           lambda=1.0,
                                           a=2.0,
                                           n=1.0,
                                           epsilon=0.01)
        system_wcsph = WeaklyCompressibleSPHSystem(fluid; smoothing_kernel,
                                                   smoothing_length,
                                                   density_calculator=ContinuityDensity(),
                                                   state_equation, viscosity)

        grad_kernel = TrixiParticles.smoothing_kernel_grad(system_wcsph, pos_diff,
                                                           distance, 1)
        v_a = v[:, 1]
        v_b = v[:, 2]

        dv = viscosity(zero(pos_diff), system_wcsph, system_wcsph,
                       v, v, 1, 2, pos_diff, distance,
                       sound_speed, m_a, m_b, rho_a, rho_b, v_a, v_b, grad_kernel)

        @test isapprox(dv[1], -1.143200091809254e-5, atol=6e-15)
        @test isapprox(dv[2], 3.8106669726975135e-5, atol=6e-15)

        # ------------------------------------------------------------------
        # 2) Shear-thinning case: fixed (precomputed) values
        # ------------------------------------------------------------------
        viscosity = ViscosityCarreauYasuda(nu0=3.5e-6,
                                           nu_inf=1.0e-6,
                                           lambda=3.313e-2,
                                           a=2.0,
                                           n=0.3,
                                           epsilon=0.01)
        system_wcsph = WeaklyCompressibleSPHSystem(fluid; smoothing_kernel,
                                                   smoothing_length,
                                                   density_calculator=ContinuityDensity(),
                                                   state_equation, viscosity)

        grad_kernel = TrixiParticles.smoothing_kernel_grad(system_wcsph, pos_diff,
                                                           distance, 1)
        v_a = v[:, 1]
        v_b = v[:, 2]

        dv = viscosity(zero(pos_diff), system_wcsph, system_wcsph,
                       v, v, 1, 2, pos_diff, distance,
                       sound_speed, m_a, m_b, rho_a, rho_b, v_a, v_b, grad_kernel)

        @test isapprox(dv[1], -5.579219722139188e-9, atol=6e-15)
        @test isapprox(dv[2], 1.859739907379729e-8, atol=6e-15)
    end
end
