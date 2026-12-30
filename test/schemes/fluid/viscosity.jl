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
    legacy_epsilon = 0.01
    legacy_attenuation = distance^2 / (distance^2 + legacy_epsilon * smoothing_length^2)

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
        legacy_viscosity = ViscosityMorris(; nu, epsilon=legacy_epsilon)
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

        dv_legacy = legacy_viscosity(zero(v_diff), system_wcsph, system_wcsph,
                                     v, v, 1, 2, pos_diff, distance,
                                     sound_speed, m_a, m_b, rho_a, rho_b, v_a, v_b,
                                     grad_kernel)

        @test dv_legacy ≈ [-1.0895602048035404e-5, 3.631867349345135e-5]
        @test dv_legacy ≈ legacy_attenuation * dv
    end
    @testset verbose=true "`ViscosityAdami`" begin
        nu = 7e-3
        viscosity = ViscosityAdami(; nu)
        legacy_viscosity = ViscosityAdami(; nu, epsilon=legacy_epsilon)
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

        dv_legacy = legacy_viscosity(zero(pos_diff), system_wcsph, system_wcsph,
                                     v, v, 1, 2, pos_diff, distance,
                                     sound_speed, m_a, m_b, rho_a, rho_b, v_a, v_b,
                                     grad_kernel)

        @test dv_legacy ≈ [-1.089560204803541e-5, 3.6318673493451364e-5]
        @test dv_legacy ≈ legacy_attenuation * dv
    end

    @testset "Shear-mode decay on a periodic lattice" begin
        # At y = 0, the analytic viscous acceleration of v = (cos(2πy), 0) is
        # (-4π²ν, 0). Sum one full interior kernel stencil with h = Δx and ρ = 1.
        dx = 1 / 64
        nu = 0.01
        kernel = SchoenbergQuinticSplineKernel{2}()

        function shear_acceleration(viscosity)
            dv = SVector(0.0, 0.0)
            for i in -3:3, j in -3:3
                offset = dx * SVector(i, j)
                r = norm(offset)
                grad = TrixiParticles.kernel_grad(kernel, offset, r, dx)
                delta_v = SVector(1 - cospi(2j * dx), 0.0)
                dv = TrixiParticles.add_dv_adami_viscosity(dv, dx, offset, r, grad,
                                                           dx^2, dx^2, 1.0, 1.0, delta_v,
                                                           nu, nu, viscosity.epsilon)
            end
            return dv
        end

        acceleration = shear_acceleration(ViscosityAdami(; nu))
        legacy_acceleration = shear_acceleration(ViscosityAdami(; nu,
                                                                epsilon=legacy_epsilon))
        expected = SVector(-4pi^2 * nu, 0.0)
        @test acceleration ≈ expected rtol=1e-3
        @test norm(legacy_acceleration - expected) > norm(acceleration - expected)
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

        @test isapprox(dv[1], -2.032835697804103e-5, atol=6e-15)
        @test isapprox(dv[2], 6.776118992680343e-5, atol=6e-15)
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

        @test isapprox(dv[1], -2.0328356978041036e-5, atol=6e-15)
        @test isapprox(dv[2], 6.776118992680346e-5, atol=6e-15)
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

        @test isapprox(dv[1], -1.0895602048035410e-5, atol=6e-15)
        @test isapprox(dv[2], 3.6318673493451364e-5, atol=6e-15)

        # ------------------------------------------------------------------
        # 2) Shear-thinning case: fixed (precomputed) values
        # ------------------------------------------------------------------
        parameters = (; nu0=3.5e-6, nu_inf=1.0e-6, lambda=3.313e-2, a=2.0, n=0.3)
        viscosity = ViscosityCarreauYasuda(; parameters...)
        legacy_viscosity = ViscosityCarreauYasuda(; parameters..., epsilon=legacy_epsilon)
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

        dv_legacy = legacy_viscosity(zero(pos_diff), system_wcsph, system_wcsph,
                                     v, v, 1, 2, pos_diff, distance,
                                     sound_speed, m_a, m_b, rho_a, rho_b, v_a, v_b,
                                     grad_kernel)

        @test dv_legacy ≈ [-5.3174381515989315e-9, 1.7724793838663105e-8]
        @test dv_legacy ≈ legacy_attenuation * dv
    end

    @testset verbose=true "Constructor Arguments" begin
        # The harmonic mean of the dynamic viscosities requires a positive `nu`.
        @test_throws ArgumentError("`nu` must be positive") ViscosityAdami(nu=0.0)
        @test_throws ArgumentError("`nu` must be positive") ViscosityAdamiSGS(nu=0.0)
    end
end
