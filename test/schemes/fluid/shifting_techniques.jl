@testset verbose=true "Shifting Techniques" begin
    @trixi_testset "Sun shifting preserves uniform flow on a perturbed periodic lattice" begin
        TP = TrixiParticles
        n = 16
        dx = 1 / n
        ic = RectangularShape(dx, (n, n), (0.0, 0.0); density=1.0, velocity=(1.0, -0.5),
                              pressure=x -> sinpi(2*x[1]))
        ic.coordinates .+= 0.4dx .* (rand(Random.MersenneTwister(2026), 2, n^2) .- 0.5)
        box = PeriodicBox(min_corner=[0.0, 0.0], max_corner=[1.0, 1.0])
        for correction in (nothing, GradientCorrection(), MixedKernelGradientCorrection()),
            solver in (:edac, :wcsph)
            common = (; smoothing_kernel=WendlandC6Kernel{2}(), smoothing_length=2dx,
                      density_calculator=ContinuityDensity(),
                      shifting_technique=ConsistentShiftingSun2019(),
                      correction, pressure_acceleration=nothing)
            system = if solver == :edac
                EntropicallyDampedSPHSystem(ic; common..., sound_speed=10.0)
            else
                eos = StateEquationCole(sound_speed=10.0, reference_density=1.0, exponent=1)
                WeaklyCompressibleSPHSystem(ic; common..., state_equation=eos)
            end
            semi = Semidiscretization(system; parallelization_backend=SerialBackend(),
                                      neighborhood_search=GridNeighborhoodSearch{2}(periodic_box=box))
            ode = semidiscretize(semi, (0.0, 1.0); reset_threads=false)
            v, u = ode.u0.x
            dv = similar(v)
            TP.kick!(dv, v, u, ode.p, 0.0)
            # A normalized mixed gradient on main can cancel the geometric shift.
            if !(correction isa MixedKernelGradientCorrection)
                @test norm(system.cache.delta_v) / n > 0.01 # particles actually shift
            end
            GC.@preserve dv v begin
                rhs = TP.wrap_v(dv, system, semi)
                @test maximum(abs, TP.current_density(rhs, system)) < 1e-12
                if solver == :edac
                    # Pressure diffusion is active even though uniform density is preserved.
                    @test maximum(abs, TP.current_pressure(rhs, system)) > 1e-3

                    # Switch off the physical pressure force for the uniform-flow check.
                    fill!(TP.current_pressure(TP.wrap_v(v, system, semi), system), 0.0)
                    TP.kick!(dv, v, u, ode.p, 0.0)
                end
                @test iszero(TP.current_velocity(rhs, system))
            end
        end

        # A constant shift advects a linear density profile at δv⋅∇ρ. Use a
        # centered two-neighbor stencil with exact derivative weights ±1/(2dx).
        rho_a = 1.25
        slope = 0.5
        shift = SVector(0.3, -0.2)
        transport = sum((-1, 1)) do side
            rho_b = rho_a + side * dx * slope
            pair = TP.second_continuity_equation_term(zero(shift),
                                                      ContinuityEquationTermSun2019(),
                                                      shift, shift, rho_a, rho_b)
            rho_a * pair[1] * side / (2dx)
        end
        @test transport ≈ shift[1] * slope
    end

    @testset "Constructors" begin
        @test_nowarn TransportVelocityAdami(background_pressure=1.0)
        @test_nowarn ParticleShiftingTechniqueSun2017()
        pst = @test_nowarn ParticleShiftingTechniqueSun2017(v_max_factor=1.2)
        @test pst.v_factor == 1.2
        @test_nowarn ConsistentShiftingSun2019()
        pst = @test_nowarn ConsistentShiftingSun2019(sound_speed_factor=0.2)
        @test pst.v_factor == 0.2

        # Can't use both `v_max_factor` and `sound_speed_factor`
        @test_throws ArgumentError ParticleShiftingTechnique(v_max_factor=1.0,
                                                             sound_speed_factor=0.5)
        # At least one of `v_max_factor` and `sound_speed_factor` must be positive
        @test_throws ArgumentError ParticleShiftingTechnique(v_max_factor=0.0,
                                                             sound_speed_factor=0.0)
        # Can't update every stage if not integrating shifting velocity
        @test_throws ArgumentError ParticleShiftingTechnique(integrate_shifting_velocity=false,
                                                             update_everystage=true)
        # Can't modify continuity equation if not integrating shifting velocity
        @test_throws ArgumentError ParticleShiftingTechnique(integrate_shifting_velocity=false,
                                                             modify_continuity_equation=true)
        # Can't modify momentum equation if not integrating shifting velocity
        @test_throws ArgumentError ParticleShiftingTechnique(integrate_shifting_velocity=false,
                                                             momentum_equation_term=MomentumEquationTermSun2019())
        # Can't use second continuity equation term if not modifying continuity equation
        @test_throws ArgumentError ParticleShiftingTechnique(integrate_shifting_velocity=true,
                                                             modify_continuity_equation=false,
                                                             second_continuity_equation_term=ContinuityEquationTermSun2019())
    end
end
