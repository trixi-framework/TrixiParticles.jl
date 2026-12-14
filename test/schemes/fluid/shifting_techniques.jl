@testset verbose=true "Shifting Techniques" begin
    @trixi_testset "Sun shifting preserves uniform flow on a perturbed periodic lattice" begin
        TP = TrixiParticles
        n = 16
        dx = 1 / n
        ic = RectangularShape(dx, (n, n), (0.0, 0.0); density=1.0, velocity=(1.0, -0.5),
                              pressure=x -> sinpi(2*x[1]))
        ic.coordinates .+= 0.4dx .* (rand(Random.MersenneTwister(2026), 2, n^2) .- 0.5)
        box = PeriodicBox(min_corner=[0.0, 0.0], max_corner=[1.0, 1.0])
        function check_uniform_flow(system)
            semi = Semidiscretization(system; parallelization_backend=SerialBackend(),
                                      neighborhood_search=GridNeighborhoodSearch{2}(periodic_box=box))
            ode = semidiscretize(semi, (0.0, 1.0); reset_threads=false)
            v, u = ode.u0.x
            dv = similar(v)
            TP.kick!(dv, v, u, ode.p, 0.0)
            # A normalized mixed gradient can cancel the geometric shift even on a
            # perturbed lattice. Still check the uniform flow in that case.
            if !(system.correction isa MixedKernelGradientCorrection)
                @test norm(system.cache.delta_v) / n > 0.01 # particles actually shift
            end
            GC.@preserve dv v begin
                rhs = TP.wrap_v(dv, system, semi)
                @test maximum(abs, TP.current_density(rhs, system)) < 1e-12
                dp = if system isa EntropicallyDampedSPHSystem
                    # Save the rate before the next kick overwrites the wrapped RHS.
                    pressure_rate = collect(TP.current_pressure(rhs, system))
                    # Switch off the physical pressure force for the uniform-flow check.
                    fill!(TP.current_pressure(TP.wrap_v(v, system, semi), system), 0.0)
                    TP.kick!(dv, v, u, ode.p, 0.0)
                    pressure_rate
                end
                @test iszero(TP.current_velocity(rhs, system))
                return dp
            end
        end

        for correction in (nothing, GradientCorrection(), MixedKernelGradientCorrection())
            common = (; smoothing_kernel=WendlandC6Kernel{2}(), smoothing_length=2dx,
                      density_calculator=ContinuityDensity(),
                      shifting_technique=ConsistentShiftingSun2019(),
                      correction, pressure_acceleration=nothing)
            eos = StateEquationCole(sound_speed=10.0, reference_density=1.0, exponent=1)
            check_uniform_flow(WeaklyCompressibleSPHSystem(ic; common...,
                                                           state_equation=eos))
            undamped,
            damped = map((0.0, 0.5)) do alpha
                check_uniform_flow(EntropicallyDampedSPHSystem(ic; common...,
                                                               sound_speed=10.0,
                                                               alpha))
            end
            # Subtraction removes the identical Sun transport of the nonuniform pressure.
            @test maximum(abs, damped - undamped) > 1e-3
        end
    end

    @trixi_testset "Sun shifting preserves plug flow along a free-slip wall" begin
        n = 16
        dx = 1 / n
        kernel = WendlandC6Kernel{2}()
        h = 2dx
        box = PeriodicBox(min_corner=[0.0, 0.0], max_corner=[1.0, 1.0])
        eos = StateEquationCole(sound_speed=10.0, reference_density=1.0, exponent=1)
        fluid = RectangularShape(dx, (n, n ÷ 2), (0.0, 0.0); density=1.0,
                                 velocity=(1.0, 0.0))
        # Break lattice symmetry so the plug flow experiences a nonzero normal shift.
        fluid.coordinates[2, fluid.coordinates[2, :] .> 0.5 - dx] .+= 0.18dx
        system = WeaklyCompressibleSPHSystem(fluid; smoothing_kernel=kernel,
                                             smoothing_length=h,
                                             density_calculator=ContinuityDensity(),
                                             state_equation=eos,
                                             correction=MixedKernelGradientCorrection(),
                                             shifting_technique=ConsistentShiftingSun2019())
        ghost = RectangularShape(dx, (n, n ÷ 2), (0.0, 0.5); density=1.0)
        model = BoundaryModelDummyParticles(ghost.density, ghost.mass, PressureMirroring(),
                                            kernel, h; state_equation=eos)
        semi = Semidiscretization(system, WallBoundarySystem(ghost, model);
                                  parallelization_backend=SerialBackend(),
                                  neighborhood_search=GridNeighborhoodSearch{2}(periodic_box=box))
        ode = semidiscretize(semi, (0.0, 1.0); reset_threads=false)
        v, u = ode.u0.x
        dv = similar(v)
        TrixiParticles.kick!(dv, v, u, ode.p, 0.0)
        @test maximum(abs, system.cache.delta_v[2, :]) > 0.01
        GC.@preserve dv begin
            rhs = TrixiParticles.wrap_v(dv, system, semi)
            @test maximum(abs, TrixiParticles.current_density(rhs, system)) < 1e-12
            @test iszero(TrixiParticles.current_velocity(rhs, system))
        end
    end

    @trixi_testset "Continuity with transport-velocity compression only" begin
        dx = 0.1
        ic = RectangularShape(dx, (2, 1), (0.0, 0.0); density=1.0)
        shifting = ConsistentShiftingSun2019(second_continuity_equation_term=nothing)
        system = EntropicallyDampedSPHSystem(ic; smoothing_kernel=WendlandC2Kernel{2}(),
                                             smoothing_length=2dx, sound_speed=10.0,
                                             density_calculator=ContinuityDensity(),
                                             shifting_technique=shifting)
        system.cache.delta_v .= [0.25 -0.5; -0.5 0.25]
        v_diff = SVector(1.0, 2.0)
        @test TrixiParticles.continuity_equation_shifting_term(v_diff, shifting, system,
                                                               system,
                                                               1, 2, 1.0, 1.5) ==
              SVector(1.75, 1.25)
    end

    @trixi_testset "Sun velocity transport uses the no-slip ghost" begin
        TP = TrixiParticles
        dx = 0.1
        h = 2dx
        kernel = WendlandC2Kernel{2}()
        # An affine shear v_x = y across a stationary wall at y=0. The mirrored
        # fluid sample at -dx/2 has velocity -dx/2; the wall itself is at rest.
        fluid = InitialCondition(; coordinates=reshape([0.0, dx/2], 2, 1), density=1.0,
                                 velocity=(dx/2, 0.0), particle_spacing=dx)
        ghost = InitialCondition(; coordinates=reshape([0.0, -dx/2], 2, 1), density=1.0,
                                 particle_spacing=dx)
        viscosity = ViscosityAdami(nu=0.01)
        system = EntropicallyDampedSPHSystem(fluid; smoothing_kernel=kernel,
                                             smoothing_length=h,
                                             sound_speed=10.0, viscosity,
                                             density_calculator=ContinuityDensity(),
                                             shifting_technique=ConsistentShiftingSun2019())
        model = BoundaryModelDummyParticles(ghost.density, ghost.mass, PressureMirroring(),
                                            kernel, h; viscosity)
        wall = WallBoundarySystem(ghost, model)
        semi = Semidiscretization(system, wall; parallelization_backend=SerialBackend())
        ode = semidiscretize(semi, (0.0, 1.0); reset_threads=false)
        v, u = ode.u0.x
        TP.update_systems_and_nhs(v, u, semi, 0.0)
        GC.@preserve v u begin
            va, ua = TP.wrap_v(v, system, semi), TP.wrap_u(u, system, semi)
            vb, ub = TP.wrap_v(v, wall, semi), TP.wrap_u(u, wall, semi)
            function wall_rhs(w)
                system.cache.delta_v[:, 1] .= (0.0, w)
                return TP.interact!(zero(va), va, ua, vb, ub, system, wall, semi)
            end
            transport = wall_rhs(0.25) - wall_rhs(0.0)
            G = TP.kernel_grad(kernel, SVector(0.0, dx), dx, h)
            @test transport[1, 1] ≈ dx^2 * (-dx) * 0.25 * G[2]
        end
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
