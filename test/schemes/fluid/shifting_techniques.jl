@testset verbose=true "Shifting Techniques" begin
    @trixi_testset "Sun shifting transports density on a perturbed periodic lattice" begin
        TP = TrixiParticles
        n = 16
        dx = 1 / n
        ic = RectangularShape(dx, (n, n), (0.0, 0.0); density=1.0,
                              pressure=x -> sinpi(2*x[1]))
        ic.coordinates .+= 0.4dx .* (rand(Random.MersenneTwister(2026), 2, n^2) .- 0.5)
        box = PeriodicBox(min_corner=[0.0, 0.0], max_corner=[1.0, 1.0])
        for correction in (nothing, GradientCorrection(), MixedKernelGradientCorrection()),
            solver in (:edac, :wcsph)
            common = (; smoothing_kernel=WendlandC6Kernel{2}(), smoothing_length=2dx,
                      density_calculator=ContinuityDensity(),
                      shifting_technique=ConsistentShiftingSun2019(),
                      gradient_correction=correction, pressure_acceleration=nothing)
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
            GC.@preserve dv begin
                rhs = TP.wrap_v(dv, system, semi)
                @test maximum(abs, TP.current_density(rhs, system)) < 1e-12
                if solver == :edac
                    # Pressure diffusion is active even though uniform density is preserved.
                    @test maximum(abs, TP.current_pressure(rhs, system)) > 1e-3
                end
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

    @trixi_testset "Local strain speed on disconnected 3D clouds" begin
        # Both clouds have an irregular stencil and a nonzero geometric Sun shift.
        # Within a single system the rotation must not shift, but the shear must.
        dx = 0.1f0
        h = 2dx
        base = RectangularShape(dx, (5, 5, 5), (0.0f0, 0.0f0, 0.0f0); density=1.0f0).coordinates
        base .+= dx .* (rand(Random.MersenneTwister(21), Float32, size(base)) .- 0.5f0) / 4
        x = hcat(base, base .+ [1.0f0, 0.0f0, 0.0f0])
        rotate = Float32[0 0 -2; 0 0 0; 2 0 0]
        shear = Float32[0 0 -2; 0 0 0; 0 0 0]
        ic = InitialCondition(; coordinates=x, velocity=hcat(rotate * base, shear * base),
                              density=1.0f0, particle_spacing=dx)

        function shift(technique)
            eos = StateEquationCole(sound_speed=8.0f0, reference_density=1.0f0, exponent=1)
            fluid = WeaklyCompressibleSPHSystem(ic; state_equation=eos,
                                                smoothing_kernel=WendlandC6Kernel{3}(),
                                                smoothing_length=h,
                                                density_calculator=ContinuityDensity(),
                                                gradient_correction=GradientCorrection(),
                                                shifting_technique=technique)
            semi = Semidiscretization(fluid; parallelization_backend=SerialBackend())
            ode = semidiscretize(semi, (0.0f0, 0.01f0); reset_threads=false)
            v, u = ode.u0.x
            TrixiParticles.update_systems_and_nhs(v, u, ode.p.semi, 0.0f0)
            return only(ode.p.semi.systems).cache.delta_v
        end
        unit = shift(ConsistentShiftingSun2019(sound_speed_factor=0.125f0))
        measured = shift(ConsistentShiftingSun2019(strain_coefficient=3.6f0))
        n = size(base, 2)
        @test norm(unit[:, 1:n]) > 0.1f0
        @test norm(measured[:, 1:n]) < 1.0f-5 * norm(unit[:, 1:n])
        @test measured[:, (n + 1):end] ≈ (3.6f0 * dx * 2) .* unit[:, (n + 1):end]

        # In the shear cloud v_x = -2z: d|r|/dt = -2 r_x r_z / |r|.
        # Independently enumerate the actual supported pairs (no SPH gradient).
        automatic = ConsistentShiftingSun2019(strain_coefficient=:auto)
        pair_shift = shift(automatic)
        @test eltype(pair_shift) == Float32
        @test norm(pair_shift[:, 1:n]) < 1.0f-5 * norm(unit[:, 1:n])
        speeds = map(eachcol(base)) do xa
            maximum(eachcol(base)) do xb
                d = xa - xb
                r = norm(d)
                0 < r < 2h ? abs(2 * d[1] * d[3]) / r : 0.0f0
            end
        end
        @test pair_shift[:, (n + 1):end] ≈ unit[:, (n + 1):end] .* transpose(speeds)
        ic.velocity .+= Float32[2, -1, 0.5]
        @test shift(automatic) ≈ pair_shift
    end

    @testset "Constructors" begin
        @test_nowarn TransportVelocityAdami(background_pressure=1.0)
        @test_nowarn ParticleShiftingTechniqueSun2017()
        pst = @test_nowarn ParticleShiftingTechniqueSun2017(v_max_factor=1.2)
        @test pst.v_factor == 1.2
        @test_nowarn ConsistentShiftingSun2019()
        pst = @test_nowarn ConsistentShiftingSun2019(sound_speed_factor=0.2)
        @test pst.v_factor == 0.2
        for ctor in (ParticleShiftingTechnique, ParticleShiftingTechniqueSun2017,
             ConsistentShiftingSun2019)
            @test ctor(strain_coefficient=3.6f0).v_factor === 3.6f0
            @test_nowarn ctor(strain_coefficient=:auto)
            @test_throws ArgumentError ctor(strain_coefficient=:auto, v_max_factor=1)
            @test_throws ArgumentError ctor(strain_coefficient=:auto, sound_speed_factor=1)
            @test_throws ArgumentError ctor(strain_coefficient=1, v_max_factor=1)
            @test_throws ArgumentError ctor(strain_coefficient=1, sound_speed_factor=0.1)
            for invalid in (0.0, -1.0, Inf, NaN, :unknown)
                @test_throws ArgumentError ctor(strain_coefficient=invalid)
            end
        end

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
