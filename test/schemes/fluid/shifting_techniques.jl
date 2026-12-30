struct ShiftingTestIntegrator{T, P, U}
    dt :: T
    t  :: T
    p  :: P
    u  :: U
end

TrixiParticles.derivative_discontinuity!(::ShiftingTestIntegrator, ::Bool) = nothing

@testset verbose=true "Shifting Techniques" begin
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
        # Can't correct properties if integrating shifting velocity
        @test_throws ArgumentError ParticleShiftingTechnique(correct_properties=true)
        @test_throws ArgumentError ConsistentShiftingSun2019(correct_properties=true)
        @test_nowarn ParticleShiftingTechniqueSun2017(correct_properties=true)
    end

    @testset verbose=true "Property Correction" begin
        particle_spacing = 0.1
        smoothing_kernel = WendlandC2Kernel{2}()
        smoothing_length = 1.5 * particle_spacing
        state_equation = StateEquationCole(; sound_speed=10.0, reference_density=1000.0,
                                           exponent=1)
        dt = 0.01

        function create_fluid(velocity, shifting_technique; edac=false,
                              density_calculator=ContinuityDensity(),
                              spacing=particle_spacing, size=(15, 15),
                              origin=(0, 0), buffer_size=nothing)
            T = typeof(spacing)
            density = T(1000)
            fluid = RectangularShape(spacing, size, T.(origin);
                                     coordinates_eltype=T, density, velocity)
            h = T(1.5) * spacing
            if edac
                return EntropicallyDampedSPHSystem(fluid; smoothing_kernel,
                                                   smoothing_length=h, sound_speed=T(10),
                                                   density_calculator,
                                                   average_pressure_reduction=false,
                                                   shifting_technique)
            end

            eos = StateEquationCole(; sound_speed=T(10), reference_density=density,
                                    exponent=1)
            return WeaklyCompressibleSPHSystem(fluid; smoothing_kernel, smoothing_length=h,
                                               density_calculator, state_equation=eos,
                                               shifting_technique, buffer_size)
        end

        function state(system, v_ode, u_ode, semi)
            # `wrap_v` and `wrap_u` return unsafe pointer arrays.
            GC.@preserve v_ode u_ode begin
                v = copy(TrixiParticles.wrap_v(v_ode, system, semi))
                u = copy(TrixiParticles.wrap_u(u_ode, system, semi))
            end
            return v, u
        end

        function apply_shifting(system, systems...; delta_v=nothing)
            semi = Semidiscretization(system, systems...)
            ode = semidiscretize(semi, (0.0, 1.0))
            v_ode, u_ode = ode.u0.x
            v0, u0 = state(system, v_ode, u_ode, semi)
            step = eltype(system)(dt)

            if isnothing(delta_v)
                integrator = ShiftingTestIntegrator(step, zero(step), (; semi), ode.u0)
                TrixiParticles.UpdateCallback(1)(integrator)
            else
                TrixiParticles.update_systems_and_nhs(v_ode, u_ode, semi, zero(step))
                system.cache.delta_v .= delta_v
                shifting = system.shifting_technique
                TrixiParticles.cache_property_correction!(v_ode, u_ode, shifting, system,
                                                          semi)
                TrixiParticles.apply_property_correction!(v_ode, shifting, system, semi,
                                                          step)
                TrixiParticles.apply_particle_shifting!(u_ode, shifting, system, semi, step)
            end

            v, u = state(system, v_ode, u_ode, semi)
            return v0, u0, v, u
        end

        pst = ParticleShiftingTechniqueSun2017(correct_properties=true)
        gradient = [1.0 2.0; -3.0 -1.0]
        velocity(x) = gradient * x
        delta_v = [0.3, -0.2]

        # Particles with full kernel support
        is_inside(x) = all(coord -> 0.3 < coord < 1.2, x)

        density_calculators = (ContinuityDensity(), SummationDensity())
        # Verify that for a uniform shift on a linear velocity field, interior particles
        # with full kernel support recover the exact first-order Taylor velocity change
        # `dt * gradient * delta_v` (for WCSPH and EDAC, with both density calculators),
        # while density/pressure rows remain unchanged.
        @testset "Linear Velocity Field, EDAC: $edac" for edac in (false, true)
            @testset "$density_calculator" for density_calculator in density_calculators
                system = create_fluid(velocity, pst; edac, density_calculator)
                v0, u0, v, u = apply_shifting(system; delta_v)
                inside = findall(is_inside, eachcol(u0))
                @test length(inside) == 81

                # The corrected velocity is the velocity field at the shifted positions
                change = v[1:2, inside] - v0[1:2, inside]
                expected = dt * gradient * delta_v
                @test all(dv -> isapprox(dv, expected; rtol=0.02), eachcol(change))

                # All other properties are unchanged
                @test v[3:end, :] == v0[3:end, :]
            end
        end

        # Run `UpdateCallback` with a computed shifting velocity on a finite fluid patch:
        # check the corner particle's velocity correction against the discrete reference
        # value, confirm positions shift by `dt * delta_v`, and verify `correct_properties=false`
        # produces the same positions with unchanged velocities and no correction cache.
        @testset "Computed Shifting Velocity" begin
            # The shifting velocity is nonzero at the surface of the fluid
            system = create_fluid(velocity, pst)
            v0, u0, v, u = apply_shifting(system)
            corner = findfirst(x -> all(<(0.1), x), eachcol(u0))
            # Discrete Wendland C2 sum over the corner particle's truncated support.
            @test v[1:2, corner] - v0[1:2, corner] ≈ [-0.08290638449, 0.11054184599]
            @test v[3:end, :] == v0[3:end, :]
            @test u ≈ u0 + dt * system.cache.delta_v

            # Without the correction, the positions are the same, but the velocity is kept
            system = create_fluid(velocity, ParticleShiftingTechniqueSun2017())
            v0_, u0_, v_, u_ = apply_shifting(system)
            @test !haskey(system.cache, :velocity_correction)
            @test v_ == v0_
            @test u_ == u
        end

        # When two interacting fluids have different `correct_properties` settings,
        # caching all shifts and corrections before mutating any state makes the result
        # independent of system order in `Semidiscretization`.
        @testset "Mixed-fluid callback system order" begin
            function shifted_states(reverse_order)
                a = create_fluid((1.0, 0.0), ParticleShiftingTechniqueSun2017();
                                 size=(6, 6))
                b = create_fluid((2.0, 0.0), pst; size=(6, 6), origin=(0.6, 0.0))
                systems = reverse_order ? (b, a) : (a, b)
                semi = Semidiscretization(systems...)
                ode = semidiscretize(semi, (0.0, 1.0))
                v_ode, u_ode = ode.u0.x
                initial = map(system -> state(system, v_ode, u_ode, semi), (a, b))

                integrator = ShiftingTestIntegrator(dt, 0.0, (; semi), ode.u0)
                TrixiParticles.UpdateCallback(1)(integrator)

                return initial, map(system -> state(system, v_ode, u_ode, semi), (a, b))
            end

            initial, forward = shifted_states(false)
            _, backward = shifted_states(true)

            for ((v0, u0), (v, u), (v_reverse, u_reverse)) in
                zip(initial, forward, backward)
                @test maximum(abs, u - u0) > 1e-3
                @test isapprox(u, u_reverse; rtol=0, atol=1e-12)
                @test isapprox(v, v_reverse; rtol=0, atol=1e-12)
            end
            @test forward[1][1] == initial[1][1]
            @test maximum(abs, forward[2][1] - initial[2][1]) > 1e-3
        end

        # Verify `Float32` precision is preserved across state arrays and
        # `velocity_correction` while recovering the linear-field velocity correction.
        @testset "Float32" begin
            system = create_fluid(x -> Float32.(velocity(x)), pst; spacing=0.1f0)
            v0, u0, v, u = apply_shifting(system; delta_v=Float32.(delta_v))
            @test eltype(v) == eltype(u) == eltype(system.cache.velocity_correction) ==
                  Float32
            inside = findall(is_inside, eachcol(u0))
            expected = dt * gradient * delta_v
            @test all(dv -> isapprox(dv, expected; rtol=0.02),
                      eachcol(v[1:2, inside] - v0[1:2, inside]))
        end

        # Test how wall boundaries and structures (`WallBoundarySystem`,
        # `TotalLagrangianSPHSystem`, `RigidBodySystem`) affect the velocity correction
        # under free-slip and no-slip boundary models.
        @testset "Walls and structures" begin
            wall_speed = 0.7
            shear(x) = (wall_speed + x[2], 0.0)
            shift = [0.0, -0.3]
            viscosity = ViscosityAdami(nu=0.01)

            function make_boundary(kind, viscosity;
                                   density_calculator=AdamiPressureExtrapolation())
                wall = RectangularShape(particle_spacing, (15, 4), (0.0, -0.4);
                                        density=1000.0, velocity=(wall_speed, 0.0))
                if isnothing(density_calculator)
                    model = BoundaryModelMonaghanKajtar(10.0, 1.0, particle_spacing,
                                                        wall.mass;
                                                        viscosity)
                else
                    model = BoundaryModelDummyParticles(wall.density, wall.mass,
                                                        density_calculator,
                                                        smoothing_kernel, smoothing_length;
                                                        state_equation, viscosity)
                end
                if kind === WallBoundarySystem
                    motion = PrescribedMotion((x, t) -> x + SVector(wall_speed * t, 0.0),
                                              Returns(true))
                    return WallBoundarySystem(wall, model; prescribed_motion=motion)
                elseif kind === TotalLagrangianSPHSystem
                    return TotalLagrangianSPHSystem(wall; boundary_model=model,
                                                    smoothing_kernel, smoothing_length,
                                                    young_modulus=1e5, poisson_ratio=0.25)
                end
                return RigidBodySystem(wall; boundary_model=model)
            end

            # Free-slip walls and structures contribute to the shifting displacement,
            # but do not alter fluid velocities.
            @testset "Free slip on $kind" for kind in (WallBoundarySystem,
                                               TotalLagrangianSPHSystem,
                                               RigidBodySystem)
                boundary = make_boundary(kind, nothing)
                system = create_fluid((1.0, 0.0), pst)
                v0, u0, v, u = apply_shifting(system, boundary)
                @test v == v0

                fluid_only = create_fluid((1.0, 0.0), pst)
                _, _, _, u_fluid_only = apply_shifting(fluid_only)
                first_row = findall(y -> y < 0.1, u0[2, :])
                @test maximum(abs, u[2, first_row] - u_fluid_only[2, first_row]) > 1e-3
            end

            ghost_models = ((WallBoundarySystem, AdamiPressureExtrapolation()),
                            (WallBoundarySystem, BernoulliPressureExtrapolation()),
                            (WallBoundarySystem, PressureMirroring()),
                            (TotalLagrangianSPHSystem, AdamiPressureExtrapolation()),
                            (RigidBodySystem, AdamiPressureExtrapolation()))
            # Moving no-slip walls and structures with ghost-velocity extrapolation
            # recover the linear shear gradient near the boundary.
            @testset "No-slip shear at $kind with $(nameof(typeof(density_calculator)))" for (kind,
                                                                                              density_calculator) in
                                                                                             ghost_models

                boundary = make_boundary(kind, viscosity; density_calculator)
                v0, u0, v,
                _ = apply_shifting(create_fluid(shear, pst), boundary;
                                   delta_v=shift)
                middle = findall(x -> 0.5 < x[1] < 1.0 && x[2] < 0.1, eachcol(u0))
                @test length(middle) == 5
                # The extrapolated velocity recovers the shear within SPH discretization error.
                @test all(dv -> isapprox(dv, dt * shift[2]; rtol=0.1),
                          v[1, middle] - v0[1, middle])
                @test all(iszero, v[2, :])
            end

            fallback_models = (("Monaghan–Kajtar", nothing),
                               ("PressureZeroing", PressureZeroing()))
            # No-slip models without ghost-velocity extrapolation
            # (`BoundaryModelMonaghanKajtar`, `PressureZeroing`) fall back to the
            # physical wall velocity.
            @testset "$model physical wall velocity" for (model, density_calculator) in
                                                         fallback_models

                boundary = make_boundary(WallBoundarySystem, viscosity; density_calculator)
                v0, u0, v,
                u = apply_shifting(create_fluid(shear, pst), boundary; delta_v=shift)
                middle = findall(x -> 0.5 < x[1] < 1.0 && x[2] < 0.1, eachcol(u0))
                @test length(middle) == 5
                # The discrete gradient with physical wall velocities is 0.7093 here.
                @test all(dv -> isapprox(dv, 0.7093 * dt * shift[2]; rtol=0.01),
                          v[1, middle] - v0[1, middle])
            end
        end

        # Verify open-boundary particles contribute their physical velocities to the fluid
        # velocity gradient, recovering the linear inflow velocity correction near the inflow face.
        @testset "Open boundary neighbors" begin
            profile(x) = (1.0 + x[1], 0.0)
            system = create_fluid(profile, pst; buffer_size=0)
            initial_condition = RectangularShape(particle_spacing, (4, 15), (-0.4, 0.0);
                                                 density=1000.0, velocity=profile)
            zone = BoundaryZone(; boundary_face=([0.0, 0.0], [0.0, 1.5]),
                                face_normal=(1.0, 0.0), open_boundary_layers=4,
                                density=1000.0, particle_spacing, initial_condition,
                                boundary_type=InFlow())
            boundary = OpenBoundarySystem(zone; fluid_system=system, buffer_size=0,
                                          boundary_model=BoundaryModelDynamicalPressureZhang(),
                                          shifting_technique=nothing)
            v0, u0, v, u = apply_shifting(system, boundary; delta_v=[-0.3, 0.0])
            middle = findall(x -> 0.0 < x[1] < 0.1 && 0.5 < x[2] < 1.0, eachcol(u0))
            @test length(middle) == 5
            @test all(dv -> isapprox(dv, -0.3 * dt; rtol=0.02),
                      v[1, middle] - v0[1, middle])
        end
    end
end
