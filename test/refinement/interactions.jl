@testset verbose=true "Variable Smoothing Length Interactions" begin
    smoothing_kernel = WendlandC2Kernel{2}()
    state_equation = StateEquationCole(; sound_speed=10.0, reference_density=1000.0,
                                       exponent=7)
    refinement = TrixiParticles.ParticleRefinement(; spacing_ratio=0.5, min_spacing=0.05,
                                                   max_spacing=0.1,
                                                   reference_density=1000.0)

    # Evaluate the right-hand side for the given systems
    function rhs(systems...)
        semi = Semidiscretization(systems...; parallelization_backend=SerialBackend())
        ode = semidiscretize(semi, (0.0, 0.1))
        v_ode, u_ode = ode.u0.x
        dv_ode = zero(v_ode)
        TrixiParticles.kick!(dv_ode, v_ode, u_ode, ode.p, 0.0)

        return parent(dv_ode), ode.p.semi
    end

    @testset verbose=true "Uniform Smoothing Length Matches Constant Smoothing Length" begin
        particle_spacing = 0.1
        smoothing_length = 1.2 * particle_spacing
        tank = RectangularTank(particle_spacing, (0.5, 0.5), (1.0, 1.0), 1000.0;
                               n_layers=3)

        # Use a non-trivial state, so that all terms contribute
        n_fluid = nparticles(tank.fluid)
        fluid = deepcopy(tank.fluid)
        fluid.velocity .= [sin(i + j) for i in 1:2, j in 1:n_fluid]
        fluid.density .+= [10 * cos(i) for i in 1:n_fluid]

        boundary_density_calculators = (ContinuityDensity(), SummationDensity(),
                                        AdamiPressureExtrapolation(),
                                        AdamiPressureExtrapolation(allow_loop_flipping=false))

        @testset "$(nameof(typeof(boundary_density_calculator)))" for boundary_density_calculator in
                                                                      boundary_density_calculators

            function dv(particle_refinement)
                viscosity = ViscosityAdami(nu=1e-3)
                fluid_system = WeaklyCompressibleSPHSystem(fluid; smoothing_kernel,
                                                           smoothing_length, viscosity,
                                                           density_calculator=ContinuityDensity(),
                                                           state_equation,
                                                           density_diffusion=DensityDiffusionMolteniColagrossi(delta=0.1),
                                                           particle_refinement)

                boundary_model = BoundaryModelDummyParticles(tank.boundary.density,
                                                             tank.boundary.mass,
                                                             boundary_density_calculator,
                                                             smoothing_kernel,
                                                             smoothing_length;
                                                             state_equation,
                                                             viscosity)
                boundary_system = WallBoundarySystem(tank.boundary, boundary_model)

                return first(rhs(fluid_system, boundary_system))
            end

            dv_constant = dv(nothing)
            dv_uniform = dv(refinement)

            @test any(!iszero, dv_constant)
            @test isapprox(dv_uniform, dv_constant, rtol=1e-12)
        end
    end

    @testset verbose=true "Fluid-Fluid Pair" begin
        # The neighborhood search radius is 2 * 1.2 * 0.1 = 0.24
        coordinates = [0.0 0.15
                       0.0 0.0]
        mass = [1.0, 0.5]
        pos_diff = SVector(-0.15, 0.0)
        distance = 0.15

        # Returns `dv` and the system after one evaluation of the right-hand side
        function pair_rhs(h_a, h_b; density=[1100.0, 1100.0], velocity=zeros(2, 2),
                          density_calculator=ContinuityDensity(), viscosity=nothing,
                          density_diffusion=nothing)
            initial_condition = InitialCondition(; coordinates, mass, density, velocity,
                                                 particle_spacing=0.1)
            fluid_system = WeaklyCompressibleSPHSystem(initial_condition; smoothing_kernel,
                                                       smoothing_length=0.12,
                                                       density_calculator, state_equation,
                                                       viscosity, density_diffusion,
                                                       particle_refinement=refinement)
            semi = Semidiscretization(fluid_system;
                                      parallelization_backend=SerialBackend())
            ode = semidiscretize(semi, (0.0, 0.1))
            system = ode.p.semi.systems[1]
            TrixiParticles.set_particle_smoothing_length!(system, 1, h_a)
            TrixiParticles.set_particle_smoothing_length!(system, 2, h_b)

            v_ode, u_ode = ode.u0.x
            dv_ode = zero(v_ode)
            TrixiParticles.kick!(dv_ode, v_ode, u_ode, ode.p, 0.0)

            return TrixiParticles.wrap_v(dv_ode, system, ode.p.semi), system
        end

        pair_dv(h_a, h_b; kwargs...) = first(pair_rhs(h_a, h_b; kwargs...))

        # Antisymmetric pair force: `m_a * dv_a == -m_b * dv_b`
        momentum_is_antisymmetric(dv) = isapprox(mass[1] * dv[1:2, 1],
                                                 -mass[2] * dv[1:2, 2], rtol=1e-12)

        grad_kernel(h) = TrixiParticles.kernel_grad(smoothing_kernel, pos_diff, distance, h)

        @testset "Different Smoothing Lengths Are Antisymmetric" begin
            dv = pair_dv(0.1, 0.12)

            @test !iszero(dv[1, 1])
            @test momentum_is_antisymmetric(dv)
        end

        @testset "Inside the Larger Compact Support Only" begin
            # The distance of 0.15 is outside of the compact support of the first particle,
            # so only half of the averaged gradient remains
            dv = pair_dv(0.06, 0.12)

            # With equal densities, the pressure acceleration is `-m_b * p / rho^2 * grad`
            p = state_equation(1100.0)
            expected = -mass[2] * p / 1100.0^2 * grad_kernel(0.12)

            @test isapprox(dv[1:2, 1], expected, rtol=1e-12)
            @test momentum_is_antisymmetric(dv)
        end

        @testset "Outside of Both Compact Supports" begin
            # The neighborhood search returns this pair, but its kernel gradients are zero
            @test iszero(pair_dv(0.06, 0.06))
        end

        @testset verbose=true "Different Densities and Velocities" begin
            density = [1100.0, 1050.0]
            velocity = [1.0 -0.5
                        0.0 0.3]
            v_diff = velocity[:, 1] - velocity[:, 2]
            volume = mass ./ density

            # Averaged gradient of the first particle
            grad_kernel_pair = (grad_kernel(0.1) + grad_kernel(0.12)) / 2

            @testset "Continuity Equation" begin
                dv = pair_dv(0.1, 0.12; density, velocity)
                expected = density[1] / density[2] * mass[2] * dot(v_diff, grad_kernel_pair)

                @test isapprox(dv[end, 1], expected, rtol=1e-12)
                @test momentum_is_antisymmetric(dv)
            end

            @testset "$(nameof(typeof(viscosity)))" for viscosity in
                                                        (ViscosityAdami(nu=1e-2),
                                                         ArtificialViscosityMonaghan(alpha=0.1))
                dv_viscous = pair_dv(0.1, 0.12; density, velocity, viscosity)
                dv_inviscid = pair_dv(0.1, 0.12; density, velocity)

                @test !isapprox(dv_viscous[1:2, 1], dv_inviscid[1:2, 1])
                @test momentum_is_antisymmetric(dv_viscous)
            end

            @testset "Density Diffusion" begin
                density_diffusion = DensityDiffusionMolteniColagrossi(delta=0.1)
                dv_diffusion = pair_dv(0.1, 0.12; density, velocity, density_diffusion)
                dv_plain = pair_dv(0.1, 0.12; density, velocity)

                # The diffusive mass flux between both particles is antisymmetric
                drho = dv_diffusion[end, :] - dv_plain[end, :]

                @test !iszero(drho[1])
                @test isapprox(volume[1] * drho[1], -volume[2] * drho[2], rtol=1e-12)
            end

            @testset "Summation Density" begin
                _,
                system = pair_rhs(0.1, 0.12; density,
                                  density_calculator=SummationDensity())

                # Each particle sums with its own smoothing length
                W(r, h) = TrixiParticles.kernel(smoothing_kernel, r, h)
                expected = [mass[1] * W(0, 0.1) + mass[2] * W(distance, 0.1),
                    mass[2] * W(0, 0.12) + mass[1] * W(distance, 0.12)]

                @test isapprox(system.cache.density, expected, rtol=1e-12)
            end
        end

        @testset "Each Pressure Uses the Kernel Gradient of Its Own Particle" begin
            # Different densities give different pressures
            rho_a, rho_b = 1100.0, 1050.0
            dv = pair_dv(0.1, 0.12; density=[rho_a, rho_b])

            p_a, p_b = state_equation(rho_a), state_equation(rho_b)

            # `pressure_acceleration_continuity_density` with `p_a ∇W(h_a) + p_b ∇W(h_b)`
            expected = -mass[2] / (rho_a * rho_b) *
                       (p_a * grad_kernel(0.1) + p_b * grad_kernel(0.12))
            averaged = -mass[2] * (p_a + p_b) / (rho_a * rho_b) *
                       (grad_kernel(0.1) + grad_kernel(0.12)) / 2

            @test !isapprox(expected[1], averaged[1])
            @test isapprox(dv[1:2, 1], expected, rtol=1e-12)
            @test momentum_is_antisymmetric(dv)
        end
    end

    @testset "Formulation Without Two Gradients Is Rejected" begin
        tank = RectangularTank(0.1, (0.5, 0.5), (1.0, 1.0), 1000.0; n_layers=3)
        error_str = "when using particle refinement, the passed pressure " *
                    "acceleration formulation must provide a version with the " *
                    "arguments `m_a, m_b, rho_a, rho_b, p_a, p_b, W_a, W_b`"

        @test_throws ArgumentError(error_str) WeaklyCompressibleSPHSystem(tank.fluid;
                                                                          smoothing_kernel,
                                                                          smoothing_length=0.12,
                                                                          density_calculator=ContinuityDensity(),
                                                                          state_equation,
                                                                          pressure_acceleration=tensile_instability_control,
                                                                          particle_refinement=refinement)
    end

    @testset verbose=true "Refined Fluid Next to Unrefined Fluid" begin
        fluid_a = InitialCondition(; coordinates=[0.0; 0.0;;], mass=[1.0],
                                   density=[1100.0], particle_spacing=0.1)
        fluid_b = InitialCondition(; coordinates=[0.15; 0.0;;], mass=[0.5],
                                   density=[1100.0], particle_spacing=0.1)
        refined = WeaklyCompressibleSPHSystem(fluid_a; smoothing_kernel,
                                              smoothing_length=0.12,
                                              density_calculator=ContinuityDensity(),
                                              state_equation,
                                              particle_refinement=refinement)
        unrefined = WeaklyCompressibleSPHSystem(fluid_b; smoothing_kernel,
                                                smoothing_length=0.12,
                                                density_calculator=ContinuityDensity(),
                                                state_equation)

        semi = Semidiscretization(refined, unrefined;
                                  parallelization_backend=SerialBackend())
        ode = semidiscretize(semi, (0.0, 0.1))
        refined, unrefined = ode.p.semi.systems
        TrixiParticles.set_particle_smoothing_length!(refined, 1, 0.1)

        v_ode, u_ode = ode.u0.x
        dv_ode = zero(v_ode)
        TrixiParticles.kick!(dv_ode, v_ode, u_ode, ode.p, 0.0)
        dv_a = TrixiParticles.wrap_v(dv_ode, refined, ode.p.semi)
        dv_b = TrixiParticles.wrap_v(dv_ode, unrefined, ode.p.semi)

        # A pair with one refined fluid uses the smoothing lengths of both particles
        grad_kernel = (TrixiParticles.kernel_grad(smoothing_kernel, SVector(-0.15, 0.0),
                                                  0.15, 0.1) +
                       TrixiParticles.kernel_grad(smoothing_kernel, SVector(-0.15, 0.0),
                                                  0.15, 0.12)) / 2
        p = state_equation(1100.0)
        expected = -0.5 * p / 1100.0^2 * 2 * grad_kernel

        @test isapprox(dv_a[1:2, 1], expected, rtol=1e-12)
        @test isapprox(1.0 * dv_a[1:2, 1], -0.5 * dv_b[1:2, 1], rtol=1e-12)
    end

    @testset verbose=true "Pair In Support" begin
        particle = InitialCondition(; coordinates=[0.0; 0.0;;], mass=[1.0],
                                    density=[1000.0], particle_spacing=0.1)

        function fluid_system(h; particle_refinement=refinement)
            system = WeaklyCompressibleSPHSystem(particle; smoothing_kernel,
                                                 smoothing_length=0.12,
                                                 density_calculator=ContinuityDensity(),
                                                 state_equation, particle_refinement)
            TrixiParticles.set_particle_smoothing_length!(system, 1, h)

            return system
        end

        in_support(system, neighbor_system,
                   distance) = TrixiParticles.pair_in_support(system,
                                                              neighbor_system,
                                                              1, 1,
                                                              distance)

        @testset "Fluid" begin
            # Compact support `2h` of the larger smoothing length
            @test in_support(fluid_system(0.06), fluid_system(0.12), 0.24)
            @test !in_support(fluid_system(0.06), fluid_system(0.12), 0.25)
            @test !in_support(fluid_system(0.06), fluid_system(0.06), 0.15)

            # Without variable smoothing lengths, all pairs of the neighborhood search
            constant_system = fluid_system(0.12; particle_refinement=nothing)
            @test in_support(constant_system, constant_system, 1.0)
        end

        @testset "TLSPH" begin
            # The pair uses the smoothing length 0.12 of the boundary model,
            # not the smoothing length 0.2 of the solid mechanics
            structure = RectangularShape(0.1, (3, 3), (-0.2, -0.1); density=1000.0)
            boundary_model = BoundaryModelDummyParticles(structure.density, structure.mass,
                                                         AdamiPressureExtrapolation(),
                                                         smoothing_kernel, 0.12;
                                                         state_equation)
            structure_system = TotalLagrangianSPHSystem(structure; smoothing_kernel,
                                                        smoothing_length=0.2,
                                                        young_modulus=1e4,
                                                        poisson_ratio=0.3,
                                                        boundary_model)

            @test TrixiParticles.pair_smoothing_lengths(fluid_system(0.06),
                                                        structure_system, 1, 1) ==
                  (0.06, 0.12)
            @test in_support(fluid_system(0.06), structure_system, 0.24)
            @test !in_support(fluid_system(0.06), structure_system, 0.3)
        end

        @testset "TLSPH With Monaghan-Kajtar Model" begin
            # Both `pair_smoothing_length` methods for TLSPH match this system. The method
            # for Monaghan-Kajtar models must be chosen without ambiguity, since this model
            # has no smoothing length. The pair uses the fluid's.
            structure = RectangularShape(0.1, (3, 3), (-0.2, -0.1); density=1000.0)
            boundary_model = BoundaryModelMonaghanKajtar(10.0, 1.0, 0.1, structure.mass)
            structure_system = TotalLagrangianSPHSystem(structure; smoothing_kernel,
                                                        smoothing_length=0.2,
                                                        young_modulus=1e4,
                                                        poisson_ratio=0.3,
                                                        boundary_model)

            @test TrixiParticles.pair_smoothing_lengths(fluid_system(0.06),
                                                        structure_system, 1, 1) ==
                  (0.06, 0.06)
            @test in_support(fluid_system(0.06), structure_system, 0.12)
            @test !in_support(fluid_system(0.06), structure_system, 0.15)
        end

        @testset "Monaghan-Kajtar Wall" begin
            # The model has no smoothing length, so the pair uses the fluid's
            boundary_model = BoundaryModelMonaghanKajtar(10.0, 1.0, 0.1, [10.0])
            wall_system = WallBoundarySystem(particle, boundary_model)

            @test TrixiParticles.pair_smoothing_lengths(fluid_system(0.06), wall_system,
                                                        1, 1) == (0.06, 0.06)
            @test in_support(fluid_system(0.06), wall_system, 0.12)
            @test !in_support(fluid_system(0.06), wall_system, 0.15)
        end
    end

    @testset verbose=true "Wall Next to Fluid With Larger Smoothing Length" begin
        # The distance is outside of the compact support of the wall (2 * 0.06 = 0.12),
        # but inside of the shared compact support (2 * (0.06 + 0.12) / 2 = 0.18).
        fluid = InitialCondition(; coordinates=[0.15; 0.0;;], mass=[10.0], density=[1100.0],
                                 velocity=[1.0; 0.0;;], particle_spacing=0.1)
        wall = InitialCondition(; coordinates=[0.0; 0.0;;], mass=[10.0], density=[1000.0],
                                particle_spacing=0.05)

        function create_systems(boundary_density_calculator)
            fluid_system = WeaklyCompressibleSPHSystem(fluid; smoothing_kernel,
                                                       smoothing_length=0.12,
                                                       density_calculator=ContinuityDensity(),
                                                       state_equation,
                                                       particle_refinement=refinement)
            boundary_model = BoundaryModelDummyParticles(wall.density, wall.mass,
                                                         boundary_density_calculator,
                                                         smoothing_kernel, 0.06;
                                                         state_equation)

            return fluid_system, WallBoundarySystem(wall, boundary_model)
        end

        @testset "Search Radius" begin
            fluid_system, boundary_system = create_systems(ContinuityDensity())

            # The compact support of the largest fluid smoothing length, which is
            # 1.2 times the spacing of `max_mass_factor` times the mass at `max_spacing`
            @test TrixiParticles.compact_support(boundary_system, fluid_system) ≈
                  2 * 1.2 * sqrt(1.05) * 0.1

            # Without variable smoothing lengths, the search radius is unchanged
            constant_system = WeaklyCompressibleSPHSystem(fluid; smoothing_kernel,
                                                          smoothing_length=0.12,
                                                          density_calculator=ContinuityDensity(),
                                                          state_equation)
            @test TrixiParticles.compact_support(boundary_system, constant_system) ≈ 0.12
        end

        @testset "Continuity Equation" begin
            dv_ode, semi = rhs(create_systems(ContinuityDensity())...)
            dv_boundary = TrixiParticles.wrap_v(dv_ode, semi.systems[2], semi)

            # With an inactive wall gradient, only half of the fluid gradient remains
            grad_kernel = TrixiParticles.kernel_grad(smoothing_kernel, SVector(-0.15, 0.0),
                                                     0.15, 0.12) / 2
            expected = 10.0 * (1000.0 / 1100.0) * dot(SVector(-1.0, 0.0), grad_kernel)

            @test !iszero(dv_boundary[end, 1])
            @test isapprox(dv_boundary[end, 1], expected, rtol=1e-12)
        end

        @testset "Pressure Extrapolation Does Not Depend on the Loop Order" begin
            # Call both loop orders directly, since the order chosen by
            # `allow_loop_flipping` depends on the number of threads
            function extrapolation(parallel)
                semi = Semidiscretization(create_systems(AdamiPressureExtrapolation())...;
                                          parallelization_backend=SerialBackend())
                ode = semidiscretize(semi, (0.0, 0.1))
                v_ode, u_ode = ode.u0.x
                semi = ode.p.semi
                fluid_system, boundary_system = semi.systems
                (; boundary_model) = boundary_system

                # Update the fluid pressure
                TrixiParticles.kick!(zero(v_ode), v_ode, u_ode, ode.p, 0.0)

                TrixiParticles.set_zero!(boundary_model.pressure)
                TrixiParticles.reset_cache!(boundary_model.cache, boundary_model.viscosity)

                v = TrixiParticles.wrap_v(v_ode, boundary_system, semi)
                u = TrixiParticles.wrap_u(u_ode, boundary_system, semi)
                v_fluid = TrixiParticles.wrap_v(v_ode, fluid_system, semi)
                u_fluid = TrixiParticles.wrap_u(u_ode, fluid_system, semi)
                TrixiParticles.boundary_pressure_extrapolation!(Val(parallel),
                                                                boundary_model,
                                                                boundary_system,
                                                                fluid_system,
                                                                TrixiParticles.current_coordinates(u,
                                                                                                   boundary_system),
                                                                TrixiParticles.current_coordinates(u_fluid,
                                                                                                   fluid_system),
                                                                v, v_fluid, semi)

                return only(boundary_model.pressure), only(boundary_model.cache.volume)
            end

            pressure_parallel, volume_parallel = extrapolation(true)
            pressure_serial, volume_serial = extrapolation(false)

            @test pressure_parallel > 0
            @test volume_parallel > 0
            @test isapprox(pressure_serial, pressure_parallel, rtol=1e-12)
            @test isapprox(volume_serial, volume_parallel, rtol=1e-12)
        end
    end

    @testset verbose=true "Corrections Are Rejected" begin
        tank = RectangularTank(0.1, (0.5, 0.5), (1.0, 1.0), 1000.0; n_layers=3)
        error_str = "corrections are not supported with particle refinement"

        @testset "Fluid" begin
            fluid_system = WeaklyCompressibleSPHSystem(tank.fluid; smoothing_kernel,
                                                       smoothing_length=0.12,
                                                       density_calculator=SummationDensity(),
                                                       state_equation,
                                                       correction=KernelCorrection(),
                                                       particle_refinement=refinement)
            @test_throws "$error_str" Semidiscretization(fluid_system)
        end

        @testset "Boundary Model" begin
            fluid_system = WeaklyCompressibleSPHSystem(tank.fluid; smoothing_kernel,
                                                       smoothing_length=0.12,
                                                       density_calculator=ContinuityDensity(),
                                                       state_equation,
                                                       particle_refinement=refinement)
            boundary_model = BoundaryModelDummyParticles(tank.boundary.density,
                                                         tank.boundary.mass,
                                                         AdamiPressureExtrapolation(),
                                                         smoothing_kernel, 0.12;
                                                         state_equation,
                                                         correction=KernelCorrection())
            boundary_system = WallBoundarySystem(tank.boundary, boundary_model)

            @test_throws "$error_str" Semidiscretization(fluid_system, boundary_system)
        end
    end

    @testset verbose=true "Open Boundaries Are Rejected" begin
        fluid = RectangularShape(0.1, (5, 5), (0.0, 0.0); density=1000.0)
        fluid_system = WeaklyCompressibleSPHSystem(fluid; smoothing_kernel,
                                                   smoothing_length=0.12,
                                                   density_calculator=ContinuityDensity(),
                                                   state_equation, buffer_size=4,
                                                   particle_refinement=refinement)
        boundary_zone = BoundaryZone(; boundary_face=([0.0, 0.0], [0.0, 0.5]),
                                     face_normal=[1.0, 0.0], boundary_type=InFlow(),
                                     open_boundary_layers=5, density=1000.0,
                                     particle_spacing=0.1)
        open_boundary = OpenBoundarySystem(boundary_zone; fluid_system, buffer_size=4,
                                           boundary_model=BoundaryModelDynamicalPressureZhang())

        @test_throws "particle refinement is not supported with `OpenBoundarySystem` yet" Semidiscretization(fluid_system,
                                                                                                             open_boundary)
    end

    @testset verbose=true "Boundary Models and Structures" begin
        fluid = InitialCondition(; coordinates=[0.15; 0.0;;], mass=[10.0], density=[1100.0],
                                 velocity=[1.0; 0.0;;], particle_spacing=0.1)
        boundary = InitialCondition(; coordinates=[0.0; 0.0;;], mass=[10.0],
                                    density=[1000.0], particle_spacing=0.1)

        function create_fluid_system(particle_refinement)
            return WeaklyCompressibleSPHSystem(fluid; smoothing_kernel,
                                               smoothing_length=0.12,
                                               density_calculator=ContinuityDensity(),
                                               state_equation, particle_refinement)
        end

        function fluid_dv(systems...)
            dv_ode, semi = rhs(systems...)
            return collect(TrixiParticles.wrap_v(dv_ode, semi.systems[1], semi))
        end

        @testset "Monaghan-Kajtar Wall" begin
            function dv(particle_refinement)
                boundary_model = BoundaryModelMonaghanKajtar(10.0, 1.0, 0.1, [10.0])
                boundary_system = WallBoundarySystem(boundary, boundary_model)

                return fluid_dv(create_fluid_system(particle_refinement), boundary_system)
            end

            @test any(!iszero, dv(nothing))
            @test isapprox(dv(refinement), dv(nothing), rtol=1e-12)
        end

        @testset "TLSPH With Different Smoothing Length" begin
            function dv(particle_refinement)
                structure = RectangularShape(0.1, (3, 3), (-0.2, -0.1); density=1000.0)
                boundary_model = BoundaryModelDummyParticles(structure.density,
                                                             structure.mass,
                                                             AdamiPressureExtrapolation(),
                                                             smoothing_kernel, 0.12;
                                                             state_equation)
                structure_system = TotalLagrangianSPHSystem(structure; smoothing_kernel,
                                                            smoothing_length=0.2,
                                                            young_modulus=1e4,
                                                            poisson_ratio=0.3,
                                                            boundary_model)

                return fluid_dv(create_fluid_system(particle_refinement), structure_system)
            end

            @test any(!iszero, dv(nothing))
            @test isapprox(dv(refinement), dv(nothing), rtol=1e-12)
        end

        @testset "Rigid Body Forces Are Opposite" begin
            function forces(h_fluid)
                # A density above the reference density gives a non-zero rigid body pressure,
                # which is what remains outside of the compact support of the fluid particle.
                boundary_model = BoundaryModelDummyParticles([1100.0], [10.0],
                                                             ContinuityDensity(),
                                                             smoothing_kernel, 0.12;
                                                             state_equation)
                rigid_system = RigidBodySystem(boundary; boundary_model)

                semi = Semidiscretization(create_fluid_system(refinement), rigid_system;
                                          parallelization_backend=SerialBackend())
                ode = semidiscretize(semi, (0.0, 0.1))
                fluid_system, rigid_system = ode.p.semi.systems
                TrixiParticles.set_particle_smoothing_length!(fluid_system, 1, h_fluid)

                v_ode, u_ode = ode.u0.x
                dv_ode = zero(v_ode)
                TrixiParticles.kick!(dv_ode, v_ode, u_ode, ode.p, 0.0)
                dv = TrixiParticles.wrap_v(dv_ode, fluid_system, ode.p.semi)

                return 10.0 * dv[1, 1], rigid_system.force_per_particle[1, 1]
            end

            # The distance of 0.15 is inside the fluid's compact support for
            # `h_fluid = 0.1` and outside of it for `h_fluid = 0.06`
            for h_fluid in (0.1, 0.06)
                force_fluid, force_rigid = forces(h_fluid)

                @test !iszero(force_fluid)
                @test isapprox(force_fluid, -force_rigid, rtol=1e-12)
            end

            # Fluid and wall have the same density and pressure, so the force is
            # `-m_a * m_b * p / rho^2 * (∇W(h_fluid) + ∇W(h_wall))`, with the smoothing
            # lengths of the fluid and of the boundary model
            grad_kernel = TrixiParticles.kernel_grad(smoothing_kernel, SVector(0.15, 0.0),
                                                     0.15, 0.1) +
                          TrixiParticles.kernel_grad(smoothing_kernel, SVector(0.15, 0.0),
                                                     0.15, 0.12)
            expected = -10.0 * 10.0 * state_equation(1100.0) / 1100.0^2 * grad_kernel[1]

            @test isapprox(first(forces(0.1)), expected, rtol=1e-12)
        end
    end
end
