@testset verbose=true "RHS" begin
    @testset verbose=true "`pressure_acceleration`" begin
        # Use `@trixi_testset` to isolate the mock functions in a separate namespace
        @trixi_testset "Symmetry" begin
            TrixiParticles.ndims(::Val{:smoothing_kernel}) = 2
            masses = [[0.01, 0.01], [0.73, 0.31]]
            densities = [
                [1000.0, 1000.0],
                [1000.0, 1000.0],
                [900.0, 1201.0],
                [1003.0, 353.4]
            ]
            pressures = [
                [0.0, 0.0],
                [10_000.0, 10_000.0],
                [10.0, 10_000.0],
                [1000.0, -1000.0]
            ]
            grad_kernels = [0.3, 104.0]
            particle = 2
            neighbor = 3

            # Not used for fluid-fluid interaction
            pos_diff = 0
            distance = 0

            density_calculators = [ContinuityDensity(), SummationDensity()]

            pressure_accelerations = [
                TrixiParticles.inter_particle_averaged_pressure,
                TrixiParticles.pressure_acceleration_continuity_density,
                TrixiParticles.pressure_acceleration_summation_density
            ]

            # Partly copied from constructor test, just to create a WCSPH system
            coordinates = zeros(2, 3)
            velocity = zeros(2, 3)
            mass = zeros(3)
            density = ones(3)
            state_equation = Val(:state_equation)
            smoothing_kernel = Val(:smoothing_kernel)
            TrixiParticles.ndims(::Val{:smoothing_kernel}) = 2
            smoothing_length = -1.0

            fluid = InitialCondition(; coordinates, velocity, mass, density)

            @testset "`$(nameof(typeof(density_calculator)))`" for density_calculator in
                                                                   density_calculators

                @testset "`$(nameof(typeof(pressure_acceleration)))`" for pressure_acceleration in
                                                                          pressure_accelerations

                    for (m_a, m_b) in masses, (rho_a, rho_b) in densities,
                        (p_a, p_b) in pressures, grad_kernel in grad_kernels
                        @testset verbose=true "$system_name" for system_name in [
                            "WCSPH",
                            "EDAC",
                            "IISPH"
                        ]
                            if system_name == "WCSPH"
                                system = WeaklyCompressibleSPHSystem(fluid;
                                                                     smoothing_kernel,
                                                                     smoothing_length,
                                                                     density_calculator,
                                                                     state_equation,
                                                                     pressure_acceleration)
                            elseif system_name == "EDAC"
                                system = EntropicallyDampedSPHSystem(fluid;
                                                                     smoothing_kernel,
                                                                     smoothing_length,
                                                                     sound_speed=0.0,
                                                                     density_calculator,
                                                                     pressure_acceleration)
                            elseif system_name == "IISPH"
                                system = ImplicitIncompressibleSPHSystem(fluid;
                                                                         smoothing_kernel,
                                                                         smoothing_length,
                                                                         reference_density=1000.0,
                                                                         time_step=0.001)
                            end

                            # Compute accelerations a -> b and b -> a
                            dv1 = TrixiParticles.pressure_acceleration(system, system,
                                                                       -1, -1,
                                                                       m_a, m_b, p_a, p_b,
                                                                       rho_a, rho_b,
                                                                       pos_diff,
                                                                       distance,
                                                                       grad_kernel,
                                                                       nothing)

                            dv2 = TrixiParticles.pressure_acceleration(system, system,
                                                                       -1, -1,
                                                                       m_b, m_a, p_b, p_a,
                                                                       rho_b, rho_a,
                                                                       -pos_diff,
                                                                       distance,
                                                                       -grad_kernel,
                                                                       nothing)

                            # Test that both forces are identical but in opposite directions
                            @test isapprox(m_a * dv1, -m_b * dv2, rtol=2eps())
                        end
                    end
                end
            end
        end
    end

    # The following tests for linear and angular momentum and total energy conservation
    # are based on Sections 3.3.4 and 3.4.2 of
    # Daniel J. Price. "Smoothed Particle Hydrodynamics and Magnetohydrodynamics."
    # In: Journal of Computational Physics 231.3 (2012), pages 759–94.
    # https://doi.org/10.1016/j.jcp.2010.12.011
    @testset verbose=true "Momentum and Total Energy Conservation" begin
        # We are testing the momentum conservation of SPH with random initial configurations
        density_calculators = [ContinuityDensity(), SummationDensity()]

        particle_spacing = 0.1

        # The state equation is only needed to unpack `sound_speed`, so we can mock
        # it by using a `NamedTuple`.
        state_equation = (; sound_speed=0.0)
        smoothing_kernel = SchoenbergCubicSplineKernel{2}()
        smoothing_length = 1.2 * particle_spacing
        search_radius = TrixiParticles.compact_support(smoothing_kernel, smoothing_length)

        @testset "`$(nameof(typeof(density_calculator)))`" for density_calculator in
                                                               density_calculators
            # Run three times with different seed for the random initial condition
            for seed in 1:3
                # A larger number of particles will increase accumulated errors in the
                # summation. A larger tolerance has to be used for the tests below.
                fluid = rectangular_patch(particle_spacing, (3, 3); seed)
                system_wcsph = WeaklyCompressibleSPHSystem(fluid; smoothing_kernel,
                                                           smoothing_length,
                                                           density_calculator,
                                                           state_equation)

                system_edac = EntropicallyDampedSPHSystem(fluid; smoothing_kernel,
                                                          smoothing_length,
                                                          sound_speed=0.0,
                                                          pressure_acceleration=nothing,
                                                          density_calculator)

                system_iisph = ImplicitIncompressibleSPHSystem(fluid; smoothing_kernel,
                                                               smoothing_length,
                                                               reference_density=1000.0,
                                                               time_step=0.001)

                n_particles = TrixiParticles.nparticles(system_edac)

                # Overwrite `system.pressure` because we skip the update step
                system_wcsph.pressure .= fluid.pressure
                system_iisph.pressure .= fluid.pressure
                if density_calculator isa TrixiParticles.SummationDensity
                    systems = (system_wcsph, system_edac, system_iisph)
                else
                    # IISPH is always using `SummationDensity``
                    systems = (system_wcsph, system_edac)
                end
                @testset "`$(nameof(typeof(system)))`" for system in systems
                    u = fluid.coordinates
                    if density_calculator isa SummationDensity
                        # Density is stored in the cache
                        v = fluid.velocity
                        if system isa WeaklyCompressibleSPHSystem
                            system.cache.density .= fluid.density
                        elseif system isa EntropicallyDampedSPHSystem
                            # Pressure is integrated
                            system.cache.density .= fluid.density
                            v = vcat(fluid.velocity, fluid.pressure')
                        else
                            system.density .= fluid.density
                        end
                    else
                        # Density is integrated with `ContinuityDensity`

                        if system isa EntropicallyDampedSPHSystem
                            v = vcat(fluid.velocity, fluid.pressure', fluid.density')
                        else
                            v = vcat(fluid.velocity, fluid.density')
                        end
                    end

                    semi = DummySemidiscretization()

                    # Result
                    dv = zero(v)
                    TrixiParticles.interact!(dv, v, u, v, u, system, system, semi)

                    # Linear momentum conservation
                    # ∑ m_a dv_a
                    deriv_linear_momentum = sum(fluid.mass' .* view(dv, 1:2, :), dims=2)

                    @test isapprox(deriv_linear_momentum, zeros(2, 1), atol=5e-14)

                    # Angular momentum conservation
                    # m_a (r_a × dv_a)
                    function deriv_angular_momentum(particle)
                        r_a = SVector(u[1, particle], u[2, particle], 0.0)
                        dv_a = SVector(dv[1, particle], dv[2, particle], 0.0)

                        return fluid.mass[particle] * cross(r_a, dv_a)
                    end

                    # ∑ m_a (r_a × dv_a)
                    deriv_angular_momentum = sum(deriv_angular_momentum, 1:n_particles)

                    # Cross product is always 3-dimensional
                    @test isapprox(deriv_angular_momentum, zeros(3), atol=4e-15)

                    # Total energy conservation
                    function drho(::ContinuityDensity, ::TrixiParticles.AbstractFluidSystem,
                                  particle)
                        return dv[end, particle]
                    end

                    function drho(::SummationDensity, system, particle)
                        return sum(neighbor -> drho_particle(particle, neighbor),
                                   1:n_particles)
                    end

                    # Derivative of the density summation. This is a slightly different
                    # formulation of the continuity equation.
                    function drho_particle(particle, neighbor)
                        m_b = TrixiParticles.hydrodynamic_mass(system, neighbor)
                        v_diff = TrixiParticles.current_velocity(v, system, particle) -
                                 TrixiParticles.current_velocity(v, system, neighbor)

                        pos_diff = TrixiParticles.current_coords(u, system, particle) -
                                   TrixiParticles.current_coords(u, system, neighbor)
                        distance = norm(pos_diff)

                        # Only consider particles with a distance > 0
                        distance < sqrt(eps()) && return 0.0

                        grad_kernel = TrixiParticles.smoothing_kernel_grad(system, pos_diff,
                                                                           distance,
                                                                           particle)

                        return m_b * dot(v_diff, grad_kernel)
                    end

                    # m_a (v_a ⋅ dv_a + dte_a),
                    # where `te` is the thermal energy, called `u` in the Price paper.
                    function deriv_energy(particle)
                        p_a = fluid.pressure[particle]
                        rho_a = fluid.density[particle]
                        dte_a = p_a / rho_a^2 * drho(density_calculator, system, particle)
                        v_a = TrixiParticles.extract_svector(v, system, particle)
                        dv_a = TrixiParticles.extract_svector(dv, system, particle)

                        return fluid.mass[particle] * (dot(v_a, dv_a) + dte_a)
                    end

                    # ∑ m_a (v_a ⋅ dv_a + dte_a)
                    deriv_total_energy = sum(deriv_energy, 1:n_particles)

                    @test isapprox(deriv_total_energy, 0.0, atol=6e-15)
                end
            end
        end
    end

    # The force that a structure particle experiences from a fluid particle must be
    # exactly the opposite of the force that the fluid particle experiences from the
    # structure particle, except for the extra terms of shifting techniques in the momentum
    # equation, which must not be applied to the structure.
    # See the comment in `interact_structure_fluid!` for an explanation.
    @testset verbose=true "Fluid-Structure Interaction Forces" begin
        # A single fluid particle at the origin and a single structure particle at rest
        # at `(1.5h, 0)`, where the kernel gradient is nonzero.
        # This isolates the fluid-structure pair force from all other forces.
        smoothing_kernel = SchoenbergCubicSplineKernel{2}()
        smoothing_length = 1.0
        particle_spacing = 1.0
        fluid_density = 1000.0
        sound_speed = 10.0
        state_equation = StateEquationCole(; sound_speed, reference_density=fluid_density,
                                           exponent=1)
        pair_gradient = SVector(15 / (56pi), 0.0) # Cubic-spline ∇W at (1.5h, 0)

        function create_fluid_system(scheme, velocity, density, viscosity;
                                     shifting_technique=nothing, correction=nothing,
                                     coordinates=zeros(2, 1))
            fluid = InitialCondition(; coordinates,
                                     velocity=reshape(collect(velocity), 2, 1),
                                     mass=[fluid_density * particle_spacing^2],
                                     density=[density], pressure=state_equation(density),
                                     particle_spacing)

            if scheme == "WCSPH"
                return WeaklyCompressibleSPHSystem(fluid; smoothing_kernel,
                                                   smoothing_length, state_equation,
                                                   density_calculator=ContinuityDensity(),
                                                   viscosity, shifting_technique,
                                                   correction)
            elseif scheme == "IISPH"
                return ImplicitIncompressibleSPHSystem(fluid; smoothing_kernel,
                                                       smoothing_length, viscosity,
                                                       reference_density=fluid_density,
                                                       time_step=1e-3)
            end

            # Note that the average pressure reduction is enabled by default
            # when using shifting.
            average_pressure_reduction = scheme == "EDAC with average pressure reduction"
            return EntropicallyDampedSPHSystem(fluid; smoothing_kernel, smoothing_length,
                                               sound_speed, viscosity, shifting_technique,
                                               average_pressure_reduction,
                                               density_calculator=ContinuityDensity())
        end

        function create_structure_system(structure_type, viscosity;
                                         boundary_density=AdamiPressureExtrapolation(),
                                         boundary_correction=nothing,
                                         boundary_initial_density=fluid_density,
                                         clamped=false,
                                         velocity=(0.0, 0.0),
                                         structure_smoothing_kernel=smoothing_kernel,
                                         structure_smoothing_length=smoothing_length)
            # The material mass is twice the hydrodynamic mass, so using the wrong mass
            # to convert the force on the structure to an acceleration fails the test.
            structure = InitialCondition(; coordinates=reshape([1.5, 0.0], 2, 1),
                                         velocity=reshape(collect(velocity), 2, 1),
                                         mass=[2 * fluid_density * particle_spacing^2],
                                         density=[2 * fluid_density], particle_spacing)
            boundary_model = BoundaryModelDummyParticles([boundary_initial_density],
                                                         [fluid_density *
                                                          particle_spacing^2],
                                                         boundary_density,
                                                         smoothing_kernel,
                                                         smoothing_length;
                                                         state_equation, viscosity,
                                                         correction=boundary_correction)

            if structure_type === WallBoundarySystem
                motion = PrescribedMotion((x, t) -> x + SVector(velocity) * t, t -> true)
                return WallBoundarySystem(structure, boundary_model;
                                          prescribed_motion=motion)
            elseif structure_type === TotalLagrangianSPHSystem
                return TotalLagrangianSPHSystem(structure;
                                                smoothing_kernel=structure_smoothing_kernel,
                                                smoothing_length=structure_smoothing_length,
                                                young_modulus=1e5,
                                                poisson_ratio=0.3, boundary_model,
                                                clamped_particles=clamped ? (1:1) : (1:0))
            end

            return RigidBodySystem(structure; boundary_model)
        end

        # Run the regular update step to compute the boundary pressure, the wall velocity
        # for the viscosity, and the average pressure of EDAC. Return the systems
        # stored in the semidiscretization and the wrapped arrays.
        function initialize(fluid_system, structure_system; boundary_first=false)
            systems = boundary_first ? (structure_system, fluid_system) :
                      (fluid_system, structure_system)
            semi = if structure_system isa TotalLagrangianSPHSystem
                @test_logs (:info,
                            r"^To create the self-interaction neighborhood search of a `TotalLagrangianSPHSystem`") begin
                    Semidiscretization(systems...;
                                       parallelization_backend=SerialBackend())
                end
            else
                @test_logs Semidiscretization(systems...;
                                              parallelization_backend=SerialBackend())
            end
            ode = semidiscretize(semi, (0.0, 0.01))
            v_ode, u_ode = ode.u0.x
            TrixiParticles.update_systems_and_nhs(v_ode, u_ode, ode.p.semi, 0.0)

            (fluid,
             structure) = boundary_first ? reverse(ode.p.semi.systems) :
                          ode.p.semi.systems
            semi = ode.p.semi
            arrays = (TrixiParticles.wrap_v(v_ode, fluid, semi),
                      TrixiParticles.wrap_u(u_ode, fluid, semi),
                      TrixiParticles.wrap_v(v_ode, structure, semi),
                      TrixiParticles.wrap_u(u_ode, structure, semi))

            return fluid, structure, arrays, semi, ode
        end

        # Force on the fluid particle and force on the structure particle
        function pair_forces(fluid, structure, arrays, semi)
            v_fluid, u_fluid, v_structure, u_structure = arrays

            dv_fluid = zero(v_fluid)
            TrixiParticles.interact!(dv_fluid, v_fluid, u_fluid, v_structure, u_structure,
                                     fluid, structure, semi)
            force_fluid = fluid.mass[1] * dv_fluid[1:2, 1]

            if structure isa RigidBodySystem
                structure.force_per_particle .= 0
            end

            # Include clamped TLSPH particles when checking their hydrodynamic loads.
            dv_structure = zeros(eltype(v_structure), size(v_structure, 1),
                                 nparticles(structure))
            if structure isa TotalLagrangianSPHSystem
                TrixiParticles.interact!(dv_structure, v_structure, u_structure,
                                         v_fluid, u_fluid, structure, fluid, semi;
                                         eachparticle=eachparticle(structure))
            else
                TrixiParticles.interact!(dv_structure, v_structure, u_structure,
                                         v_fluid, u_fluid, structure, fluid, semi)
            end

            if structure isa RigidBodySystem
                # The rigid body accumulates the forces per particle
                force_structure = structure.force_per_particle[:, 1]
            else
                # TLSPH accelerations are scaled by the material mass
                force_structure = structure.mass[1] * dv_structure[1:2, 1]
            end

            return force_fluid, force_structure, dv_structure
        end

        # Exercise all viscosity models with WCSPH and both EDAC pressure variants.
        configurations = [
            ("WCSPH", nothing),
            ("WCSPH", ViscosityAdami(nu=0.1)),
            ("WCSPH", ViscosityMorris(nu=0.1)),
            ("WCSPH", ArtificialViscosityMonaghan(alpha=0.1, beta=0.2)),
            ("EDAC", nothing),
            ("EDAC", ViscosityAdami(nu=0.1)),
            ("EDAC", ViscosityMorris(nu=0.1)),
            ("EDAC", ArtificialViscosityMonaghan(alpha=0.1, beta=0.2)),
            ("EDAC with average pressure reduction", nothing),
            ("EDAC with average pressure reduction", ViscosityAdami(nu=0.1)),
            ("EDAC with average pressure reduction", ViscosityMorris(nu=0.1)),
            ("EDAC with average pressure reduction",
             ArtificialViscosityMonaghan(alpha=0.1, beta=0.2))
        ]

        # The structure lies to the right of the fluid particle, so a positive
        # x-velocity of the fluid particle approaches the structure.
        # With the reference density, the pressure is zero, which isolates the viscosity.
        fluid_states = [
            (name="approaching, zero pressure", velocity=(1.0, 0.5), density=1000.0),
            (name="receding, zero pressure", velocity=(-1.0, -0.5), density=1000.0),
            (name="approaching, positive pressure", velocity=(1.0, 0.5), density=1005.0)
        ]

        structure_types = (TotalLagrangianSPHSystem, RigidBodySystem)
        structure_configurations = ((TotalLagrangianSPHSystem, false, smoothing_length),
                                    (TotalLagrangianSPHSystem, false,
                                     0.5 * smoothing_length),
                                    (TotalLagrangianSPHSystem, true, smoothing_length),
                                    (TotalLagrangianSPHSystem, true,
                                     0.5 * smoothing_length),
                                    (RigidBodySystem, false, smoothing_length))
        correction_methods = (nothing, AkinciFreeSurfaceCorrection(fluid_density),
                              KernelCorrection(), GradientCorrection(),
                              BlendedGradientCorrection(0.5),
                              MixedKernelGradientCorrection())

        @testset "$(config[1]), Viscosity `$(nameof(typeof(config[2])))`" for config in
                                                                              configurations

            scheme, viscosity = config
            corrections = scheme == "WCSPH" ? correction_methods : (nothing,)

            @testset "Correction `$(nameof(typeof(correction)))`" for correction in
                                                                      corrections

                @testset "`$structure_type`, clamped=$clamped, h=$structure_smoothing_length" for (structure_type,
                                                                                                   clamped,
                                                                                                   structure_smoothing_length) in
                                                                                                  structure_configurations

                    # TLSPH does not support `ContinuityDensity` boundaries.
                    # Structures don't support `SummationDensity` boundaries.
                    boundary_densities = if structure_type === TotalLagrangianSPHSystem
                        (AdamiPressureExtrapolation(), PressureZeroing(),
                         PressureMirroring())
                    else
                        (AdamiPressureExtrapolation(), PressureZeroing(),
                         ContinuityDensity(), PressureMirroring())
                    end

                    @testset "Boundary `$(nameof(typeof(boundary_density)))`" for boundary_density in
                                                                                  boundary_densities

                        @testset "$(state.name)" for state in fluid_states
                            fluid_system = create_fluid_system(scheme, state.velocity,
                                                               state.density, viscosity;
                                                               correction)
                            structure_system = create_structure_system(structure_type,
                                                                       viscosity;
                                                                       boundary_density,
                                                                       clamped,
                                                                       structure_smoothing_length)
                            (fluid, structure, arrays,
                             semi, ode) = initialize(fluid_system, structure_system)
                            if haskey(fluid.cache, :correction_matrix)
                                # The one-pair setup otherwise gives an identity matrix,
                                # which would not catch using an uncorrected gradient.
                                fluid.cache.correction_matrix[:, :, 1] .= [2.0 0.3; 0.4 1.5]
                            end
                            (force_fluid, force_structure,
                             dv_structure) = pair_forces(fluid, structure, arrays, semi)
                            v_fluid, _, _, _ = arrays

                            if correction isa KernelCorrection ||
                               correction isa MixedKernelGradientCorrection
                                # Verify that reversing the displacement does not just
                                # change the sign of the corrected gradient in this fixture.
                                # These corrected kernels are not symmetric.
                                pos_diff = SVector(1.5, 0.0)
                                grad_kernel = TrixiParticles.smoothing_kernel_grad(fluid,
                                                                                   pos_diff,
                                                                                   1.5, 1)
                                grad_kernel_fluid = TrixiParticles.smoothing_kernel_grad(fluid,
                                                                                         -pos_diff,
                                                                                         1.5,
                                                                                         1)
                                @test !isapprox(grad_kernel_fluid, -grad_kernel)
                            end

                            # Newton's third law, including hydrodynamic/material mass conversion.
                            @test isapprox(force_structure, -force_fluid,
                                           rtol=sqrt(eps()), atol=sqrt(eps()))

                            if state.density == fluid_density
                                @test iszero(TrixiParticles.current_pressure(v_fluid, fluid,
                                                                             1))
                                @test iszero(structure.boundary_model.pressure[1])
                                if isnothing(viscosity) ||
                                   (viscosity isa ArtificialViscosityMonaghan &&
                                    state.velocity[1] < 0)
                                    # No pressure, and Monaghan viscosity is inactive for receding particles.
                                    @test iszero(force_structure)
                                else
                                    # The fluid drags the structure along.
                                    @test force_structure[1] * state.velocity[1] > 0
                                end
                            elseif isnothing(viscosity)
                                if scheme == "EDAC with average pressure reduction"
                                    # `PressureMirroring` leaves the cache at its
                                    # initial value, so only compare for Adami.
                                    if boundary_density isa AdamiPressureExtrapolation
                                        @test TrixiParticles.current_pressure(v_fluid,
                                                                              fluid,
                                                                              1) ≈
                                              structure.boundary_model.pressure[1]
                                        @test isapprox(force_structure, zeros(2),
                                                       atol=sqrt(eps()))
                                    elseif boundary_density isa PressureMirroring
                                        @test isapprox(force_structure, zeros(2),
                                                       atol=sqrt(eps()))
                                    else
                                        # The boundary pressure stays zero, so subtracting
                                        # the fluid's average pressure makes it attractive.
                                        @test iszero(structure.boundary_model.pressure[1])
                                        @test force_structure[1] < 0
                                    end
                                else
                                    @test force_structure[1] > 0
                                end
                            else
                                @test !iszero(force_fluid)
                            end

                            if boundary_density isa ContinuityDensity
                                # Boundary density must not use the fluid's correction.
                                kernel_derivative = -0.75 * (2 - 1.5)^2 * 10 / (7pi)
                                expected_density_rate = -fluid_density / state.density *
                                                        fluid.mass[1] * state.velocity[1] *
                                                        kernel_derivative
                                @test dv_structure[end, 1] ≈ expected_density_rate
                            end

                            # Also check that the normal RHS carries the pair reaction
                            # through to integrated TLSPH particles and rigid-body resultants.
                            v_ode, u_ode = ode.u0.x
                            dv_ode = zero(v_ode)
                            TrixiParticles.kick!(dv_ode, v_ode, u_ode, ode.p, 0.0)
                            # `kick!` refreshes the correction caches, so compare forces
                            # from this RHS evaluation rather than the earlier pair call.
                            dv_fluid = TrixiParticles.wrap_v(dv_ode, fluid, semi)
                            force_fluid_rhs = fluid.mass[1] * dv_fluid[1:2, 1]
                            if scheme != "WCSPH" && boundary_density isa PressureMirroring
                                # Row 3 is the EDAC pressure derivative. Mirroring gives
                                # p_b = p_a, so pressure diffusion vanishes. With the
                                # boundary at rest, only rho_a * c^2 * V_b * v_a ⋅ ∇W_ab remains.
                                # The boundary's hydrodynamic mass is rho_b * particle_spacing^2.
                                boundary_volume = particle_spacing^2
                                expected_pressure_rate = state.density * sound_speed^2 *
                                                         boundary_volume *
                                                         dot(SVector(state.velocity),
                                                             pair_gradient)
                                @test dv_fluid[3, 1] ≈ expected_pressure_rate
                                if isnothing(viscosity)
                                    # Equal mirrored pressures reduce the density-weighted
                                    # pressure average to p_a - p_avg. Multiplying the
                                    # acceleration by m_a gives F_a = -(V_a^2 + V_b^2) *
                                    # (p_a - p_avg) * ∇W_ab.
                                    fluid_volume = fluid.mass[1] / state.density
                                    effective_pressure = TrixiParticles.current_pressure(v_fluid,
                                                                                         fluid,
                                                                                         1) -
                                                         TrixiParticles.average_pressure(fluid,
                                                                                         1)
                                    expected_force = -(fluid_volume^2 + boundary_volume^2) *
                                                     effective_pressure * pair_gradient
                                    @test isapprox(force_fluid_rhs, expected_force,
                                                   atol=sqrt(eps()))
                                end
                            end
                            dv_structure = TrixiParticles.wrap_v(dv_ode, structure, semi)
                            if structure isa RigidBodySystem
                                @test isapprox(structure.resultant_force[],
                                               -force_fluid_rhs,
                                               rtol=sqrt(eps()), atol=sqrt(eps()))
                            elseif !clamped
                                @test isapprox(structure.mass[1] * dv_structure[1:2, 1],
                                               -force_fluid_rhs,
                                               rtol=sqrt(eps()), atol=sqrt(eps()))
                            end
                        end
                    end
                end
            end
        end

        # For fluid at rest, the no-slip ghost velocity is 2 * v_boundary.
        # Check that a moving mirrored-pressure boundary drags the fluid along.
        # For IISPH, check that the predictor and RHS use the same viscous force,
        # including after a fluid-velocity change and for both system orderings.
        no_slip_configurations = (("WCSPH", WallBoundarySystem, false),
                                  ("WCSPH", TotalLagrangianSPHSystem, false),
                                  ("WCSPH", RigidBodySystem, false),
                                  ("IISPH", WallBoundarySystem, false),
                                  ("IISPH", WallBoundarySystem, true))
        @testset "Mirrored no-slip velocity: $scheme, $boundary_type, boundary_first=$boundary_first" for (scheme,
                                                                                                           boundary_type,
                                                                                                           boundary_first) in
                                                                                                          no_slip_configurations

            viscosity = ViscosityAdami(nu=0.1)
            velocity = SVector(1.0, 0.5)
            fluid_system = create_fluid_system(scheme, (0.0, 0.0), fluid_density,
                                               viscosity)
            boundary = create_structure_system(boundary_type, viscosity;
                                               boundary_density=PressureMirroring(),
                                               velocity)
            fluid, boundary, arrays, semi,
            ode = initialize(fluid_system, boundary;
                             boundary_first)
            v, u, v_boundary, u_boundary = arrays
            @test boundary.boundary_model.cache.wall_velocity[:, 1] ≈ 2 * velocity
            dv = zero(v)
            TrixiParticles.interact!(dv, v, u, v_boundary, u_boundary, fluid, boundary,
                                     semi)
            @test dot(dv[1:2, 1], velocity) > 0 # Moving boundary drags fluid at rest.
            if scheme == "IISPH"
                # The pressure predictor must use the same no-slip force as the RHS,
                # both initially and after changing the fluid velocity.
                # Pressure is zero in this one-pair setup, isolating viscosity.
                @test fluid.advection_velocity[:, 1] ≈
                      v[1:2, 1] + fluid.time_step * dv[1:2, 1]
                v[1:2, 1] .= velocity / 2
                TrixiParticles.update_systems_and_nhs(ode.u0.x..., semi, 0.0)
                @test boundary.boundary_model.cache.wall_velocity[:, 1] ≈
                      2 * velocity - v[1:2, 1]
                fill!(dv, 0)
                TrixiParticles.interact!(dv, v, u, v_boundary, u_boundary, fluid, boundary,
                                         semi)
                @test fluid.advection_velocity[:, 1] ≈
                      v[1:2, 1] + fluid.time_step * dv[1:2, 1]
            end
        end

        # The `SplitIntegrationCallback` updates the structure in a semidiscretization
        # without fluid. This must not reset the wall velocity of the no-slip condition.
        @testset "Mirrored no-slip velocity: update without fluid" begin
            viscosity = ViscosityAdami(nu=0.1)
            fluid_system = create_fluid_system("WCSPH", (0.0, 0.0), fluid_density,
                                               viscosity)
            structure = create_structure_system(TotalLagrangianSPHSystem, viscosity;
                                                boundary_density=PressureMirroring(),
                                                velocity=SVector(1.0, 0.5))
            _, structure, _, _, _ = initialize(fluid_system, structure)
            wall_velocity = copy(structure.boundary_model.cache.wall_velocity)
            @test !iszero(wall_velocity)

            semi_split = Semidiscretization(structure;
                                            parallelization_backend=SerialBackend())
            v_ode, u_ode = semidiscretize(semi_split, (0.0, 1.0)).u0.x
            TrixiParticles.update_systems_split!(semi_split, v_ode, u_ode, 0.0)
            @test structure.boundary_model.cache.wall_velocity == wall_velocity
        end

        # Check mirrored wall pressure in EDAC's acceleration and pressure derivative,
        # both with and without average-pressure reduction. Since p_b = p_a, pressure
        # diffusion vanishes and the pressure force uses p_a - p_avg on both sides.
        @testset "Mirrored EDAC wall: $scheme" for scheme in
                                                   ("EDAC",
                                                    "EDAC with average pressure reduction")
            fluid_system = create_fluid_system(scheme, (1.0, 0.5), 1005.0, nothing)
            wall = create_structure_system(WallBoundarySystem, nothing;
                                           boundary_density=PressureMirroring())
            fluid, wall, arrays, semi, _ = initialize(fluid_system, wall)
            v, u, v_wall, u_wall = arrays
            dv = zero(v)
            TrixiParticles.interact!(dv, v, u, v_wall, u_wall, fluid, wall, semi)
            p = 500.0 - TrixiParticles.average_pressure(fluid, 1)
            expected = -((fluid.mass[1] / 1005.0)^2 + 1) * p * pair_gradient / fluid.mass[1]
            @test isapprox(dv[1:2, 1], expected, atol=sqrt(eps()))
            @test dv[3, 1] ≈ 1005.0 * sound_speed^2 * dot(SVector(1.0, 0.5), pair_gradient)
        end

        # `ShepardKernelCorrection` requires `SummationDensity` for the fluid,
        # so it cannot be tested with the prescribed fluid densities above.
        shepard_configurations = ((TotalLagrangianSPHSystem, AdamiPressureExtrapolation()),
                                  (RigidBodySystem, AdamiPressureExtrapolation()),
                                  (RigidBodySystem, ContinuityDensity()))

        @testset "`ShepardKernelCorrection`, `$structure_type`, `$(nameof(typeof(boundary_density)))`" for (structure_type,
                                                                                                            boundary_density) in
                                                                                                           shepard_configurations

            viscosity = ViscosityAdami(nu=0.1)
            velocity = (1.0, 0.5)
            fluid_ic = InitialCondition(; coordinates=zeros(2, 1),
                                        velocity=reshape(collect(velocity), 2, 1),
                                        mass=[fluid_density * particle_spacing^2],
                                        density=[fluid_density], particle_spacing)
            fluid_system = WeaklyCompressibleSPHSystem(fluid_ic; smoothing_kernel,
                                                       smoothing_length, state_equation,
                                                       density_calculator=SummationDensity(),
                                                       correction=ShepardKernelCorrection(),
                                                       viscosity)
            structure_system = create_structure_system(structure_type, viscosity;
                                                       boundary_density)
            (fluid, structure, arrays,
             semi, _) = initialize(fluid_system, structure_system)
            (force_fluid, force_structure,
             dv_structure) = pair_forces(fluid, structure, arrays, semi)

            @test !iszero(force_fluid)
            @test isapprox(force_structure, -force_fluid,
                           rtol=sqrt(eps()), atol=sqrt(eps()))

            if boundary_density isa ContinuityDensity
                # With `SummationDensity` for the fluid, the boundary density follows
                # the time derivative of the density summation.
                kernel_derivative = -0.75 * (2 - 1.5)^2 * 10 / (7pi)
                expected_density_rate = -fluid.mass[1] * velocity[1] * kernel_derivative
                @test dv_structure[end, 1] ≈ expected_density_rate
            end
        end

        # Check that FSI pressure forces use the kernel and smoothing length of the boundary
        # model at the structure particles. Place three fluid particles inside the support
        # of the boundary kernel but outside the support of the TLSPH kernel. Using the
        # TLSPH kernel would give zero boundary gradients for all three neighbors.
        #
        # The particles are not on a line. Compare the fluid force and the structure's total
        # reaction force with an independent calculation using cubic-spline values.
        # Set the fluid correction data explicitly, so that this comparison only checks
        # the gradient of the boundary model, which is uncorrected.
        @testset "Boundary kernel in pressure acceleration with corrected gradients" begin
            coordinates = [0.0 1.5 2.4; 0.0 -1.0 1.2]
            kernel_values = (5 / (112pi), 5 / (14pi), 5 / (112pi))
            # Kernel gradients at the structure particle for the displacements
            # `(1.5, 0)`, `(0, 1)` and `(-0.9, -1.2)` to the three fluid particles
            gradients = (SVector(-15 / (56pi), 0.0), SVector(0.0, -15 / (14pi)),
                         SVector(9 / (56pi), 12 / (56pi)))
            volume = fluid_density / 1005.0

            for structure_type in structure_types,
                correction in (KernelCorrection(), GradientCorrection(),
                 BlendedGradientCorrection(0.3), MixedKernelGradientCorrection())

                kernel_correction = correction isa Union{KernelCorrection,
                                          MixedKernelGradientCorrection}

                fluid_ic = InitialCondition(; coordinates, density=1005.0,
                                            mass=fill(fluid_density, 3), particle_spacing)
                fluid_system = WeaklyCompressibleSPHSystem(fluid_ic; smoothing_kernel,
                                                           smoothing_length, state_equation,
                                                           density_calculator=ContinuityDensity(),
                                                           correction)
                # All three fluid neighbors are inside the compact support of the boundary
                # model (2) and outside the compact support of the smoothing kernel of the
                # `TotalLagrangianSPHSystem` (2 * 0.4).
                structure_system = create_structure_system(structure_type, nothing;
                                                           structure_smoothing_kernel=WendlandC2Kernel{2}(),
                                                           structure_smoothing_length=0.4)
                fluid, structure, arrays, semi,
                _ = initialize(fluid_system, structure_system)

                # Prescribe fluid correction data to isolate the boundary gradient
                fluid_coefficient = 2.0
                fluid_dw_gamma = SVector(0.2, -0.3)
                fluid_matrix = [2.0 0.3; 0.4 1.5]
                if kernel_correction
                    fluid.cache.kernel_correction_coefficient .= fluid_coefficient
                    fluid.cache.dw_gamma .= fluid_dw_gamma
                end
                if haskey(fluid.cache, :correction_matrix)
                    for particle in eachparticle(fluid)
                        fluid.cache.correction_matrix[:, :, particle] .= fluid_matrix
                    end
                end
                force_fluid, force_structure = pair_forces(fluid, structure, arrays, semi)

                # Independent pressure forces from the cubic-spline values above.
                # The boundary gradient is uncorrected, the fluid gradient is corrected.
                expected_forces = map(gradients, kernel_values) do gradient, value
                    fluid_gradient = kernel_correction ?
                                     (-gradient - value * fluid_dw_gamma) /
                                     fluid_coefficient : -gradient
                    if correction isa Union{GradientCorrection,
                             MixedKernelGradientCorrection}
                        fluid_gradient = fluid_matrix * fluid_gradient
                    elseif correction isa BlendedGradientCorrection
                        lambda = correction.blending_factor
                        fluid_gradient = (1 - lambda) * fluid_gradient +
                                         lambda * fluid_matrix * fluid_gradient
                    end
                    500.0 * volume^2 * (gradient - fluid_gradient)
                end
                @test force_fluid ≈ first(expected_forces)
                @test force_structure ≈ -sum(expected_forces)

                # The kernel gradient of the boundary model vanishes outside of its compact
                # support (2), which is larger than the one of the TLSPH kernel (0.8).
                @test iszero(TrixiParticles.smoothing_kernel_grad(structure.boundary_model,
                                                                  SVector(2.5, 0.0), 2.5,
                                                                  1))
            end
        end

        # Check the pressure forces when a fluid particle and a structure particle are
        # at the same position (coincident particles).
        #
        # The uncorrected kernel gradient is exactly zero at zero distance, which
        # includes the gradient of the boundary model of the structure. With
        # `KernelCorrection`, the fluid gradient can still be nonzero. Prescribe fluid
        # correction data with a nonzero gradient at zero distance. The fluid and structure
        # must then experience equal and opposite forces. For the other configurations
        # tested here, both forces must be zero.
        #
        # For rigid bodies, use `ContinuityDensity` and also check that the boundary-density
        # derivative, which uses the uncorrected gradient of the boundary model, vanishes.
        @testset "Coincident FSI pressure and boundary continuity" begin
            velocity = SVector(1.0, -0.5)
            density = 1005.0
            volume = fluid_density / density
            kernel_zero = 10 / (7pi)
            coefficient = 2.0
            dw_gamma = SVector(-0.5, -0.5)
            # Kernel-corrected fluid gradient `(∇W - W γ) / c` at zero distance
            fluid_gradient = -kernel_zero * dw_gamma / coefficient
            coincident_configurations = (("WCSPH", KernelCorrection()),
                                         ("WCSPH", GradientCorrection()),
                                         ("WCSPH", BlendedGradientCorrection(0.3)),
                                         ("WCSPH", nothing),
                                         ("EDAC", nothing),
                                         ("EDAC with average pressure reduction", nothing))

            for (structure_type, (scheme, correction)) in
                Iterators.product(structure_types, coincident_configurations)
                fluid_coordinates = reshape([1.5, 0.0], 2, 1)
                fluid_system = create_fluid_system(scheme, velocity, density, nothing;
                                                   correction,
                                                   coordinates=fluid_coordinates)
                boundary_density = structure_type === RigidBodySystem ?
                                   ContinuityDensity() : AdamiPressureExtrapolation()
                structure_system = create_structure_system(structure_type, nothing;
                                                           boundary_density,
                                                           boundary_initial_density=density)
                fluid, structure, arrays, semi,
                _ = initialize(fluid_system, structure_system)

                if correction isa KernelCorrection
                    fluid.cache.kernel_correction_coefficient .= coefficient
                    fluid.cache.dw_gamma .= dw_gamma
                end
                (force_fluid, force_structure,
                 dv_structure) = pair_forces(fluid, structure, arrays, semi)

                # Use the EOS value to account for rounding in the initial pressure.
                # With a vanishing boundary gradient, the pair force on the fluid is
                # `-m_a m_b / (ρ_a ρ_b) p_a ∇W_a`.
                pressure = state_equation(density)
                expected = correction isa KernelCorrection ?
                           -pressure * volume^2 * fluid_gradient : zero(fluid_gradient)
                @test isapprox(force_fluid, expected, rtol=1e-14, atol=1e-14)
                @test isapprox(force_structure, -expected, rtol=1e-14, atol=1e-14)

                if structure isa RigidBodySystem
                    @test iszero(dv_structure[end, 1])
                end
            end
        end

        # The extra terms of the shifting techniques in the momentum equation act on the
        # fluid, but must not be applied to the structure.
        shifting_techniques = (ParticleShiftingTechnique(),
                               TransportVelocityAdami(background_pressure=1000.0))

        @testset "Shifting `$(nameof(typeof(shifting_technique)))`" for shifting_technique in
                                                                        shifting_techniques

            @testset "`$structure_type`" for structure_type in structure_types
                viscosity = ViscosityAdami(nu=0.1)
                fluid_system = create_fluid_system("WCSPH", (1.0, 0.5), 1005.0,
                                                   viscosity; shifting_technique)
                structure_system = create_structure_system(structure_type, viscosity)
                (fluid, structure, arrays, semi,
                 _) = initialize(fluid_system, structure_system)

                # Compare the forces without and with a shifting velocity
                fluid.cache.delta_v .= 0
                (force_fluid, force_structure,
                 _) = pair_forces(fluid, structure, arrays, semi)

                fluid.cache.delta_v .= [0.5, 0.2]
                (force_fluid_shifting, force_structure_shifting,
                 _) = pair_forces(fluid, structure, arrays, semi)

                # Make sure that the shifting terms act on the fluid.
                @test !isapprox(force_fluid_shifting, force_fluid)

                # The shifting terms must not be applied to the structure.
                @test force_structure_shifting == force_structure
            end
        end
    end

    # Pairs of particles at zero distance (including each particle with itself)
    # are not skipped in the neighbor loops. Check that the RHS doesn't produce NaN here.
    @testset verbose=true "Zero Distances" begin
        smoothing_kernel = SchoenbergCubicSplineKernel{2}()
        smoothing_length = 1.0
        fluid_density = 1000.0
        state_equation = StateEquationCole(; sound_speed=10.0,
                                           reference_density=fluid_density, exponent=1)

        function fluid_system(coordinates, velocity; smoothing_length=smoothing_length,
                              viscosity=nothing, density_diffusion=nothing,
                              correction=nothing)
            n = size(coordinates, 2)
            ic = InitialCondition(; coordinates, velocity, mass=fill(fluid_density, n),
                                  density=fill(fluid_density, n))
            return WeaklyCompressibleSPHSystem(ic; smoothing_kernel, smoothing_length,
                                               state_equation, viscosity,
                                               density_diffusion, correction,
                                               density_calculator=ContinuityDensity())
        end

        function rhs(systems...; interaction_matrix=nothing)
            semi = Semidiscretization(systems...; interaction_matrix,
                                      parallelization_backend=SerialBackend())
            ode = semidiscretize(semi, (0.0, 0.01))
            v_ode, u_ode = ode.u0.x
            dv_ode = zero(v_ode)
            TrixiParticles.kick!(dv_ode, v_ode, u_ode, ode.p, 0.0)

            return dv_ode
        end

        # `epsilon=0` must be safe as well, since the distance in the denominator is clamped.
        viscosities = (ArtificialViscosityMonaghan(alpha=0.02, beta=0.0),
                       ArtificialViscosityMonaghan(alpha=0.02, beta=2.0, epsilon=0.0),
                       ViscosityMorris(nu=1e-3),
                       ViscosityMorris(nu=1e-3, epsilon=0.0),
                       ViscosityAdami(nu=1e-3),
                       ViscosityAdami(nu=1e-3, epsilon=0.0),
                       ViscosityAdamiSGS(nu=1e-3),
                       ViscosityAdamiSGS(nu=1e-3, epsilon=0.0),
                       ViscosityMorrisSGS(nu=1e-3),
                       ViscosityMorrisSGS(nu=1e-3, epsilon=0.0),
                       ViscosityCarreauYasuda(nu0=1e-3, nu_inf=1e-4, lambda=1.0, a=2.0,
                                              n=0.5),
                       ViscosityCarreauYasuda(nu0=1e-3, nu_inf=1e-4, lambda=1.0, a=2.0,
                                              n=0.5, epsilon=0.0, shear_rate_epsilon=0.0))

        @testset "Viscosity `$(nameof(typeof(viscosity)))`, `epsilon=$(viscosity.epsilon)`" for viscosity in
                                                                                                viscosities
            # A single particle only interacts with itself, so the RHS must be zero.
            dv = rhs(fluid_system(zeros(2, 1), [1.0; 0.5;;]; viscosity))
            @test iszero(dv)

            # Two particles at the same position with different velocities.
            # The kernel gradient is zero, so the RHS must be zero.
            dv = rhs(fluid_system(zeros(2, 2), [1.0 -1.0; 0.5 0.0]; viscosity))
            @test iszero(dv)

            # Two particles with the same velocity (e.g., a fluid at rest).
            # The relative velocity is zero, so the RHS must be zero.
            dv = rhs(fluid_system([0.0 0.5; 0.0 0.0], [1.0 1.0; 0.5 0.5]; viscosity))
            @test iszero(dv)
        end

        density_diffusions = (DensityDiffusionMolteniColagrossi(delta=0.1),
                              DensityDiffusionFerrari())
        # Note that `ShepardKernelCorrection` requires `SummationDensity`.
        corrections = (nothing, KernelCorrection(),
                       GradientCorrection(), BlendedGradientCorrection(0.3),
                       MixedKernelGradientCorrection())

        @testset "`$(nameof(typeof(density_diffusion)))`, `$(nameof(typeof(correction)))`" for density_diffusion in
                                                                                               density_diffusions,
                                                                                               correction in
                                                                                               corrections

            # The first two particles are at the same position. The other particles
            # make sure that the correction matrices are not singular.
            coordinates = [0.0 0.0 0.5 0.0 0.4
                           0.0 0.0 0.0 0.5 0.4]
            velocity = [1.0 -1.0 0.0 0.2 0.1
                        0.5 0.0 0.3 0.0 -0.2]
            viscosity = ViscosityAdami(nu=1e-3)
            dv = rhs(fluid_system(coordinates, velocity; viscosity, density_diffusion,
                                  correction))
            @test all(isfinite, dv)
        end

        @testset "Fluid at the Position of a `BoundaryModelMonaghanKajtar` Particle" begin
            fluid = fluid_system(zeros(2, 1), [1.0; 0.5;;])
            boundary_model = BoundaryModelMonaghanKajtar(10.0, 1.0, 1.0, [fluid_density])
            boundary = WallBoundarySystem(InitialCondition(; coordinates=zeros(2, 1),
                                                           density=fluid_density,
                                                           mass=fluid_density),
                                          boundary_model)

            @test iszero(rhs(fluid, boundary))
        end

        @testset "`KernelCorrection` Gradient Outside of the Compact Support" begin
            # The system with the smaller compact support doesn't interact with itself
            # and has no neighbors within its compact support, so its correction values
            # are `0 / 0`. The system with the larger compact support still queries the
            # corrected gradient of the other system in the asymmetric pressure
            # acceleration, which must be exactly zero outside of the compact support.
            fluid_large = fluid_system(zeros(2, 1), [1.0; 0.5;;])
            fluid_small = fluid_system([0.5; 0.0;;], [0.0; 0.0;;], smoothing_length=0.1,
                                       correction=KernelCorrection())
            interaction_matrix = trues(2, 2)
            interaction_matrix[2, 2] = false

            dv = rhs(fluid_large, fluid_small; interaction_matrix)
            @test all(isfinite, dv)
        end
    end

    @testset verbose=true "SIMD-Vectorized Neighbor Loop" begin
        # With a `FullGridCellList` that sorts the particles, the WCSPH fluid-fluid
        # interaction uses the SIMD-vectorized neighbor loop of PointNeighbors.jl.
        # Compare the results with the regular neighbor loop.
        @testset "$(NDIMS)D" for NDIMS in (2, 3)
            particle_spacing = 0.1
            n_particles_per_dimension = NDIMS == 2 ? (20, 21) : (8, 9, 10)
            fluid = rectangular_patch(particle_spacing, n_particles_per_dimension)

            # Two particles at the same position, which must be skipped
            fluid.coordinates[:, 2] .= fluid.coordinates[:, 1]

            smoothing_length = 1.2 * particle_spacing
            state_equation = StateEquationCole(; sound_speed=10.0, exponent=7,
                                               reference_density=1000.0)
            system = WeaklyCompressibleSPHSystem(fluid; smoothing_length, state_equation,
                                                 density_calculator=ContinuityDensity(),
                                                 smoothing_kernel=WendlandC2Kernel{NDIMS}(),
                                                 viscosity=ArtificialViscosityMonaghan(alpha=0.02,
                                                                                       beta=0.1),
                                                 density_diffusion=DensityDiffusionMolteniColagrossi(delta=0.1))

            function rhs(neighborhood_search)
                semi = Semidiscretization(system; neighborhood_search)
                ode = semidiscretize(semi, (0.0, 1.0))
                v_ode, u_ode = ode.u0.x
                dv_ode = zero(v_ode)
                TrixiParticles.kick!(dv_ode, v_ode, u_ode, ode.p, 0.0)

                return dv_ode, ode.p.semi
            end

            dv_expected, _ = rhs(GridNeighborhoodSearch{NDIMS}())

            min_corner = minimum(fluid.coordinates, dims=2)
            max_corner = maximum(fluid.coordinates, dims=2)
            dv, semi = rhs(SortingGridNeighborhoodSearch{NDIMS}(; min_corner, max_corner))

            # Make sure that the SIMD-vectorized loop is used
            # With sorting, `semidiscretize` copies the systems
            @test TrixiParticles.uses_particle_sorting(semi.neighborhood_search_handler)
            nhs = TrixiParticles.get_neighborhood_search(semi.systems[1], semi.systems[1],
                                                         semi)
            @test nhs isa PointNeighbors.GridNHSPair{<:PointNeighbors.SortedGridNHS}

            @test all(isfinite, dv)
            @test isapprox(dv, dv_expected, rtol=1e-12)
        end

        # The particles of all systems are stored in the same grid by default, so the
        # SIMD-vectorized loop is also used for the fluid-wall interaction.
        @testset "$(NDIMS)D Fluid-Wall Interaction" for NDIMS in (2, 3)
            particle_spacing = 0.1
            fluid_size = NDIMS == 2 ? (2.0, 1.0) : (0.8, 0.9, 0.7)
            tank_size = NDIMS == 2 ? (2.0, 1.5) : (0.8, 0.9, 1.0)
            state_equation = StateEquationCole(; sound_speed=10.0, exponent=7,
                                               reference_density=1000.0)
            acceleration = NDIMS == 2 ? (0.0, -9.81) : (0.0, 0.0, -9.81)
            tank = RectangularTank(particle_spacing, fluid_size, tank_size, 1000.0;
                                   n_layers=3, acceleration, state_equation)

            # Perturb the fluid particles to get a nontrivial setup.
            fluid = tank.fluid
            fluid.coordinates .+= 0.1 * particle_spacing .* sin.(37 .* fluid.coordinates)

            smoothing_length = 1.2 * particle_spacing
            smoothing_kernel = WendlandC2Kernel{NDIMS}()
            fluid_system = WeaklyCompressibleSPHSystem(fluid; smoothing_length,
                                                       state_equation, smoothing_kernel,
                                                       acceleration,
                                                       density_calculator=ContinuityDensity(),
                                                       viscosity=ArtificialViscosityMonaghan(alpha=0.02,
                                                                                             beta=0.1),
                                                       density_diffusion=DensityDiffusionMolteniColagrossi(delta=0.1))
            boundary_model = BoundaryModelDummyParticles(tank.boundary.density,
                                                         tank.boundary.mass,
                                                         AdamiPressureExtrapolation(),
                                                         smoothing_kernel,
                                                         smoothing_length; state_equation)
            boundary_system = WallBoundarySystem(tank.boundary, boundary_model)

            function rhs(neighborhood_search, neighborhood_search_handler)
                semi = Semidiscretization(fluid_system, boundary_system;
                                          neighborhood_search, neighborhood_search_handler)
                ode = semidiscretize(semi, (0.0, 1.0))
                v_ode, u_ode = ode.u0.x
                dv_ode = zero(v_ode)
                TrixiParticles.kick!(dv_ode, v_ode, u_ode, ode.p, 0.0)

                return dv_ode, ode.p.semi
            end

            # With the `SharedNHSHandler`, the regular loop is used.
            dv_expected, _ = rhs(GridNeighborhoodSearch{NDIMS}(), SharedNHSHandler)

            min_corner = minimum(tank.boundary.coordinates, dims=2) .- particle_spacing
            max_corner = maximum(tank.boundary.coordinates, dims=2) .+ particle_spacing
            dv,
            semi = rhs(SortingGridNeighborhoodSearch{NDIMS}(; min_corner, max_corner),
                       nothing)

            # Make sure that the SIMD-vectorized loop is used.
            # With sorting, `semidiscretize` copies the systems
            @test TrixiParticles.uses_particle_sorting(semi.neighborhood_search_handler)
            nhs = TrixiParticles.get_neighborhood_search(semi.systems[1], semi.systems[2],
                                                         semi)
            @test nhs isa PointNeighbors.GridNHSPair{<:PointNeighbors.SortedGridNHS}

            @test all(isfinite, dv)
            @test isapprox(dv, dv_expected, rtol=1e-12)
        end

        # The SIMD-vectorized loop must also be used when some particles are inactive.
        @testset "Inactive Particles" begin
            particle_spacing = 0.1
            tank = RectangularTank(particle_spacing, (0.8, 0.9, 0.7), (0.8, 0.9, 1.0),
                                   1000.0; n_layers=3)
            smoothing_length = 1.2 * particle_spacing
            smoothing_kernel = WendlandC2Kernel{3}()
            state_equation = StateEquationCole(; sound_speed=10.0, exponent=7,
                                               reference_density=1000.0)
            function rhs(neighborhood_search, neighborhood_search_handler)
                # New systems for every run, since deactivating particles modifies the
                # buffer of the system, which is not copied without sorting
                fluid_system = WeaklyCompressibleSPHSystem(tank.fluid; smoothing_length,
                                                           state_equation, smoothing_kernel,
                                                           density_calculator=ContinuityDensity(),
                                                           acceleration=(0.0, 0.0, -9.81),
                                                           buffer_size=5)
                boundary_model = BoundaryModelDummyParticles(tank.boundary.density,
                                                             tank.boundary.mass,
                                                             AdamiPressureExtrapolation(),
                                                             smoothing_kernel,
                                                             smoothing_length;
                                                             state_equation)
                boundary_system = WallBoundarySystem(tank.boundary, boundary_model)

                semi = Semidiscretization(fluid_system, boundary_system;
                                          neighborhood_search, neighborhood_search_handler)
                ode = semidiscretize(semi, (0.0, 1.0))
                semi = ode.p.semi
                fluid = semi.systems[1]
                v_ode, u_ode = copy(ode.u0).x

                # Deactivate a few particles in the middle of the fluid.
                # These are the same particles in both runs, since they are selected in the
                # order of the integration arrays. With sorting, `wrap_v` and `wrap_u`
                # return views of the integration arrays in the sorted order of the system.
                v = TrixiParticles.wrap_v(v_ode, fluid, semi)
                u = TrixiParticles.wrap_u(u_ode, fluid, semi)
                sorting = TrixiParticles.particle_sorting(semi)
                for i in (1, 17, 100)
                    particle = isnothing(sorting) ? i : sorting.sorted_index[1][i]
                    TrixiParticles.deactivate_particle!(fluid, particle, v, u)
                end
                TrixiParticles.update_system_buffer!(fluid.buffer)

                dv_ode = zero(v_ode)
                TrixiParticles.kick!(dv_ode, v_ode, u_ode, ode.p, 0.0)

                return dv_ode, semi
            end

            # Inactive particles require a `FullGridCellList`.
            # With the `SharedNHSHandler`, the particles are not sorted and the regular
            # loop is used.
            min_corner = minimum(tank.boundary.coordinates, dims=2) .- particle_spacing
            max_corner = maximum(tank.boundary.coordinates, dims=2) .+ particle_spacing
            cell_list = FullGridCellList(; min_corner, max_corner)
            dv_expected, _ = rhs(GridNeighborhoodSearch{3}(; cell_list), SharedNHSHandler)
            dv,
            semi = rhs(SortingGridNeighborhoodSearch{3}(; min_corner, max_corner),
                       nothing)

            # Make sure that the SIMD-vectorized loop is used
            nhs = TrixiParticles.get_neighborhood_search(semi.systems[1], semi.systems[1],
                                                         semi)
            @test nhs isa PointNeighbors.GridNHSPair{<:PointNeighbors.SortedGridNHS}

            fluid = semi.systems[1]
            @test count(fluid.buffer.active_particle) == nparticles(fluid) - 8
            @test all(isfinite, dv)
            @test isapprox(dv, dv_expected, rtol=1e-12)
        end
    end
end
