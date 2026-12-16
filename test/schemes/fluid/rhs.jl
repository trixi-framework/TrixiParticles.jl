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

    @testset "EDAC average-pressure momentum conservation" begin
        # A perturbed patch gives nontrivial pair forces while uniform pressure isolates the offset.
        particle_spacing = 0.1
        smoothing_kernel = SchoenbergCubicSplineKernel{2}()
        smoothing_length = 1.6particle_spacing

        # Verify conservation both with the raw kernel and with asymmetric corrected gradients.
        for gradient_correction in (nothing, GradientCorrection())
            fluid = rectangular_patch(particle_spacing, (4, 3); pressure=1000.0, seed=7)
            system = EntropicallyDampedSPHSystem(fluid; smoothing_kernel,
                                                 smoothing_length, sound_speed=10.0,
                                                 gradient_correction,
                                                 average_pressure_reduction=true)
            semi = Semidiscretization(system; parallelization_backend=SerialBackend())
            ode = semidiscretize(semi, (0.0, 1.0); reset_threads=false)
            v_ode = Array(ode.u0.x[1])
            u_ode = Array(ode.u0.x[2])
            dv_ode = zero(v_ode)
            TrixiParticles.kick!(dv_ode, v_ode, u_ode,
                                 (; semi=ode.p.semi, split_integration_data=nothing), 0.0)

            system = first(ode.p.semi.systems)
            dv = TrixiParticles.wrap_v(dv_ode, system, ode.p.semi)
            acceleration = view(dv, 1:2, :)
            net_force = vec(sum(system.mass' .* acceleration; dims=2))
            force_scale = sum(TrixiParticles.eachparticle(system)) do particle
                norm(system.mass[particle] * acceleration[:, particle])
            end

            @test force_scale > eps()
            @test norm(net_force) / force_scale < 5e-13
            @test all(isfinite, dv_ode)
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

        correction_kwargs(correction) = correction isa ShepardKernelCorrection ?
                                        (; density_correction=correction) :
                                        correction isa AkinciFreeSurfaceCorrection ?
                                        (; force_correction=correction) :
                                        (; gradient_correction=correction)

        correction_kwargs(correction) = correction isa ShepardKernelCorrection ?
                                        (; density_correction=correction) :
                                        correction isa AkinciFreeSurfaceCorrection ?
                                        (; force_correction=correction) :
                                        (; gradient_correction=correction)

        function create_fluid_system(scheme, velocity, density, viscosity;
                                     shifting_technique=nothing, correction=nothing,
                                     density_calculator=ContinuityDensity(),
                                     dimensions=2,
                                     coordinates=zeros(dimensions, 1),
                                     mass=fluid_density * particle_spacing^dimensions)
            local smoothing_kernel = SchoenbergCubicSplineKernel{dimensions}()
            fluid = InitialCondition(; coordinates,
                                     velocity=reshape(collect(velocity), dimensions, 1),
                                     mass=[mass],
                                     density=[density], pressure=state_equation(density),
                                     particle_spacing)

            if scheme == "WCSPH"
                return WeaklyCompressibleSPHSystem(fluid; smoothing_kernel,
                                                   smoothing_length, state_equation,
                                                   density_calculator,
                                                   viscosity, shifting_technique,
                                                   correction_kwargs(correction)...)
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
                                               correction_kwargs(correction)...,
                                               density_calculator)
        end

        function create_structure_system(structure_type, viscosity;
                                         boundary_density=AdamiPressureExtrapolation(),
                                         boundary_state_equation=state_equation,
                                         boundary_correction=nothing,
                                         clip_negative_pressure=false,
                                         monaghan_kajtar=false,
                                         boundary_initial_density=fluid_density,
                                         clamped=false,
                                         dimensions=2,
                                         coordinates=reshape([1.5; zeros(dimensions - 1)],
                                                             dimensions, 1),
                                         velocity=zeros(size(coordinates)),
                                         mass=fill(2 * fluid_density *
                                                   particle_spacing^dimensions,
                                                   size(coordinates, 2)),
                                         hydrodynamic_mass=fill(fluid_density *
                                                                particle_spacing^dimensions,
                                                                size(coordinates, 2)),
                                         initial_boundary_density=fill(boundary_initial_density,
                                                                       size(coordinates, 2)),
                                         hydrodynamic_density=initial_boundary_density,
                                         structure_smoothing_kernel=SchoenbergCubicSplineKernel{dimensions}(),
                                         structure_smoothing_length=smoothing_length)
            # By default, the material mass is twice the hydrodynamic mass, so using the
            # wrong mass to convert the force on the structure to an acceleration fails.
            structure = InitialCondition(; coordinates, velocity, mass,
                                         density=fill(2 * fluid_density,
                                                      size(coordinates, 2)),
                                         particle_spacing)
            local smoothing_kernel = SchoenbergCubicSplineKernel{dimensions}()
            boundary_model = if monaghan_kajtar
                BoundaryModelMonaghanKajtar(10.0, 1.0, particle_spacing,
                                            hydrodynamic_mass; viscosity)
            else
                BoundaryModelDummyParticles(hydrodynamic_density, hydrodynamic_mass,
                                            boundary_density, smoothing_kernel,
                                            smoothing_length;
                                            state_equation=boundary_state_equation,
                                            viscosity, clip_negative_pressure,
                                            correction_kwargs(boundary_correction)...)
            end

            if structure_type === TotalLagrangianSPHSystem
                return TotalLagrangianSPHSystem(structure;
                                                smoothing_kernel=structure_smoothing_kernel,
                                                smoothing_length=structure_smoothing_length,
                                                young_modulus=1e5,
                                                poisson_ratio=0.3, boundary_model,
                                                clamped_particles=clamped ? (1:1) : (1:0))
            end

            if structure_type === WallBoundarySystem
                wall_velocity = SVector{dimensions}(structure.velocity[:, 1])
                motion = PrescribedMotion((x, t) -> x + wall_velocity * t, t -> true)
                return WallBoundarySystem(structure, boundary_model;
                                          prescribed_motion=motion)
            end

            return RigidBodySystem(structure; boundary_model)
        end

        # Run the regular update step to compute the boundary pressure, the wall velocity
        # for the viscosity, and the average pressure of EDAC. Return the systems
        # stored in the semidiscretization and the wrapped arrays.
        function initialize(fluid_system, structure_system; boundary_first=false,
                            interaction_matrix=nothing,
                            parallelization_backend=SerialBackend())
            systems = boundary_first ? (structure_system, fluid_system) :
                      (fluid_system, structure_system)
            semi = if structure_system isa TotalLagrangianSPHSystem
                @test_logs (:info,
                            r"^To create the self-interaction neighborhood search of a `TotalLagrangianSPHSystem`") begin
                    Semidiscretization(systems...;
                                       interaction_matrix,
                                       parallelization_backend)
                end
            else
                @test_logs Semidiscretization(systems...;
                                              interaction_matrix,
                                              parallelization_backend)
            end
            ode = semidiscretize(semi, (0.0, 0.01); reset_threads=false)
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
                    boundary_densities = if structure_type === TotalLagrangianSPHSystem
                        (AdamiPressureExtrapolation(), SummationDensity(),
                         PressureZeroing(),
                         PressureMirroring())
                    else
                        (AdamiPressureExtrapolation(), SummationDensity(),
                         PressureZeroing(),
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
                                grad_kernel = TrixiParticles.smoothing_kernel_grad_unsafe(fluid,
                                                                                          pos_diff,
                                                                                          1.5,
                                                                                          1)
                                grad_kernel_fluid = TrixiParticles.smoothing_kernel_grad_unsafe(fluid,
                                                                                                -pos_diff,
                                                                                                1.5,
                                                                                                1)
                                @test !isapprox(grad_kernel_fluid, -grad_kernel)
                            end

                            # Newton's third law, including hydrodynamic/material mass conversion.
                            @test isapprox(force_structure, -force_fluid,
                                           rtol=sqrt(eps()), atol=sqrt(eps()))

                            if boundary_density isa SummationDensity
                                # The boundary density is the density summation over the
                                # fluid particle and the structure particle itself with
                                # their hydrodynamic masses. This single particle has a
                                # much lower density than the fluid, so its pressure is
                                # strongly negative and the pair force is attractive.
                                kernel_values = 10 / (7pi) + 5 / (112pi) # `W(0) + W(1.5)`
                                expected_density = fluid_density * particle_spacing^2 *
                                                   kernel_values
                                @test structure.boundary_model.cache.density[1] ≈
                                      expected_density
                                @test structure.boundary_model.pressure[1] ≈
                                      state_equation(expected_density)
                            elseif state.density == fluid_density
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
                                        # With `ContinuityDensity`, the boundary pressure
                                        # stays zero, so subtracting the fluid's average
                                        # pressure makes it attractive.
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

        # Keep the no-slip integration regressions from the combined-fixes parent.
        no_slip_densities = (ContinuityDensity(), PressureZeroing(), PressureMirroring())
        iisph_densities = (AdamiPressureExtrapolation(), BernoulliPressureExtrapolation(),
                           no_slip_densities...,
                           PressureBoundaries(time_step=1e-3, omega=0.5))
        no_slip_configurations = (("WCSPH", WallBoundarySystem, false,
                                   (SummationDensity(), no_slip_densities...)),
                                  ("WCSPH", TotalLagrangianSPHSystem, false,
                                   (PressureZeroing(), PressureMirroring())),
                                  ("WCSPH", RigidBodySystem, false, no_slip_densities),
                                  ("IISPH", WallBoundarySystem, false, iisph_densities),
                                  ("IISPH", WallBoundarySystem, true, iisph_densities))
        @testset "No-slip: $scheme, $boundary_type, $boundary_density, boundary_first=$boundary_first" for (scheme,
                                                                                                            boundary_type,
                                                                                                            boundary_first,
                                                                                                            boundary_densities) in
                                                                                                           no_slip_configurations,
                                                                                                           boundary_density in
                                                                                                           boundary_densities

            viscosity = ViscosityAdami(nu=0.1)
            velocity = SVector(0.0, 1.0)
            fluid_system = create_fluid_system(scheme, (0.0, 0.0), fluid_density, viscosity)
            boundary = create_structure_system(boundary_type, viscosity;
                                               boundary_density, velocity,
                                               boundary_state_equation=scheme == "IISPH" ?
                                                                       nothing :
                                                                       state_equation,
                                               clip_negative_pressure=true)
            fluid, boundary, arrays, semi,
            ode = initialize(fluid_system, boundary;
                             boundary_first)
            v, u, v_boundary, u_boundary = arrays
            dv = zero(v)
            for fraction in (0.0, 0.5)
                if fraction > 0
                    v[1:2, 1] .= fraction * velocity
                    TrixiParticles.update_systems_and_nhs(ode.u0.x..., semi, 0.0)
                end
                @test boundary.boundary_model.cache.wall_velocity[:, 1] ≈
                      2 * velocity - v[1:2, 1]
                fill!(dv, 0)
                TrixiParticles.interact!(dv, v, u, v_boundary, u_boundary, fluid, boundary,
                                         semi)
                @test dot(dv[1:2, 1], velocity) > 0
                if scheme == "IISPH"
                    @test fluid.advection_velocity[:, 1] ≈
                          v[1:2, 1] + fluid.time_step * dv[1:2, 1]
                end
            end
        end

        @testset "No-slip weight storage: $scheme, $T" for scheme in ("WCSPH", "EDAC"),
                                                           T in (Int, Float32, Float64)
            viscosity = ViscosityAdami(nu=0.1)
            velocity = SVector(1.0, 0.5)
            fluid = create_fluid_system(scheme, velocity, fluid_density, viscosity)
            wall = create_structure_system(WallBoundarySystem, viscosity;
                                           boundary_density=PressureZeroing(),
                                           initial_boundary_density=T[fluid_density])
            _, wall, _, _, _ = initialize(fluid, wall)
            @test wall.boundary_model.cache.wall_velocity[:, 1] ≈ -velocity
        end

        @testset "No-slip with Zhang buffers: $boundary_density" for boundary_density in
                                                                     (SummationDensity(),
                                                                      no_slip_densities...)
            viscosity = ViscosityAdami(nu=0.1)
            fluid = create_fluid_system("WCSPH", (0.0, 0.0), fluid_density, viscosity)
            wall = create_structure_system(WallBoundarySystem, viscosity; boundary_density)
            buffer = InitialCondition(; coordinates=zeros(2, 1),
                                      velocity=reshape([1.0, 0.5], 2, 1),
                                      density=fluid_density, particle_spacing)
            zone = BoundaryZone(; initial_condition=buffer, boundary_type=InFlow(),
                                boundary_face=([0.5, -1.0], [0.5, 1.0]),
                                face_normal=[1.0, 0.0], open_boundary_layers=3,
                                density=fluid_density, particle_spacing,
                                reference_velocity=[1.0, 0.5])
            open_boundary = OpenBoundarySystem(zone; fluid_system=fluid, buffer_size=0,
                                               boundary_model=BoundaryModelDynamicalPressureZhang())
            ode = semidiscretize(Semidiscretization(fluid, wall, open_boundary;
                                                    parallelization_backend=SerialBackend()),
                                 (0.0, 0.01))
            TrixiParticles.update_systems_and_nhs(ode.u0.x..., ode.p.semi, 0.0)
            @test ode.p.semi.systems[2].boundary_model.cache.wall_velocity[:, 1] ≈
                  -SVector(1.0, 0.5) / 2
        end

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

        @testset "Mirrored EDAC wall: $scheme" for scheme in ("EDAC",
                                                    "EDAC with average pressure reduction")
            fluid_system = create_fluid_system(scheme, (1.0, 0.5), 1005.0, nothing)
            wall = create_structure_system(WallBoundarySystem, nothing;
                                           boundary_density=PressureMirroring())
            fluid, wall, arrays, semi, _ = initialize(fluid_system, wall)
            v, u, v_wall, u_wall = arrays
            dv = zero(v)
            TrixiParticles.interact!(dv, v, u, v_wall, u_wall, fluid, wall, semi)
            p = 500.0 - TrixiParticles.average_pressure(fluid, 1)
            pair_gradient = SVector(15 / (56pi), 0.0)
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
                                                       density_correction=ShepardKernelCorrection(),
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

        # Conservative pressure uses both endpoint gradients when the boundary correction
        # is asymmetric. The continuity equation also uses the boundary model's gradient.
        boundary_corrections = (ShepardKernelCorrection(),
                                AkinciFreeSurfaceCorrection(fluid_density),
                                KernelCorrection())

        @testset "Boundary Model Correction `$(nameof(typeof(boundary_correction)))`" for boundary_correction in
                                                                                          boundary_corrections

            viscosity = ViscosityAdami(nu=0.1)
            velocity = (1.0, 0.5)
            density = 1005.0

            # Disable the structure self-interaction to only include the fluid particle
            # in the correction values of the boundary model.
            kernel_value = 5 / (112pi) # `W(1.5)`
            prescribed_coefficient = 2.0
            prescribed_dw_gamma = SVector(0.2, 0.0)

            forces = map((nothing, boundary_correction)) do boundary_correction_
                density_calculator = boundary_correction isa ShepardKernelCorrection ?
                                     SummationDensity() : ContinuityDensity()
                fluid_system = create_fluid_system("WCSPH", velocity, density, viscosity;
                                                   correction=boundary_correction,
                                                   density_calculator)
                structure_system = create_structure_system(RigidBodySystem, viscosity;
                                                           boundary_density=ContinuityDensity(),
                                                           boundary_correction=boundary_correction_)
                # Make sure that the correction values are computed
                cache = structure_system.boundary_model.cache
                haskey(cache, :kernel_correction_coefficient) &&
                    (cache.kernel_correction_coefficient .= NaN)
                haskey(cache, :dw_gamma) && (cache.dw_gamma .= NaN)
                (fluid, structure, arrays,
                 semi,
                 _) = initialize(fluid_system, structure_system;
                                 interaction_matrix=[true true; true false])

                if boundary_correction_ isa ShepardKernelCorrection
                    # Both Shepard coefficients are assembled before either density is
                    # corrected. The fluid's raw sum includes itself and the structure.
                    raw_fluid_density = fluid.mass[1] * (10 / (7pi) + kernel_value)
                    volume_fluid = fluid.mass[1] / raw_fluid_density
                    coefficient = volume_fluid * kernel_value
                    @test structure.boundary_model.cache.kernel_correction_coefficient ≈
                          [coefficient]
                elseif boundary_correction_ isa KernelCorrection
                    # Prescribe nonzero correction data to test continuity independently
                    # of the single-neighbor normalization, whose gradient vanishes.
                    structure.boundary_model.cache.kernel_correction_coefficient .= prescribed_coefficient
                    structure.boundary_model.cache.dw_gamma .= prescribed_dw_gamma
                end

                current_fluid_density = TrixiParticles.current_density(arrays[1], fluid, 1)
                return (pair_forces(fluid, structure, arrays, semi)..., fluid, structure,
                        current_fluid_density)
            end
            force_fluid_uncorrected = forces[1][1]
            (force_fluid, force_structure, dv_structure, fluid, structure,
             current_fluid_density) = forces[2]

            # The boundary pressure is zero, so the continuity-density pressure operator
            # retains only the fluid-gradient term in this fixture.
            @test force_fluid == force_fluid_uncorrected
            @test isapprox(force_structure, -force_fluid,
                           rtol=sqrt(eps()), atol=sqrt(eps()))

            # Gradient of the cubic spline kernel at the displacement `(1.5, 0)`
            kernel_derivative = -0.75 * (2 - 1.5)^2 * 10 / (7pi)
            grad_kernel_x = kernel_derivative
            if boundary_correction isa KernelCorrection
                # `(∇W - W γ) / c` using the prescribed correction data
                grad_kernel_x = (kernel_derivative - kernel_value * prescribed_dw_gamma[1]) /
                                prescribed_coefficient
                @test !isapprox(grad_kernel_x, kernel_derivative, rtol=0.1)
            end
            # With summation density, use the time derivative of the density summation.
            density_factor = fluid.density_calculator isa SummationDensity ? 1.0 :
                             fluid_density / current_fluid_density
            expected_density_rate = -density_factor * fluid.mass[1] * velocity[1] *
                                    grad_kernel_x
            @test dv_structure[end, 1] ≈ expected_density_rate
        end

        # Check that FSI pressure forces use the kernel, smoothing length and correction of
        # the boundary model at the structure particles. Place three fluid particles inside
        # the support of the boundary kernel but outside the support of the TLSPH kernel.
        # Using the TLSPH kernel would give zero boundary gradients for all three neighbors.
        #
        # The particles are not on a line, giving a non-identity correction matrix.
        # Fill the boundary caches with NaN before initialization, then compare the
        # fluid force and the structure's total reaction force with an independent
        # calculation using cubic-spline values. Set the fluid correction data explicitly,
        # so that this comparison checks the initialization and use of the boundary data.
        @testset "Boundary kernel in pressure acceleration with corrected gradients" begin
            coordinates = [0.0 1.5 2.4; 0.0 -1.0 1.2]
            displacements = (SVector(1.5, 0.0), SVector(0.0, 1.0), SVector(-0.9, -1.2))
            kernel_values = (5 / (112pi), 5 / (14pi), 5 / (112pi))
            # Kernel gradients at the structure particle for the displacements above
            # to the three fluid particles
            gradients = (SVector(-15 / (56pi), 0.0), SVector(0.0, -15 / (14pi)),
                         SVector(9 / (56pi), 12 / (56pi)))
            volume = fluid_density / 1005.0
            # The structure self-interaction is disabled below, so only the fluid
            # neighbors contribute to the correction values of the boundary model.
            coefficient = volume * sum(kernel_values)
            dw_gamma = volume * sum(gradients) / coefficient
            normalized_gradients = map(gradients, kernel_values) do gradient, value
                (gradient - value * dw_gamma) / coefficient
            end

            for structure_type in structure_types,
                correction in (KernelCorrection(), GradientCorrection(),
                 BlendedGradientCorrection(0.3), MixedKernelGradientCorrection()),
                boundary_correction in (nothing, correction),
                boundary_density in (AdamiPressureExtrapolation(), PressureMirroring())

                kernel_correction = correction isa Union{KernelCorrection,
                                          MixedKernelGradientCorrection}
                boundary_gradients = !isnothing(boundary_correction) && kernel_correction ?
                                     normalized_gradients : gradients
                moment = zeros(2, 2)
                for (gradient, pos_diff) in zip(boundary_gradients, displacements)
                    moment .-= volume * gradient * transpose(pos_diff)
                end
                boundary_matrix = inv(moment)

                fluid_ic = InitialCondition(; coordinates, density=1005.0,
                                            mass=fill(fluid_density, 3), particle_spacing)
                fluid_system = WeaklyCompressibleSPHSystem(fluid_ic; smoothing_kernel,
                                                           smoothing_length, state_equation,
                                                           density_calculator=ContinuityDensity(),
                                                           gradient_correction=correction)
                # All three fluid neighbors are inside the compact support of the boundary
                # model (2) and outside the compact support of the smoothing kernel of the
                # `TotalLagrangianSPHSystem` (2 * 0.4).
                structure_system = create_structure_system(structure_type, nothing;
                                                           boundary_density,
                                                           initial_boundary_density=[1005.0],
                                                           boundary_correction,
                                                           structure_smoothing_kernel=WendlandC2Kernel{2}(),
                                                           structure_smoothing_length=0.4)
                cache = structure_system.boundary_model.cache
                for field in (:kernel_correction_coefficient, :dw_gamma,
                              :correction_matrix)
                    haskey(cache, field) && fill!(getproperty(cache, field), NaN)
                end
                fluid, structure, arrays, semi,
                _ = initialize(fluid_system, structure_system;
                               interaction_matrix=[true true; true false])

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

                # Independent pressure forces from the cubic-spline values above
                expected_forces = map(gradients, kernel_values,
                                      boundary_gradients) do gradient,
                                                             value,
                                                             boundary_gradient
                    fluid_gradient = kernel_correction ?
                                     (-gradient - value * fluid_dw_gamma) /
                                     fluid_coefficient : -gradient
                    if correction isa Union{GradientCorrection,
                             MixedKernelGradientCorrection}
                        fluid_gradient = fluid_matrix * fluid_gradient
                        if !isnothing(boundary_correction)
                            boundary_gradient = boundary_matrix * boundary_gradient
                        end
                    elseif correction isa BlendedGradientCorrection
                        lambda = correction.blending_factor
                        fluid_gradient = (1 - lambda) * fluid_gradient +
                                         lambda * fluid_matrix * fluid_gradient
                        if !isnothing(boundary_correction)
                            boundary_gradient = (1 - lambda) * boundary_gradient +
                                                lambda * boundary_matrix *
                                                boundary_gradient
                        end
                    end
                    # Extrapolated WCSPH pressure uses the fluid gradient for both
                    # terms (#1369); mirrored pressure retains the asymmetric operator.
                    pressure_gradient = boundary_density isa AdamiPressureExtrapolation ?
                                        -2 * fluid_gradient :
                                        boundary_gradient - fluid_gradient
                    500.0 * volume^2 * pressure_gradient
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
        # at the same position (coincident particles), or less than `almostzero(h)` apart.
        #
        # The uncorrected kernel gradient is treated as zero at these distances. With
        # `KernelCorrection`, the gradients of the fluid and of the boundary model can
        # still be nonzero. Prescribe correction data with nonzero gradients at zero
        # distance. The fluid and structure must then experience equal and opposite forces.
        # For the other configurations tested here, pairs at the same position are skipped
        # and both forces must be zero.
        #
        # For rigid bodies, use `ContinuityDensity` and also check the boundary-density
        # derivative. With `KernelCorrection` for the boundary model, include a separation
        # just above the zero-distance threshold to check continuity across it.
        @testset "Coincident FSI pressure and boundary continuity" begin
            velocity = SVector(1.0, -0.5)
            density = 1005.0
            volume = fluid_density / density
            kernel_zero = 10 / (7pi)
            coefficient = 2.0
            fluid_dw_gamma = SVector(-0.5, -0.5)
            boundary_dw_gamma = SVector(0.25, -1.0)
            # Kernel-corrected gradients `(∇W - W γ) / c` at zero distance
            fluid_gradient = -kernel_zero * fluid_dw_gamma / coefficient
            boundary_gradient = -kernel_zero * boundary_dw_gamma / coefficient
            # Fluid scheme, fluid correction and boundary correction
            near_zero_configurations = (("WCSPH", KernelCorrection(), nothing),
                                        ("WCSPH", KernelCorrection(), KernelCorrection()),
                                        ("WCSPH", GradientCorrection(), KernelCorrection()),
                                        ("EDAC", BlendedGradientCorrection(0.3),
                                         KernelCorrection()),
                                        ("WCSPH", nothing, KernelCorrection()),
                                        ("EDAC with average pressure reduction",
                                         GradientCorrection(), KernelCorrection()),
                                        ("WCSPH", GradientCorrection(), nothing),
                                        ("WCSPH", GradientCorrection(),
                                         GradientCorrection()),
                                        ("WCSPH", BlendedGradientCorrection(0.3),
                                         BlendedGradientCorrection(0.3)),
                                        ("WCSPH", nothing, nothing),
                                        ("EDAC", nothing, nothing),
                                        ("EDAC with average pressure reduction", nothing,
                                         nothing))
            almostzero = TrixiParticles.almostzero(smoothing_length)
            distances = (0.0, almostzero / 2, 10 * almostzero)

            for (structure_type, (scheme, correction, boundary_correction), distance) in
                Iterators.product(structure_types, near_zero_configurations, distances)
                kernel_boundary = boundary_correction isa KernelCorrection

                # The above-threshold case only tests the boundary-density derivative.
                if distance >= almostzero &&
                   !(structure_type === RigidBodySystem && kernel_boundary)
                    continue
                end

                fluid_coordinates = reshape([1.5 + distance, 0.0], 2, 1)
                fluid_system = create_fluid_system(scheme, velocity, density, nothing;
                                                   correction,
                                                   coordinates=fluid_coordinates)
                boundary_density = structure_type === RigidBodySystem ?
                                   ContinuityDensity() : AdamiPressureExtrapolation()
                structure_system = create_structure_system(structure_type, nothing;
                                                           boundary_density,
                                                           boundary_correction,
                                                           boundary_initial_density=density)
                fluid, structure, arrays, semi,
                _ = initialize(fluid_system, structure_system)

                # Cache assembly is covered above; prescribe nonzero gradients at zero
                # distance to isolate the pressure at coincident pairs.
                if correction isa KernelCorrection
                    fluid.cache.kernel_correction_coefficient .= coefficient
                    fluid.cache.dw_gamma .= fluid_dw_gamma
                end
                if kernel_boundary
                    structure.boundary_model.cache.kernel_correction_coefficient .= coefficient
                    structure.boundary_model.cache.dw_gamma .= boundary_dw_gamma
                end
                (force_fluid, force_structure,
                 dv_structure) = pair_forces(fluid, structure, arrays, semi)

                W_a = correction isa KernelCorrection ? fluid_gradient :
                      zero(fluid_gradient)
                W_b = kernel_boundary ? boundary_gradient : zero(boundary_gradient)
                if distance < almostzero
                    pressure = scheme == "EDAC with average pressure reduction" ? 0.0 :
                               state_equation(density)
                    pressure_gradient = scheme == "WCSPH" &&
                                        boundary_density isa AdamiPressureExtrapolation ?
                                        -2W_a : W_b - W_a
                    expected = pressure * volume^2 * pressure_gradient
                    @test isapprox(force_fluid, expected, rtol=1e-14, atol=1e-14)
                    @test isapprox(force_structure, -expected, rtol=1e-14, atol=1e-14)
                end

                if structure isa RigidBodySystem
                    # Both particles have density `density`, so their density ratio is one.
                    # Compare against the zero-distance limit, including just above the
                    # threshold, where the uncorrected gradient is small but nonzero.
                    expected_density_rate = -fluid.mass[1] * dot(velocity, W_b)
                    @test isapprox(dv_structure[end, 1], expected_density_rate,
                                   rtol=1e-5, atol=1e-12)
                end
            end
        end

        @testset "Boundary kernel in corrected pressure and TVF" begin
            for structure_type in structure_types,
                correction in (KernelCorrection(), MixedKernelGradientCorrection()),
                shifting_technique in (nothing,
                 TransportVelocityAdami(background_pressure=1000.0))

                fluid_system = create_fluid_system("WCSPH", (1.0, 0.5), 1005.0, nothing;
                                                   correction, shifting_technique)
                # The boundary model's kernel and the fluid kernel have compact support 2.0.
                # For TLSPH, r=1.5 lies outside the self-interaction kernel's support of 2*0.4.
                structure_system = create_structure_system(structure_type, nothing;
                                                           boundary_density=PressureMirroring(),
                                                           structure_smoothing_kernel=WendlandC2Kernel{2}(),
                                                           structure_smoothing_length=0.4)
                fluid, structure, arrays, semi,
                _ = initialize(fluid_system, structure_system)
                if !isnothing(shifting_technique)
                    shifting_velocity = TrixiParticles.delta_v(fluid, 1)
                    fluid.cache.delta_v .= [0.4, -0.3]
                end
                force_fluid, force_structure = pair_forces(fluid, structure, arrays, semi)
                # Independent cubic-spline gradients, including the fluid's kernel
                # correction. The collinear gradient-correction matrix is the identity.
                grad_s = SVector(-15 / (56pi), 0.0)
                gamma_f = fluid_density / 1005.0 * 10 / (7pi) + 5 / (112pi)
                dw_gamma_f = -grad_s / gamma_f
                grad_f = (-grad_s - 5 / (112pi) * dw_gamma_f) / gamma_f
                expected = 500.0 * fluid_density / 1005.0 * (grad_f - grad_s)
                # The structure remains at rest, so only the fluid's TVF tensor contributes.
                tensor_force = isnothing(shifting_technique) ? zero(grad_f) :
                               -fluid.mass[1] * SVector(1.0, 0.5) *
                               dot(SVector(0.4, -0.3), grad_f)
                @test force_structure ≈ expected
                @test force_fluid ≈ -expected + tensor_force

                if !isnothing(shifting_technique)
                    # Unit pressures use both hydrodynamic gradients in the background
                    # operator, including the boundary gradient outside elastic support.
                    expected_shift = -1000.0 / (8 * sound_speed * 1005.0) *
                                     (grad_f - grad_s)
                    @test shifting_velocity ≈ expected_shift
                end

                # The boundary model's kernel and fluid kernel must have equal compact support.
                structure = TrixiParticles.@set structure.boundary_model.smoothing_length = 0.5
                @test_throws ArgumentError Semidiscretization(fluid, structure)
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

        @testset "Physical loads and shifting transport" begin
            # Zero pressures and no viscosity isolate the prescribed transport term.
            # Unequal hydrodynamic masses and densities distinguish the EDAC TVF factor
            # from WCSPH. Pressure mirroring keeps the boundary pressure at zero.
            for scheme in ("WCSPH", "EDAC"), structure_type in structure_types,
                shifting_technique in
                (ConsistentShiftingSun2019(),
                 TransportVelocityAdami(background_pressure=1000.0))

                fluid_system = create_fluid_system(scheme, (1.0, 0.5), fluid_density,
                                                   nothing; shifting_technique, mass=1100.0)
                structure_system = create_structure_system(structure_type, nothing;
                                                           boundary_density=PressureMirroring(),
                                                           hydrodynamic_mass=[700.0],
                                                           initial_boundary_density=[950.0])
                fluid, structure, arrays, semi,
                _ = initialize(fluid_system, structure_system)
                v_fluid, _, _, _ = arrays

                for scale in (1.0, 7.0)
                    fluid.cache.delta_v[:, 1] .= scale .* [0.4, -0.3]
                    force_fluid,
                    force_structure = pair_forces(fluid, structure, arrays,
                                                  semi)
                    # The inviscid structure supplies no ghost velocity for Sun advection.
                    # For TVF, the structure is at rest, so only the fluid's tensor
                    # contributes: -m_s/rho_s for WCSPH and
                    # -(V_f^2+V_s^2)/m_f * rho_f*rho_s/(rho_f+rho_s) for EDAC.
                    factor = if shifting_technique isa ParticleShiftingTechnique
                        0.0
                    elseif scheme == "WCSPH"
                        -700.0 / 950.0
                    else
                        -((1100.0 / fluid_density)^2 + (700.0 / 950.0)^2) / 1100.0 *
                        fluid_density * 950.0 / (fluid_density + 950.0)
                    end
                    expected = fluid.mass[1] * factor * v_fluid[1:2, 1] *
                               dot(scale .* [0.4, -0.3], [15 / (56pi), 0.0])
                    @test force_fluid ≈ expected
                    @test iszero(force_structure)
                end
            end
        end

        @testset "3D forces and rigid torque" begin
            # Noncollinear points and unequal particle weights exercise all force/torque
            # components. Both backends must preserve the physical pair balance.
            for scheme in ("WCSPH", "EDAC"), structure_type in structure_types,
                parallelization_backend in (SerialBackend(), PolyesterBackend())
                viscosity = ViscosityAdami(nu=0.1)
                fluid_system = create_fluid_system(scheme, (1.0, 0.5, 0.7), 1005.0,
                                                   viscosity; dimensions=3, mass=1100.0,
                                                   shifting_technique=ConsistentShiftingSun2019())
                structure_system = create_structure_system(structure_type, viscosity;
                                                           dimensions=3,
                                                           coordinates=[1.2 1.4 1.6;
                                                                        -0.4 0.5 0.1;
                                                                        0.2 -0.3 0.6],
                                                           velocity=repeat(reshape([0.25,
                                                                                       -0.4,
                                                                                       0.2],
                                                                                   3, 1),
                                                                           1, 3),
                                                           mass=[2100.0, 2400.0, 2700.0],
                                                           hydrodynamic_mass=[700.0, 750.0,
                                                               800.0])
                fluid, structure, arrays, semi,
                ode = initialize(fluid_system, structure_system; parallelization_backend)
                v_fluid, u_fluid, v_structure, u_structure = arrays

                # Isolate physical acceleration, then restore a prescribed shift before
                # the structural RHS. Transport must not contribute to structural loads.
                fluid.cache.delta_v .= 0
                dv_fluid = zero(v_fluid)
                TrixiParticles.interact!(dv_fluid, v_fluid, u_fluid, v_structure,
                                         u_structure, fluid, structure, semi)
                fluid.cache.delta_v[:, 1] .= [0.4, -0.3, 0.2]
                dv_structure = zero(v_structure)
                TrixiParticles.reset_interaction_caches!(structure)
                TrixiParticles.interact!(dv_structure, v_structure, u_structure, v_fluid,
                                         u_fluid, structure, fluid, semi)
                forces = structure isa RigidBodySystem ?
                         copy(structure.force_per_particle) :
                         dv_structure[1:3, :] .* reshape(structure.mass, 1, :)
                @test vec(sum(forces; dims=2)) ≈ -fluid.mass[1] * dv_fluid[1:3, 1]

                if structure isa RigidBodySystem
                    TrixiParticles.update_final!(structure, v_structure, u_structure,
                                                 ode.u0.x[1], ode.u0.x[2], semi, 0.0)
                    # Independently sum world-space lever-arm cross force about the
                    # material center of mass. Asymmetric geometry gives nonzero torque.
                    expected_torque = sum(cross(u_structure[:, i] -
                                                structure.center_of_mass[], forces[:, i])
                                          for i in eachparticle(structure))
                    TrixiParticles.apply_resultant_force_and_torque!(dv_structure,
                                                                     structure, semi)
                    @test structure.resultant_force[] ≈ vec(sum(forces; dims=2))
                    @test structure.resultant_torque[] ≈ expected_torque
                end
            end
        end

        @testset "Additional boundary viscosity models" begin
            # Distinct fluid/boundary models expose incorrect viscosity dispatch.
            # Zero pressure isolates viscous drag, including SGS and shear dependence.
            for scheme in ("WCSPH", "EDAC"), structure_type in structure_types,
                boundary_viscosity in
                (ViscosityAdamiSGS(nu=0.1), ViscosityMorrisSGS(nu=0.1),
                 ViscosityCarreauYasuda(nu0=0.1, nu_inf=0.01, lambda=1.0, a=2.0, n=0.5))

                fluid_system = create_fluid_system(scheme, (1.0, 0.5), fluid_density,
                                                   ViscosityAdami(nu=0.4))
                structure_system = create_structure_system(structure_type,
                                                           boundary_viscosity)
                fluid, structure, arrays, semi,
                _ = initialize(fluid_system, structure_system)
                force_fluid, force_structure = pair_forces(fluid, structure, arrays, semi)
                @test force_structure ≈ -force_fluid
                # Conservation alone would not catch both sides having the wrong sign.
                @test force_structure[1] > 0
            end
        end

        @testset "TVF and Monaghan-Kajtar repulsion" begin
            tvf = TransportVelocityAdami(background_pressure=1000.0)
            # Substitute K=10, beta=1, spacing=1, r=1.5, h=1 in the MK force:
            # the direction is -x, 1/(r-spacing)=1/0.5, and (2-r/h)^5=0.5^5.
            repulsion = SVector(-10.0 / 0.5 * (1.77 / 32) *
                                (1 + 2.5 * 1.5 + 2 * 1.5^2) * 0.5^5, 0.0)
            grad_f = SVector(15 / (56pi), 0.0)

            for (scheme, structure_type) in (("WCSPH", TotalLagrangianSPHSystem),
                 ("WCSPH", WallBoundarySystem), ("EDAC", TotalLagrangianSPHSystem))
                fluid_system = create_fluid_system(scheme, (1.0, 0.5), 1005.0, nothing;
                                                   shifting_technique=tvf)
                structure_system = create_structure_system(structure_type, nothing;
                                                           monaghan_kajtar=true)
                fluid, structure, arrays, semi,
                ode = initialize(fluid_system, structure_system)
                v_fluid, u_fluid, v_structure, u_structure = arrays

                # A zero transport velocity gives zero TVF tensors. Only the physical
                # repulsion remains; the old boundary dispatch applied it twice.
                fluid.cache.delta_v .= 0
                dv_fluid = zero(v_fluid)
                TrixiParticles.interact!(dv_fluid, v_fluid, u_fluid, v_structure,
                                         u_structure, fluid, structure, semi)
                @test dv_fluid[1:2, 1] ≈ repulsion

                TrixiParticles.update_shifting!(fluid, tvf, v_fluid, u_fluid,
                                                ode.u0.x[1], ode.u0.x[2], semi)
                # MK gives rho_s=m_s=1000, so V_s=1. Unit pressures select the
                # background-pressure operator instead of the physical repulsion.
                # C=2*m_s/(rho_f*rho_s) for WCSPH and (V_f^2+V_s^2)/m_f for EDAC.
                volume_term = ((1000.0 / 1005.0)^2 + 1.0) / 1000.0
                expected_shift = -1000.0 / (8 * sound_speed) *
                                 (scheme == "WCSPH" ? 2 / 1005.0 : volume_term) * grad_f
                @test TrixiParticles.delta_v(fluid, 1) ≈ expected_shift

                if structure_type === TotalLagrangianSPHSystem
                    # The nonzero transport velocity must not alter the physical
                    # structural load, F_s=-m_f*a_f^physical.
                    _, force_structure = pair_forces(fluid, structure, arrays, semi)
                    @test force_structure ≈ -fluid.mass[1] * repulsion
                end
            end

            @testset "Corrected transport operator does not use an elastic kernel" begin
                fluid_system = create_fluid_system("WCSPH", (1.0, 0.5), 1005.0, nothing;
                                                   correction=KernelCorrection(),
                                                   shifting_technique=tvf)
                structure_system = create_structure_system(TotalLagrangianSPHSystem,
                                                           nothing;
                                                           monaghan_kajtar=true,
                                                           structure_smoothing_kernel=WendlandC2Kernel{2}(),
                                                           structure_smoothing_length=0.4)
                fluid, structure, arrays, semi,
                _ = initialize(fluid_system, structure_system)
                fluid.cache.delta_v .= [0.4, -0.3]

                # Independently evaluate the corrected fluid gradient from its updated
                # single-pair neighborhood. The MK particle has no hydrodynamic kernel,
                # and r=1.5 is outside the elastic kernel's support of 2*0.4.
                gamma_f = fluid_density / 1005.0 * 10 / (7pi) + 5 / (112pi)
                dw_gamma_f = grad_f / gamma_f
                grad_corrected = (grad_f - 5 / (112pi) * dw_gamma_f) / gamma_f
                tensor_force = -fluid.mass[1] * SVector(1.0, 0.5) *
                               dot(SVector(0.4, -0.3), grad_corrected)
                force_fluid, force_structure = pair_forces(fluid, structure, arrays, semi)
                @test force_fluid ≈ fluid.mass[1] * repulsion + tensor_force
                @test force_structure ≈ -fluid.mass[1] * repulsion
            end
        end
    end
end
