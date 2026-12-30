@testset verbose=true "Open Boundary" begin
    smoothing_kernel = WendlandC2Kernel{2}()
    sound_speed = 10.0
    reference_density = 1000.0
    max_spacing = 0.1
    open_boundary_spacing = 0.05
    refinement = TrixiParticles.ParticleRefinement(; spacing_ratio=1.2, min_spacing=0.05,
                                                   max_spacing, reference_density)

    # The default update strategy does not support inactive particles
    neighborhood_search = GridNeighborhoodSearch{2}(update_strategy=SerialUpdate())

    # The fluid is right of the face at `x = 0`, the inflow zone left of it
    fluid = RectangularShape(max_spacing, (5, 5), (0.0, 0.0); density=reference_density)
    boundary_zone = BoundaryZone(; boundary_face=([0.0, 0.0], [0.0, 0.5]),
                                 face_normal=[1.0, 0.0], boundary_type=InFlow(),
                                 open_boundary_layers=5, density=reference_density,
                                 particle_spacing=open_boundary_spacing)

    function create_systems(; particle_refinement=refinement,
                            boundary_model=BoundaryModelDynamicalPressureZhang())
        fluid_system = EntropicallyDampedSPHSystem(fluid; smoothing_kernel,
                                                   smoothing_length=1.2 * max_spacing,
                                                   sound_speed,
                                                   density_calculator=ContinuityDensity(),
                                                   particle_refinement, buffer_size=4)
        open_boundary = OpenBoundarySystem(boundary_zone; fluid_system, buffer_size=4,
                                           boundary_model)

        return fluid_system, open_boundary
    end

    @testset verbose=true "Smoothing Length" begin
        # Without refinement, the open boundary uses the smoothing length of the fluid
        _, open_boundary = create_systems(particle_refinement=nothing)
        @test !TrixiParticles.has_variable_smoothing_length(open_boundary)
        @test TrixiParticles.smoothing_length(open_boundary, 1) == 1.2 * max_spacing

        # With refinement, every open boundary particle has the smoothing length
        # of the spacing of the boundary zone
        _, open_boundary = create_systems()
        @test TrixiParticles.has_variable_smoothing_length(open_boundary)
        @test TrixiParticles.smoothing_length(open_boundary) isa Vector
        @test all(==(1.2 * open_boundary_spacing),
                  TrixiParticles.smoothing_length(open_boundary))
        @test TrixiParticles.initial_smoothing_length(open_boundary) ≈
              1.2 * open_boundary_spacing
    end

    @testset verbose=true "Particle Spacing" begin
        # Without refinement, the spacing of the boundary zone
        _, open_boundary = create_systems(particle_refinement=nothing)
        @test TrixiParticles.particle_spacing(open_boundary, 1) == open_boundary_spacing

        # With refinement, the spacing follows from the mass of the particle
        _, open_boundary = create_systems()
        @test TrixiParticles.particle_spacing(open_boundary, 1) ≈ open_boundary_spacing
        open_boundary.mass[1] *= 4
        @test TrixiParticles.particle_spacing(open_boundary, 1) ≈ 2 * open_boundary_spacing
    end

    # The mass of a recycled particle is reset for all boundary models
    boundary_models = (BoundaryModelDynamicalPressureZhang(),
                       BoundaryModelMirroringTafuni(; mirror_method=ZerothOrderMirroring()))
    @testset verbose=true "Particle Transfer: $(nameof(typeof(boundary_model)))" for boundary_model in
                                                                                     boundary_models

        semi = Semidiscretization(create_systems(; boundary_model)...; neighborhood_search,
                                  parallelization_backend=SerialBackend())
        ode = semidiscretize(semi, (0.0, 0.1))
        v_ode, u_ode = ode.u0.x
        semi = ode.p.semi
        fluid_system, open_boundary = semi.systems

        v = TrixiParticles.wrap_v(v_ode, open_boundary, semi)
        u = TrixiParticles.wrap_u(u_ode, open_boundary, semi)
        u_fluid = TrixiParticles.wrap_u(u_ode, fluid_system, semi)

        n_fluid = nparticles(fluid)
        fluid_mass = reference_density * max_spacing^2

        # An open boundary particle that carries the smoothing length of a coarse fluid
        # particle (e.g., after leaving the fluid domain in a bidirectional zone)
        # enters the fluid domain
        inflow_particle = 1
        TrixiParticles.set_particle_smoothing_length!(open_boundary, inflow_particle,
                                                      1.2 * max_spacing)
        # ... and its mass
        open_boundary.mass[inflow_particle] = fluid_mass
        u[:, inflow_particle] .= (0.01, 0.25)

        # A fluid particle enters the boundary zone
        outflow_particle = 1
        TrixiParticles.set_particle_position!(u_fluid, fluid_system, outflow_particle,
                                              (-0.01, 0.05))

        TrixiParticles.check_domain!(open_boundary, v, u, v_ode, u_ode, semi)

        # The open boundary particle became the first free fluid particle
        new_fluid_particle = n_fluid + 1
        @test fluid_system.buffer.active_particle[new_fluid_particle]
        # (the new fluid particle keeps the mass and the smoothing length it carries)
        @test fluid_system.mass[new_fluid_particle] ≈ fluid_mass
        @test TrixiParticles.smoothing_length(fluid_system, new_fluid_particle) ≈
              1.2 * max_spacing

        # Its target spacing follows from its mass, not from the values of the buffer slot
        @test fluid_system.cache.target_spacing[new_fluid_particle] ≈ max_spacing
        @test !fluid_system.cache.is_fixed[new_fluid_particle]

        # The open boundary particle is reset to the back of the zone with the smoothing
        # length and the mass of the zone
        @test open_boundary.buffer.active_particle[inflow_particle]
        @test TrixiParticles.smoothing_length(open_boundary, inflow_particle) ≈
              1.2 * open_boundary_spacing
        density = TrixiParticles.current_density(v, open_boundary, inflow_particle)
        @test open_boundary.mass[inflow_particle] ≈ density * open_boundary_spacing^2

        # The fluid particle became the first free open boundary particle
        @test !fluid_system.buffer.active_particle[outflow_particle]
        new_boundary_particle = nparticles(boundary_zone.initial_condition) + 1
        @test open_boundary.buffer.active_particle[new_boundary_particle]
        @test open_boundary.mass[new_boundary_particle] ≈ fluid_mass
        @test TrixiParticles.smoothing_length(open_boundary, new_boundary_particle) ≈
              1.2 * max_spacing
    end

    @testset verbose=true "Search Radius" begin
        fluid_system, open_boundary = create_systems()

        # A wall with a smaller smoothing length than the fluid
        wall = RectangularShape(open_boundary_spacing, (5, 2), (0.0, -0.2);
                                density=reference_density)
        wall_model = BoundaryModelDummyParticles(wall.density, wall.mass,
                                                 AdamiPressureExtrapolation(),
                                                 smoothing_kernel,
                                                 1.2 * open_boundary_spacing)
        wall_system = WallBoundarySystem(wall, wall_model)

        # Open boundary particles can carry the smoothing length of a coarse fluid particle,
        # so they find all pairs that interact within the support of their average
        # with the walls. The support of the fluid is the largest one.
        support_initial = 2 * 1.2 * open_boundary_spacing
        support_fluid = TrixiParticles.search_compact_support(fluid_system)
        @test support_fluid > support_initial
        @test TrixiParticles.compact_support(open_boundary, wall_system) ≈ support_fluid
        @test TrixiParticles.compact_support(open_boundary, fluid_system) ≈ support_fluid

        # The initial smoothing length without a neighbor
        @test TrixiParticles.compact_support(open_boundary, wall_system, 1) ≈
              support_initial

        # Without refinement, nothing changes
        fluid_system, open_boundary = create_systems(particle_refinement=nothing)
        @test TrixiParticles.compact_support(open_boundary, wall_system) ==
              TrixiParticles.search_compact_support(open_boundary)
    end

    @testset verbose=true "Pair Smoothing Length" begin
        fluid_system, open_boundary = create_systems()
        h_fluid = TrixiParticles.smoothing_length(fluid_system, 1)
        TrixiParticles.set_particle_smoothing_length!(open_boundary, 1, 1.5 * h_fluid)

        h_ab = TrixiParticles.pair_average_smoothing_length(open_boundary, fluid_system,
                                                            1, 1)
        @test h_ab == (1.5 * h_fluid + h_fluid) / 2
        @test TrixiParticles.open_boundary_pair_smoothing_length(open_boundary,
                                                                 fluid_system, 1, 1) ==
              h_ab
        @test TrixiParticles.average_smoothing_length(1.0f0, 2.0f0) isa Float32
    end

    @testset verbose=true "Free-Surface Ramp" begin
        # With shifting, the zone must be at least two compact supports wide (0.48 here)
        fluid_system = EntropicallyDampedSPHSystem(fluid; smoothing_kernel,
                                                   smoothing_length=1.2 * max_spacing,
                                                   sound_speed,
                                                   density_calculator=ContinuityDensity(),
                                                   shifting_technique=ParticleShiftingTechnique(),
                                                   particle_refinement=refinement,
                                                   buffer_size=4)
        zone = BoundaryZone(; boundary_face=([0.0, 0.0], [0.0, 0.5]),
                            face_normal=[1.0, 0.0], boundary_type=InFlow(),
                            open_boundary_layers=12, density=reference_density,
                            particle_spacing=open_boundary_spacing)
        open_boundary = OpenBoundarySystem(zone; fluid_system, buffer_size=4,
                                           boundary_model=BoundaryModelDynamicalPressureZhang())
        semi = Semidiscretization(fluid_system, open_boundary; neighborhood_search,
                                  parallelization_backend=SerialBackend())
        ode = semidiscretize(semi, (0.0, 0.1))
        v_ode, u_ode = ode.u0.x
        semi = ode.p.semi
        fluid_system, open_boundary = semi.systems
        u = TrixiParticles.wrap_u(u_ode, open_boundary, semi)

        # The free surface is at `x = -0.6`. The ramp is behind the free-surface region
        # (one support, 0.12, from the free surface): use 0.18 from the free surface
        particle = 1
        u[:, particle] .= (-0.42, 0.25)
        ramp(h) = begin
            TrixiParticles.set_particle_smoothing_length!(open_boundary, particle, h)
            open_boundary.cache.delta_v .= 1.0
            TrixiParticles.modify_shifting_at_free_surfaces!(open_boundary, u, semi)
            open_boundary.cache.delta_v[1]
        end
        weight = ramp(1.2 * open_boundary_spacing)
        @test 0 < weight < 1

        # The weight does not depend on the smoothing length that the particle carries
        @test ramp(1.2 * max_spacing) == weight
    end

    @testset verbose=true "Mirroring with Variable Smoothing Lengths" begin
        boundary_model = BoundaryModelMirroringTafuni(;
                                                      mirror_method=ZerothOrderMirroring())
        semi = Semidiscretization(create_systems(; boundary_model)...; neighborhood_search,
                                  parallelization_backend=SerialBackend())
        ode = semidiscretize(semi, (0.0, 0.1))
        v_ode, u_ode = ode.u0.x
        semi = ode.p.semi
        fluid_system, open_boundary = semi.systems

        v_fluid = TrixiParticles.wrap_v(v_ode, fluid_system, semi)
        u_fluid = TrixiParticles.wrap_u(u_ode, fluid_system, semi)
        v = TrixiParticles.wrap_v(v_ode, open_boundary, semi)
        u = TrixiParticles.wrap_u(u_ode, open_boundary, semi)

        # Different pressures and smoothing lengths of the fluid particles
        n_fluid = nparticles(fluid)
        for particle in 1:n_fluid
            TrixiParticles.set_particle_pressure!(v_fluid, fluid_system, particle,
                                                  100.0 * particle)
            TrixiParticles.set_particle_smoothing_length!(fluid_system, particle,
                                                          (1.0 + 0.01 * particle) * 1.2 *
                                                          open_boundary_spacing)
        end

        # The open boundary particle carries a larger smoothing length. The search radius
        # of the ghost node must include all pairs within the compact support
        # of the average smoothing length.
        particle = 1
        h_a = 1.2 * max_spacing
        TrixiParticles.set_particle_smoothing_length!(open_boundary, particle, h_a)

        TrixiParticles.update_nhs!(semi, u_ode)
        TrixiParticles.update_boundary_quantities!(open_boundary, boundary_model, v, u,
                                                   v_ode, u_ode, semi, 0.0)

        # Direct sum over all fluid particles at the ghost node
        zone = TrixiParticles.current_boundary_zone(open_boundary, particle)
        coords = TrixiParticles.current_coords(u, open_boundary, particle)
        ghost_node = TrixiParticles.mirror_position(coords, zone)
        shepard = 0.0
        pressure = 0.0
        for neighbor in 1:n_fluid
            distance = norm(ghost_node -
                            TrixiParticles.current_coords(u_fluid, fluid_system, neighbor))
            h_ab = (h_a + TrixiParticles.smoothing_length(fluid_system, neighbor)) / 2
            volume = TrixiParticles.hydrodynamic_mass(fluid_system, neighbor) /
                     TrixiParticles.current_density(v_fluid, fluid_system, neighbor)
            W_ab = TrixiParticles.kernel(smoothing_kernel, distance, h_ab)
            shepard += volume * W_ab
            pressure += TrixiParticles.current_pressure(v_fluid, fluid_system, neighbor) *
                        volume * W_ab
        end

        @test shepard > 0
        @test open_boundary.cache.pressure[particle] ≈ pressure / shepard
    end

    @testset verbose=true "EDAC Pressure Evolution" begin
        fluid_system, open_boundary = create_systems()
        particle = 1
        TrixiParticles.set_particle_smoothing_length!(open_boundary, particle,
                                                      1.2 * max_spacing)

        v_diff = SVector(0.3, 0.1)
        grad_kernel = SVector(1.0, 2.0)
        pos_diff = SVector(-0.1, 0.05)
        distance = norm(pos_diff)
        m_a = m_b = 2.5
        p_a, p_b = 1.0, 3.0
        rho_a, rho_b = 1000.0, 1100.0
        nu = fluid_system.nu_edac

        dv = zeros(3, 1)
        TrixiParticles.pressure_evolution!(dv, open_boundary, fluid_system, v_diff,
                                           grad_kernel, particle, 1, pos_diff, distance,
                                           sound_speed, m_a, m_b, p_a, p_b, rho_a, rho_b,
                                           fluid_system)

        # The form for constant smoothing lengths with the given kernel gradient
        # and the average of both smoothing lengths
        h_ab = (1.2 * max_spacing + TrixiParticles.smoothing_length(fluid_system, 1)) / 2
        volume_term = ((m_a / rho_a)^2 + (m_b / rho_b)^2) / m_a
        eta_a = rho_a * nu
        eta_b = rho_b * nu
        eta_tilde = 2 * eta_a * eta_b / (eta_a + eta_b)
        beta_damping = eta_tilde / (distance^2 + h_ab^2 / 100) * (p_a - p_b)
        damping = volume_term * beta_damping * dot(grad_kernel, pos_diff)
        artificial_eos = m_b * rho_a / rho_b * sound_speed^2 * dot(v_diff, grad_kernel)

        @test dv[1:2] == zeros(2)
        @test dv[3] ≈ artificial_eos + damping
    end

    @testset verbose=true "Interpolate Velocity With More Sample Points Than Boundary Particles" begin
        fluid_ic = InitialCondition(; coordinates=[0.05 0.05; 0.05 0.10],
                                    velocity=[2.0 2.0; 0.0 0.0],
                                    mass=fill(reference_density * max_spacing^2, 2),
                                    density=fill(reference_density, 2),
                                    particle_spacing=max_spacing)
        fluid_system = EntropicallyDampedSPHSystem(fluid_ic; smoothing_kernel,
                                                   smoothing_length=1.2 * max_spacing,
                                                   sound_speed,
                                                   density_calculator=ContinuityDensity(),
                                                   particle_refinement=refinement,
                                                   buffer_size=4)
        sample_points = [0.02 0.04 0.06 0.08; 0.05 0.07 0.08 0.09]
        zone = BoundaryZone(; boundary_face=([0.0, 0.0], [0.0, 0.1]),
                            face_normal=[1.0, 0.0], boundary_type=InFlow(),
                            open_boundary_layers=1, density=reference_density,
                            particle_spacing=open_boundary_spacing,
                            sample_points=sample_points)
        open_boundary = OpenBoundarySystem(zone; fluid_system, buffer_size=0,
                                           boundary_model=BoundaryModelCharacteristicsLastiwka(),
                                           calculate_flow_rate=true)
        @test size(sample_points, 2) > nparticles(open_boundary)

        semi = Semidiscretization(fluid_system, open_boundary; neighborhood_search)
        v_ode, u_ode = semidiscretize(semi, (0.0, 0.01)).u0.x
        TrixiParticles.update_nhs!(semi, u_ode)
        TrixiParticles.interpolate_velocity!(open_boundary, open_boundary.boundary_zones[1],
                                             v_ode, u_ode, semi)
        @test all(i -> open_boundary.boundary_zones[1].cache.sample_velocity[:, i] ≈
                       [2.0, 0.0], axes(sample_points, 2))
    end

    @testset verbose=true "Variable-Spacing Open Boundary" begin
        ic_density = 800.0
        prescribed_density = 1000.0
        max_spacing = 0.02
        min_spacing = 0.01
        h_factor = 1.2

        # User-supplied variable-mass IC in an inflow zone (particles far enough apart
        # that each fluid particle only sees its adjacent open-boundary particle).
        # Includes a third particle outside the boundary zone and non-zero pressures.
        coords_ob = [-0.01 -0.01 -0.5; 0.005 0.205 0.005]
        dx_ob = [min_spacing, max_spacing]
        mass_ob_ic = ic_density .* [min_spacing, max_spacing, max_spacing] .^ 2
        pressure_ob = [10.0, 20.0, 30.0]
        ic_ob = InitialCondition(; coordinates=coords_ob,
                                 velocity=zeros(2, 3),
                                 density=fill(ic_density, 3),
                                 mass=copy(mass_ob_ic),
                                 pressure=copy(pressure_ob),
                                 particle_spacing=max_spacing)

        zone = BoundaryZone(; boundary_face=([0.0, 0.0], [0.0, 0.22]),
                            face_normal=[1.0, 0.0],
                            open_boundary_layers=1,
                            density=prescribed_density,
                            particle_spacing=max_spacing,
                            reference_density=prescribed_density,
                            reference_velocity=(pos, t) -> SVector(1.0, 0.0),
                            initial_condition=ic_ob,
                            boundary_type=InFlow())
        # Outside particle was removed, per-particle pressures were kept, and masses were
        # rescaled to preserve per-particle volumes under the prescribed density
        @test nparticles(zone.initial_condition) == 2
        @test zone.initial_condition.pressure ≈ [10.0, 20.0]
        @test zone.initial_condition.mass ≈ dx_ob .^ 2 .* prescribed_density

        # Non-positive density or mass is rejected
        bad_density_ic = InitialCondition(; coordinates=coords_ob[:, 1:2],
                                          velocity=zeros(2, 2),
                                          density=fill(ic_density, 2),
                                          mass=mass_ob_ic[1:2],
                                          pressure=zeros(2),
                                          particle_spacing=max_spacing)
        bad_density_ic.density[1] = 0.0
        @test_throws ArgumentError BoundaryZone(; boundary_face=([0.0, 0.0], [0.0, 0.22]),
                                                face_normal=[1.0, 0.0],
                                                open_boundary_layers=1,
                                                density=prescribed_density,
                                                particle_spacing=max_spacing,
                                                reference_density=prescribed_density,
                                                initial_condition=bad_density_ic,
                                                boundary_type=InFlow())

        # Fluid particles adjacent to the two open-boundary particles
        coords_fl = [0.005 0.005; 0.005 0.205]
        ic_fl = InitialCondition(; coordinates=coords_fl,
                                 velocity=zeros(2, 2),
                                 density=fill(prescribed_density, 2),
                                 mass=dx_ob .^ 2 .* prescribed_density,
                                 pressure=zeros(2),
                                 particle_spacing=max_spacing)
        refinement = ParticleRefinement(; spacing_ratio=1.2, min_spacing, max_spacing,
                                        smoothing_length_factor=h_factor,
                                        reference_density=prescribed_density,
                                        refinement_criteria=(SpatialRefinementCriterion(),))
        fluid_system = EntropicallyDampedSPHSystem(ic_fl;
                                                   smoothing_kernel=WendlandC2Kernel{2}(),
                                                   smoothing_length=h_factor * max_spacing,
                                                   sound_speed=10.0,
                                                   density_calculator=SummationDensity(),
                                                   buffer_size=4,
                                                   particle_refinement=refinement)

        open_boundary = OpenBoundarySystem(zone; fluid_system,
                                           boundary_model=BoundaryModelCharacteristicsLastiwka(),
                                           buffer_size=4)
        @test TrixiParticles.smoothing_length(open_boundary, 1) ≈ h_factor * min_spacing
        @test TrixiParticles.smoothing_length(open_boundary, 2) ≈ h_factor * max_spacing

        bad_mass_zone = deepcopy(zone)
        bad_mass_zone.initial_condition.mass[1] = 0.0
        @test_throws ArgumentError OpenBoundarySystem(bad_mass_zone; fluid_system,
                                                      boundary_model=BoundaryModelCharacteristicsLastiwka(),
                                                      buffer_size=4)

        nhs = GridNeighborhoodSearch{2}(; update_strategy=SerialUpdate())
        semi = Semidiscretization(fluid_system, open_boundary; neighborhood_search=nhs)
        ode = semidiscretize(semi, (0.0, 0.01))
        v_ode, u_ode = ode.u0.x
        TrixiParticles.update_nhs!(semi, u_ode)
        TrixiParticles.apply_spatial_criterion!(fluid_system, open_boundary, v_ode, u_ode,
                                                semi)
        @test fluid_system.cache.is_fixed[1]
        @test fluid_system.cache.is_fixed[2]
        @test fluid_system.cache.target_spacing[1] ≈ min_spacing
        @test fluid_system.cache.target_spacing[2] ≈ max_spacing

        # Clamping to `[min_spacing, max_spacing]` at both ends
        open_boundary.mass[1] = prescribed_density * (0.5 * min_spacing)^2
        open_boundary.mass[2] = prescribed_density * (2.0 * max_spacing)^2
        fill!(fluid_system.cache.is_fixed, false)
        TrixiParticles.apply_spatial_criterion!(fluid_system, open_boundary, v_ode, u_ode,
                                                semi)
        @test fluid_system.cache.target_spacing[1] ≈ min_spacing
        @test fluid_system.cache.target_spacing[2] ≈ max_spacing

        # Recycling the `min_spacing` open-boundary particle preserves its mass and
        # smoothing length instead of resetting to the zone-wide `max_spacing`
        open_boundary.mass[1] = prescribed_density * min_spacing^2
        u_ob = TrixiParticles.wrap_u(u_ode, open_boundary, semi)
        v_ob = TrixiParticles.wrap_v(v_ode, open_boundary, semi)
        u_fl = TrixiParticles.wrap_u(u_ode, fluid_system, semi)
        v_fl = TrixiParticles.wrap_v(v_ode, fluid_system, semi)
        u_ob[1, 1] = 0.005 # Cross into the fluid domain
        particle_new = fluid_system.buffer.active_particle_count[] + 1
        TrixiParticles.convert_particle!(open_boundary, fluid_system, zone, 1, particle_new,
                                         v_ob, u_ob, v_fl, u_fl, nothing)
        @test open_boundary.mass[1] ≈ prescribed_density * min_spacing^2
        @test TrixiParticles.smoothing_length(open_boundary, 1) ≈ h_factor * min_spacing

        # `Float32` setup preserves `Float32` element type in `smoothing_length`
        ic_ob_f32 = InitialCondition(; coordinates=Float32.(coords_ob[:, 1:2]),
                                     velocity=zeros(Float32, 2, 2),
                                     density=fill(Float32(prescribed_density), 2),
                                     mass=Float32.(dx_ob .^ 2 .* prescribed_density),
                                     pressure=zeros(Float32, 2),
                                     particle_spacing=Float32(max_spacing))
        zone_f32 = BoundaryZone(; boundary_face=(Float32[0.0, 0.0], Float32[0.0, 0.22]),
                                face_normal=Float32[1.0, 0.0],
                                open_boundary_layers=1,
                                density=Float32(prescribed_density),
                                particle_spacing=Float32(max_spacing),
                                reference_density=Float32(prescribed_density),
                                initial_condition=ic_ob_f32,
                                boundary_type=InFlow())
        refinement_f32 = ParticleRefinement(; spacing_ratio=1.2f0,
                                            min_spacing=Float32(min_spacing),
                                            max_spacing=Float32(max_spacing),
                                            smoothing_length_factor=Float32(h_factor),
                                            reference_density=Float32(prescribed_density))
        fluid_f32 = EntropicallyDampedSPHSystem(InitialCondition(;
                                                                 coordinates=Float32.(coords_fl),
                                                                 velocity=zeros(Float32, 2,
                                                                                2),
                                                                 density=fill(Float32(prescribed_density),
                                                                              2),
                                                                 mass=Float32.(dx_ob .^ 2 .*
                                                                               prescribed_density),
                                                                 pressure=zeros(Float32, 2),
                                                                 particle_spacing=Float32(max_spacing));
                                                smoothing_kernel=WendlandC2Kernel{2}(),
                                                smoothing_length=Float32(h_factor *
                                                                         max_spacing),
                                                sound_speed=10.0f0,
                                                density_calculator=SummationDensity(),
                                                buffer_size=4,
                                                particle_refinement=refinement_f32)
        ob_f32 = OpenBoundarySystem(zone_f32; fluid_system=fluid_f32,
                                    boundary_model=BoundaryModelCharacteristicsLastiwka(),
                                    buffer_size=4)
        @test eltype(TrixiParticles.smoothing_length(ob_f32)) == Float32
    end
end
