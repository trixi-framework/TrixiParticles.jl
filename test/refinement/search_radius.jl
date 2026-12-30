@testset verbose=true "Search Radius" begin
    smoothing_kernel = WendlandC2Kernel{2}()
    sound_speed = 10.0
    reference_density = 1000.0
    state_equation = StateEquationCole(; sound_speed, reference_density, exponent=7)
    max_spacing = 0.1
    max_mass_factor = 1.05
    refinement = TrixiParticles.ParticleRefinement(; spacing_ratio=1.2, min_spacing=0.05,
                                                   max_spacing, reference_density,
                                                   max_mass_factor)

    # The default update strategy does not support inactive particles
    grid_nhs = GridNeighborhoodSearch{2}(update_strategy=SerialUpdate())

    function create_systems(particle_spacing; smoothing_length=1.2 * particle_spacing,
                            wall_smoothing_length=1.2 * particle_spacing)
        tank = RectangularTank(particle_spacing, (0.5, 0.5), (1.0, 1.0),
                               reference_density; n_layers=3)
        # Initial fluid may be coarser than max_spacing, but the spatial criterion
        # requires the wall spacing to be within the refinement range.
        wall = RectangularTank(max_spacing, (0.5, 0.5), (1.0, 1.0),
                               reference_density; n_layers=3).boundary

        # The wall uses a smaller compact support than the coarsest fluid particles
        boundary_model = BoundaryModelDummyParticles(wall.density,
                                                     wall.mass,
                                                     AdamiPressureExtrapolation(),
                                                     smoothing_kernel,
                                                     wall_smoothing_length;
                                                     state_equation)

        fluid_system = EntropicallyDampedSPHSystem(tank.fluid; smoothing_kernel,
                                                   smoothing_length, sound_speed,
                                                   particle_refinement=refinement,
                                                   buffer_size=4)
        boundary_system = WallBoundarySystem(wall, boundary_model)

        return fluid_system, boundary_system
    end

    # The search radius of all searches involving `fluid_system`
    function search_radii(fluid_system, boundary_system, semi)
        pairs = ((fluid_system, fluid_system), (fluid_system, boundary_system),
                 (boundary_system, fluid_system))

        return map(pairs) do (system, neighbor)
            nhs = TrixiParticles.get_neighborhood_search(system, neighbor, semi)
            return PointNeighbors.search_radius(nhs)
        end
    end

    # Smoothing length of a particle with `max_mass_factor` times the reference mass
    # at `max_spacing`. The `smoothing_length_factor` of the refinement is 1.2.
    h_max = 1.2 * max_mass_factor^(1 / 2) * max_spacing

    setups = [
        # The coarsest particles after splitting determine the search radius
        ("Initial Spacing `max_spacing`", max_spacing, 2 * h_max),
        # The initial particles are coarser than all particles after splitting,
        # so they determine the search radius.
        ("Initial Spacing Above Maximum", 0.125, 2 * 1.2 * 0.125)
    ]

    @testset verbose=true "$name, $(nameof(handler))" for (name, particle_spacing,
                                                           expected_radius) in setups,
                                                          handler in (SharedNHSHandler,
                                                           PairsNHSHandler)

        fluid_system, boundary_system = create_systems(particle_spacing)

        # A neighborhood search with a too small search radius would emit a warning
        semi = @test_logs Semidiscretization(fluid_system, boundary_system;
                                             neighborhood_search=grid_nhs,
                                             neighborhood_search_handler=handler,
                                             parallelization_backend=SerialBackend())
        ode = semidiscretize(semi, (0.0, 0.1))
        v_ode, u_ode = ode.u0.x
        (; semi) = ode.p
        fluid_system, boundary_system = semi.systems

        # The search radius of a `PairsNHSHandler` search is exactly the required one.
        # The `SharedNHSHandler` shares the search for the wall particles between all
        # systems, so the wall -> fluid search can have a larger radius.
        function test_radii()
            radii = search_radii(fluid_system, boundary_system, semi)
            @test radii[1] ≈ expected_radius
            @test radii[2] ≈ expected_radius
            if handler === SharedNHSHandler
                @test radii[3] >= expected_radius || radii[3] ≈ expected_radius
            else
                @test radii[3] ≈ expected_radius
            end
        end

        @testset "Initialization" begin
            test_radii()
        end

        # Resizing recreates the neighborhood searches and must keep their search radius
        @testset "After Resizing" begin
            TrixiParticles.resize_systems!(v_ode, u_ode, semi,
                                           [nparticles(fluid_system) + 7,
                                               nparticles(boundary_system)])

            test_radii()
        end
    end

    @testset verbose=true "Warning for Too Large Smoothing Length" begin
        # The constructors only accept `smoothing_length = smoothing_length_factor *
        # particle_spacing`, which the search radius always covers. A smoothing length
        # that grows beyond it after the creation of the searches is not covered.
        fluid_system, boundary_system = create_systems(max_spacing)

        semi = @test_logs Semidiscretization(fluid_system, boundary_system;
                                             neighborhood_search=grid_nhs,
                                             parallelization_backend=SerialBackend())
        TrixiParticles.smoothing_length(semi.systems[1])[1] = 2 * max_spacing

        @test_logs (:warn, r"but particle refinement requires at least") match_mode=:any TrixiParticles.check_refinement_setup(semi)
    end

    @testset verbose=true "Second Fluid" begin
        # The second fluid is next to the tank and has the smoothing length
        # `1.2 * 0.05 = 0.06`, which is smaller than the one of the coarsest refined
        # fluid particles.
        second_spacing = 0.05
        second_fluid = RectangularShape(second_spacing, (4, 4), (1.5, 0.1);
                                        density=reference_density)

        function second_fluid_system(; kwargs...)
            return WeaklyCompressibleSPHSystem(second_fluid; smoothing_kernel,
                                               smoothing_length=1.2 * second_spacing,
                                               state_equation,
                                               density_calculator=ContinuityDensity(),
                                               kwargs...)
        end

        second_setups = [
            ("Without Refinement", () -> second_fluid_system()),
            # Both fluids have variable smoothing lengths, which must not call
            # `compact_support` recursively.
            ("With Refinement",
             () -> second_fluid_system(particle_refinement=refinement, buffer_size=4))
        ]

        @testset verbose=true "$name" for (name, create_second_system) in second_setups
            fluid_system, boundary_system = create_systems(max_spacing)

            # The search of the second fluid would be too small without the refined
            # neighbor, which would emit a warning.
            semi = @test_logs Semidiscretization(fluid_system, boundary_system,
                                                 create_second_system();
                                                 neighborhood_search=grid_nhs,
                                                 parallelization_backend=SerialBackend())
            fluid_system, _, second_system = semi.systems

            # Pairs of both fluids interact within the larger compact support
            for (system, neighbor) in ((second_system, fluid_system),
                 (fluid_system, second_system))
                nhs = TrixiParticles.get_neighborhood_search(system, neighbor, semi)
                @test PointNeighbors.search_radius(nhs) ≈ 2 * h_max
            end
        end

        @testset verbose=true "Coarser Fluid Without Refinement" begin
            # The smoothing length `1.2 * 0.15 = 0.18` of the second fluid is larger than
            # the one of the coarsest refined fluid particles, so it determines the search
            # radius in both directions.
            coarse_spacing = 0.15
            coarse_fluid = RectangularShape(coarse_spacing, (3, 3), (1.5, 0.1);
                                            density=reference_density)
            coarse_system = WeaklyCompressibleSPHSystem(coarse_fluid; smoothing_kernel,
                                                        smoothing_length=1.2 *
                                                                         coarse_spacing,
                                                        state_equation,
                                                        density_calculator=ContinuityDensity())
            fluid_system, boundary_system = create_systems(max_spacing)

            semi = @test_logs Semidiscretization(fluid_system, boundary_system,
                                                 coarse_system;
                                                 neighborhood_search=grid_nhs,
                                                 neighborhood_search_handler=PairsNHSHandler,
                                                 parallelization_backend=SerialBackend())
            fluid_system, _, coarse_system = semi.systems

            for (system, neighbor) in ((coarse_system, fluid_system),
                 (fluid_system, coarse_system))
                nhs = TrixiParticles.get_neighborhood_search(system, neighbor, semi)
                @test PointNeighbors.search_radius(nhs) ≈ 2 * 1.2 * coarse_spacing
            end
        end

        @testset "Self-Interaction Without Refinement" begin
            fluid_system, boundary_system = create_systems(max_spacing)
            semi = Semidiscretization(fluid_system, boundary_system, second_fluid_system();
                                      neighborhood_search=grid_nhs,
                                      neighborhood_search_handler=PairsNHSHandler,
                                      parallelization_backend=SerialBackend())
            second_system = semi.systems[3]

            # The searches between systems without refinement are unchanged
            nhs = TrixiParticles.get_neighborhood_search(second_system, second_system, semi)
            @test PointNeighbors.search_radius(nhs) ≈ 2 * 1.2 * second_spacing
        end
    end

    @testset verbose=true "Wall With a Larger Smoothing Length" begin
        # The smoothing length of the wall model is larger than the one of the coarsest
        # refined fluid particles, so it determines the search radius in both directions
        wall_smoothing_length = 2 * h_max
        fluid_system, boundary_system = create_systems(max_spacing; wall_smoothing_length)

        semi = @test_logs Semidiscretization(fluid_system, boundary_system;
                                             neighborhood_search=grid_nhs,
                                             neighborhood_search_handler=PairsNHSHandler,
                                             parallelization_backend=SerialBackend())
        fluid_system, boundary_system = semi.systems

        for (system, neighbor) in ((boundary_system, fluid_system),
             (fluid_system, boundary_system))
            nhs = TrixiParticles.get_neighborhood_search(system, neighbor, semi)
            @test PointNeighbors.search_radius(nhs) ≈ 2 * wall_smoothing_length
        end

        # The fluid self-interaction doesn't depend on the wall
        nhs = TrixiParticles.get_neighborhood_search(fluid_system, fluid_system, semi)
        @test PointNeighbors.search_radius(nhs) ≈ 2 * h_max
    end

    @testset verbose=true "`Float32`" begin
        # The search radius keeps the element type of the system
        refinement32 = TrixiParticles.ParticleRefinement(; spacing_ratio=1.2f0,
                                                         min_spacing=0.05f0,
                                                         max_spacing=0.1f0,
                                                         reference_density=1000.0f0,
                                                         max_mass_factor=1.05f0)
        fluid = RectangularShape(0.1f0, (4, 4), (0.0f0, 0.0f0), density=1000.0f0)
        fluid_system = EntropicallyDampedSPHSystem(fluid; smoothing_kernel,
                                                   smoothing_length=0.12f0,
                                                   sound_speed=10.0f0,
                                                   particle_refinement=refinement32)

        @test TrixiParticles.max_smoothing_length(fluid_system) isa Float32
        @test TrixiParticles.compact_support(fluid_system, fluid_system) isa Float32
    end

    @testset verbose=true "Open Boundary" begin
        # The open boundary particles are finer than the coarsest fluid particles.
        # They start with the smoothing length `1.2 * 0.05 = 0.06`.
        open_boundary_spacing = 0.05
        boundary_zone = BoundaryZone(; boundary_face=([0.0, 0.0], [0.0, 0.5]),
                                     face_normal=[1.0, 0.0], boundary_type=InFlow(),
                                     open_boundary_layers=5, density=reference_density,
                                     particle_spacing=open_boundary_spacing)

        function wcsph_system(fluid)
            return WeaklyCompressibleSPHSystem(fluid; smoothing_kernel,
                                               smoothing_length=1.2 * max_spacing,
                                               state_equation,
                                               density_calculator=ContinuityDensity(),
                                               particle_refinement=refinement,
                                               buffer_size=4)
        end

        function edac_system(fluid)
            return EntropicallyDampedSPHSystem(fluid; smoothing_kernel,
                                               smoothing_length=1.2 * max_spacing,
                                               sound_speed,
                                               density_calculator=ContinuityDensity(),
                                               particle_refinement=refinement,
                                               buffer_size=4)
        end

        # One fluid particle next to the open boundary with the smoothing length
        # `1.2 * max_spacing = 0.12`. The closest open boundary particles are at
        # (-0.025, 0.225) and (-0.025, 0.275).
        function create_open_boundary_systems(position; create_fluid_system=wcsph_system)
            fluid = InitialCondition(; coordinates=reshape(position, 2, 1),
                                     velocity=[1.0; 0.0;;], density=reference_density,
                                     particle_spacing=max_spacing)
            fluid_system = create_fluid_system(fluid)
            open_boundary = OpenBoundarySystem(boundary_zone; fluid_system,
                                               buffer_size=4,
                                               boundary_model=BoundaryModelDynamicalPressureZhang())

            return fluid_system, open_boundary
        end

        function semidiscretize_open_boundary(fluid_system, open_boundary)
            semi = @test_logs Semidiscretization(fluid_system, open_boundary;
                                                 neighborhood_search=grid_nhs,
                                                 parallelization_backend=SerialBackend())
            ode = semidiscretize(semi, (0.0, 0.1))

            return ode.u0.x..., ode.p.semi
        end

        @testset "Search Radius" begin
            v_ode, u_ode,
            semi = semidiscretize_open_boundary(create_open_boundary_systems([0.175, 0.25])...)
            fluid_system, open_boundary = semi.systems

            nhs = TrixiParticles.get_neighborhood_search(open_boundary, fluid_system, semi)
            @test PointNeighbors.search_radius(nhs) ≈ 2 * h_max

            # The explicit search radius of the mirroring around the ghost nodes
            @test TrixiParticles.compact_support(open_boundary, fluid_system, 1) ≈
                  2 * h_max

            # The free-surface region of the open boundary still uses the support of the
            # open boundary particles
            @test TrixiParticles.compact_support(open_boundary, open_boundary, 1) ≈
                  2 * 1.2 * open_boundary_spacing
        end

        @testset "Open Boundary Coarser Than `max_spacing`" begin
            function create_systems_with_zone_spacing(zone_spacing)
                zone = BoundaryZone(; boundary_face=([0.0, 0.0], [0.0, 0.5]),
                                    face_normal=[1.0, 0.0], boundary_type=InFlow(),
                                    open_boundary_layers=5, density=reference_density,
                                    particle_spacing=zone_spacing)
                fluid = InitialCondition(; coordinates=[0.175; 0.25;;],
                                         velocity=[1.0; 0.0;;],
                                         density=reference_density,
                                         particle_spacing=max_spacing)
                fluid_system = wcsph_system(fluid)
                open_boundary = OpenBoundarySystem(zone; fluid_system, buffer_size=4,
                                                   boundary_model=BoundaryModelDynamicalPressureZhang())

                return fluid_system, open_boundary
            end

            # The mirroring queries the fluid with the support of the open boundary,
            # which would exceed the search radius of the grid
            @test_throws ArgumentError("the open boundary has the particle spacing 0.125, " *
                                       "which is larger than the `max_spacing` 0.1 of the " *
                                       "particle refinement of its fluid system. The " *
                                       "neighborhood searches are created with a search " *
                                       "radius from `max_spacing` and would miss " *
                                       "neighbors of the open boundary. Use an open " *
                                       "boundary with a particle spacing of at most " *
                                       "`max_spacing`.") Semidiscretization(create_systems_with_zone_spacing(0.125)...;
                                                                            neighborhood_search=grid_nhs,
                                                                            parallelization_backend=SerialBackend())

            # An open boundary with exactly `max_spacing` is accepted
            @test_nowarn Semidiscretization(create_systems_with_zone_spacing(max_spacing)...;
                                            neighborhood_search=grid_nhs,
                                            parallelization_backend=SerialBackend())
        end

        # The open boundary uses the average smoothing length of a pair. A pair can be
        # inside of the support of the fluid particle, but outside of the average support.
        function open_boundary_dv(position, create_fluid_system)
            systems = create_open_boundary_systems(position; create_fluid_system)
            v_ode, u_ode, semi = semidiscretize_open_boundary(systems...)
            fluid_system, open_boundary = semi.systems

            dv = zeros(size(TrixiParticles.wrap_v(v_ode, open_boundary, semi)))
            TrixiParticles.interact!(dv, TrixiParticles.wrap_v(v_ode, open_boundary, semi),
                                     TrixiParticles.wrap_u(u_ode, open_boundary, semi),
                                     TrixiParticles.wrap_v(v_ode, fluid_system, semi),
                                     TrixiParticles.wrap_u(u_ode, fluid_system, semi),
                                     open_boundary, fluid_system, semi)

            return dv
        end

        # EDAC also computes the pressure evolution of the open boundary particles
        @testset "Pair Outside of the Average Support With $name" for (name,
                                                                       create_fluid_system) in
                                                                      (("WCSPH",
                                                                        wcsph_system),
                                                                       ("EDAC",
                                                                        edac_system))
            # The distance to the closest open boundary particles is about 0.2016.
            # This is inside of the fluid support `2 * 0.12 = 0.24`, but outside of the
            # average support `2 * (0.06 + 0.12) / 2 = 0.18`.
            @test iszero(open_boundary_dv([0.175, 0.25], create_fluid_system))

            # Inside of the average support, the fluid particle contributes
            dv = open_boundary_dv([0.125, 0.25], create_fluid_system)
            @test !iszero(dv)
            @test all(isfinite, dv)
        end
    end

    @testset verbose=true "Variable Smoothing Length Pair Filtering" begin
        # Two fluid particles 0.15 apart; search radius is `2 * 0.12 = 0.24`.
        # With `h_a = h_b = 0.07`, the larger compact support is `0.14 < 0.15` -> skipped.
        # With `h_a = 0.07, h_b = 0.08`, `2 * max(h_a, h_b) = 0.16 >= 0.15` -> visited.
        fluid_ic = InitialCondition(; coordinates=[0.0 0.15; 0.0 0.0],
                                    mass=[0.5, 0.5], density=[1000.0, 1000.0],
                                    particle_spacing=0.1)
        fluid_system = EntropicallyDampedSPHSystem(fluid_ic; smoothing_kernel,
                                                   smoothing_length=0.12, sound_speed,
                                                   particle_refinement=refinement,
                                                   buffer_size=2)
        wall_ic = InitialCondition(; coordinates=[0.15; 0.0;;], mass=[0.5],
                                   density=[1000.0], particle_spacing=0.1)
        wall_model = BoundaryModelMonaghanKajtar(0.1, 0.1, 0.1, 0.1)
        wall_system = WallBoundarySystem(wall_ic, wall_model)

        # Fluid-fluid pair filtering
        semi_fluid = Semidiscretization(fluid_system; neighborhood_search=grid_nhs,
                                        parallelization_backend=SerialBackend())
        v_ode, u_ode = semidiscretize(semi_fluid, (0.0, 0.0)).u0.x
        TrixiParticles.update_nhs!(semi_fluid, u_ode)
        u_fluid = TrixiParticles.wrap_u(u_ode, fluid_system, semi_fluid)
        fluid_coords = TrixiParticles.current_coordinates(u_fluid, fluid_system)

        function count_neighbors(system, neighbor_system, system_coords, neighbor_coords,
                                 semi;
                                 points=TrixiParticles.each_integrated_particle(system))
            counts = zeros(Int, length(points))
            TrixiParticles.foreach_point_neighbor(system, neighbor_system, system_coords,
                                                  neighbor_coords, semi;
                                                  points) do particle, _, _, _
                counts[particle] += 1
            end
            return counts
        end

        TrixiParticles.set_particle_smoothing_length!(fluid_system, 1, 0.07)
        TrixiParticles.set_particle_smoothing_length!(fluid_system, 2, 0.07)
        @test count_neighbors(fluid_system, fluid_system, fluid_coords, fluid_coords,
                              semi_fluid) == [1, 1]

        TrixiParticles.set_particle_smoothing_length!(fluid_system, 2, 0.08)
        @test count_neighbors(fluid_system, fluid_system, fluid_coords, fluid_coords,
                              semi_fluid) == [2, 2]

        # Monaghan-Kajtar wall-fluid pair filtering
        fluid_one = InitialCondition(; coordinates=[0.0; 0.0;;], mass=[0.5],
                                     density=[1000.0], particle_spacing=0.1)
        fluid_system_mk = EntropicallyDampedSPHSystem(fluid_one; smoothing_kernel,
                                                      smoothing_length=0.12, sound_speed,
                                                      particle_refinement=refinement,
                                                      buffer_size=2)
        semi_wall_mk = Semidiscretization(fluid_system_mk, wall_system;
                                          neighborhood_search=grid_nhs,
                                          parallelization_backend=SerialBackend())
        _, u_wall_ode = semidiscretize(semi_wall_mk, (0.0, 0.0)).u0.x
        TrixiParticles.update_nhs!(semi_wall_mk, u_wall_ode)
        fluid_coords_mk = TrixiParticles.current_coordinates(TrixiParticles.wrap_u(u_wall_ode,
                                                                                   fluid_system_mk,
                                                                                   semi_wall_mk),
                                                             fluid_system_mk)
        wall_coords_mk = TrixiParticles.current_coordinates(TrixiParticles.wrap_u(u_wall_ode,
                                                                                  wall_system,
                                                                                  semi_wall_mk),
                                                            wall_system)

        TrixiParticles.set_particle_smoothing_length!(fluid_system_mk, 1, 0.07)
        @test count_neighbors(fluid_system_mk, wall_system, fluid_coords_mk, wall_coords_mk,
                              semi_wall_mk) == [0]

        TrixiParticles.set_particle_smoothing_length!(fluid_system_mk, 1, 0.08)
        @test count_neighbors(fluid_system_mk, wall_system, fluid_coords_mk, wall_coords_mk,
                              semi_wall_mk) == [1]

        # Dummy-particle wall-fluid pair filtering in both loop orders (including
        # mismatched wall/fluid kernels where wall support 3h exceeds fluid support 2h)
        dummy_wall_ic = InitialCondition(; coordinates=[0.18; 0.0;;], mass=[0.5],
                                         density=[1000.0], particle_spacing=0.1)
        dummy_kernel = SchoenbergQuinticSplineKernel{2}()
        dummy_model = BoundaryModelDummyParticles(dummy_wall_ic.density, dummy_wall_ic.mass,
                                                  AdamiPressureExtrapolation(),
                                                  dummy_kernel, 0.07; state_equation)
        dummy_wall = WallBoundarySystem(dummy_wall_ic, dummy_model)
        fluid_system_dummy = EntropicallyDampedSPHSystem(fluid_one; smoothing_kernel,
                                                         smoothing_length=0.12, sound_speed,
                                                         particle_refinement=refinement,
                                                         buffer_size=2)
        semi_dummy = Semidiscretization(fluid_system_dummy, dummy_wall;
                                        neighborhood_search=grid_nhs,
                                        parallelization_backend=SerialBackend())
        _, u_dummy_ode = semidiscretize(semi_dummy, (0.0, 0.0)).u0.x
        TrixiParticles.update_nhs!(semi_dummy, u_dummy_ode)
        fluid_coords_dummy = TrixiParticles.current_coordinates(TrixiParticles.wrap_u(u_dummy_ode,
                                                                                      fluid_system_dummy,
                                                                                      semi_dummy),
                                                                fluid_system_dummy)
        wall_coords_dummy = TrixiParticles.current_coordinates(TrixiParticles.wrap_u(u_dummy_ode,
                                                                                     dummy_wall,
                                                                                     semi_dummy),
                                                               dummy_wall)

        # With h_fluid = 0.07 and h_wall = 0.07, fluid support is 2 * 0.07 = 0.14 < 0.18,
        # while wall support is 3 * 0.07 = 0.21 >= 0.18 -> visited in both loop orders.
        TrixiParticles.set_particle_smoothing_length!(fluid_system_dummy, 1, 0.07)
        @test count_neighbors(fluid_system_dummy, dummy_wall, fluid_coords_dummy,
                              wall_coords_dummy, semi_dummy) == [1]
        @test count_neighbors(dummy_wall, fluid_system_dummy, wall_coords_dummy,
                              fluid_coords_dummy, semi_dummy;
                              points=TrixiParticles.eachparticle(dummy_wall)) == [1]
    end
end
