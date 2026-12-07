@testset verbose=true "Deactivate Out of Bounds Particles" begin
    struct MockSystemOutOfBounds <: TrixiParticles.AbstractSystem{2}
        buffer::TrixiParticles.SystemBuffer
    end

    TrixiParticles.nparticles(system::MockSystemOutOfBounds) = length(system.buffer.active_particle)
    Base.eltype(system::MockSystemOutOfBounds) = Float64
    TrixiParticles.wrap_u(u_ode, ::MockSystemOutOfBounds, ::DummySemidiscretization) = u_ode
    TrixiParticles.wrap_v(v_ode, ::MockSystemOutOfBounds, ::DummySemidiscretization) = v_ode

    @testset "Particles Inside Bounds" begin
        # Setup: 5 particles, all inside bounds
        buffer = TrixiParticles.SystemBuffer(5, 0)
        system = MockSystemOutOfBounds(buffer)

        u = [-0.5 0.0 0.5 -0.8 0.8
             -0.5 -0.5 0.0 0.5 0.5]

        cell_list = TrixiParticles.FullGridCellList(; min_corner=(-1.0, -1.0),
                                                    max_corner=(1.0, 1.0),
                                                    search_radius=0.1)
        dummy_nhs = (; cell_size=0.1, n_cells=0, periodic_box=nothing, cell_list)
        semi = DummySemidiscretization()

        # All particles should remain active
        initial_count = count(buffer.active_particle)
        TrixiParticles.deactivate_out_of_bounds_particles!(system, buffer, dummy_nhs,
                                                           cell_list, u, u, semi)
        @test count(buffer.active_particle) == initial_count
    end

    @testset "Particles Outside Bounds" begin
        # Setup: 5 particles, some outside bounds
        buffer = TrixiParticles.SystemBuffer(5, 0)
        system = MockSystemOutOfBounds(buffer)

        # Particles 3 and 5 are outside the bounds
        u = [-0.5 0.0 2.0 -0.8 -2.0
             -0.5 -0.5 0.0 0.5 0.5]

        cell_list = TrixiParticles.FullGridCellList(; min_corner=(-1.0, -1.0),
                                                    max_corner=(1.0, 1.0),
                                                    search_radius=0.1)
        dummy_nhs = (; cell_size=0.1, n_cells=0, periodic_box=nothing, cell_list)
        semi = DummySemidiscretization()

        TrixiParticles.deactivate_out_of_bounds_particles!(system, buffer, dummy_nhs,
                                                           cell_list, u, u, semi)

        # Particles 3 and 5 should be deactivated
        @test buffer.active_particle[3] == false
        @test buffer.active_particle[5] == false
        # Others should still be active
        @test buffer.active_particle[1] == true
        @test buffer.active_particle[2] == true
        @test buffer.active_particle[4] == true

        @test TrixiParticles.each_active_particle(system, buffer) == [1, 2, 4]
    end

    @testset "Edge Cases" begin
        # Test the 1001//1000 padding logic
        buffer = TrixiParticles.SystemBuffer(3, 0)
        system = MockSystemOutOfBounds(buffer)

        # Particles directly at the boundaries (should remain active)
        u = [-1.0 1.0 0.0
             -1.0 1.0 0.0]

        cell_list = TrixiParticles.FullGridCellList(; min_corner=(-1.0, -1.0),
                                                    max_corner=(1.0, 1.0),
                                                    search_radius=0.1)
        dummy_nhs = (; cell_size=0.1, n_cells=0, periodic_box=nothing, cell_list)
        semi = DummySemidiscretization()

        TrixiParticles.deactivate_out_of_bounds_particles!(system, buffer, dummy_nhs,
                                                           cell_list, u, u, semi)

        # All should still be active
        @test all(buffer.active_particle)
    end

    @testset "Buffered System Is Not the First System" begin
        # The function receives `v_ode` and `u_ode` and wraps them itself.
        # With the buffered system second, reading `u_ode` without wrapping would read
        # the coordinates of the first system.
        state_equation = StateEquationCole(; sound_speed=10.0, reference_density=1000.0,
                                           exponent=1)
        function fluid_system(coordinates; buffer_size=nothing)
            n = size(coordinates, 2)
            initial_condition = InitialCondition(; coordinates, mass=ones(n),
                                                 density=fill(1000.0, n),
                                                 particle_spacing=0.1)
            return WeaklyCompressibleSPHSystem(initial_condition; buffer_size,
                                               smoothing_kernel=WendlandC2Kernel{2}(),
                                               smoothing_length=0.12,
                                               density_calculator=ContinuityDensity(),
                                               state_equation)
        end

        # The first particle of the first system is outside of the bounds
        coordinates_a = [2.0 0.0 0.5
                         0.0 0.0 0.5]
        coordinates_b = [-0.5 0.0 0.5
                         -0.5 -0.5 0.0]
        system_a = fluid_system(coordinates_a)
        system_b = fluid_system(coordinates_b; buffer_size=2)
        semi = Semidiscretization(system_a, system_b; neighborhood_search=nothing,
                                  parallelization_backend=SerialBackend())

        u_ode = zeros(last(semi.ranges_u[end]))
        v_ode = zeros(last(semi.ranges_v[end]))
        TrixiParticles.wrap_u(u_ode, system_a, semi)[:, 1:3] .= coordinates_a
        TrixiParticles.wrap_u(u_ode, system_b, semi)[:, 1:3] .= coordinates_b

        # Move the second particle of the buffered system out of bounds
        TrixiParticles.wrap_u(u_ode, system_b, semi)[1, 2] = -2.0

        cell_list = TrixiParticles.FullGridCellList(; min_corner=(-1.0, -1.0),
                                                    max_corner=(1.0, 1.0),
                                                    search_radius=0.1)
        dummy_nhs = (; cell_size=0.1, n_cells=0, periodic_box=nothing, cell_list)

        buffer = TrixiParticles.buffer(system_b)
        TrixiParticles.deactivate_out_of_bounds_particles!(system_b, buffer, dummy_nhs,
                                                           cell_list, v_ode, u_ode, semi)

        # Exactly the moved particle is deactivated
        @test TrixiParticles.each_active_particle(system_b, buffer) == [1, 3]
    end
end

@testset "Unequal query and neighbor counts" begin
    kernel = SchoenbergCubicSplineKernel{2}()
    initial_conditions = (InitialCondition(; coordinates=[0.0 0.5 4.0; 0.0 0.0 0.0],
                                           density=1000.0, particle_spacing=1.0),
                          InitialCondition(; coordinates=reshape([0.75, 0.0], 2, 1),
                                           density=1000.0, particle_spacing=1.0))
    systems = map(initial_conditions) do ic
        WeaklyCompressibleSPHSystem(ic; smoothing_kernel=kernel, smoothing_length=1.0,
                                    density_calculator=ContinuityDensity(),
                                    state_equation=nothing)
    end
    for template in (PrecomputedNeighborhoodSearch{2}(), GridNeighborhoodSearch{2}(),
         TrixiParticles.TrivialNeighborhoodSearch{2}()),
        (system, neighbor, expected) in ((systems[1], systems[2], [1, 1, 0]),
         (systems[2], systems[1], [2]))

        x,
        y = TrixiParticles.initial_coordinates(system),
            TrixiParticles.initial_coordinates(neighbor)
        search = TrixiParticles.create_neighborhood_search(template, system, neighbor)
        PointNeighbors.initialize!(search, x, y; parallelization_backend=SerialBackend())
        counts = zeros(Int, nparticles(system))
        PointNeighbors.foreach_point_neighbor(x, y, search;
                                              parallelization_backend=SerialBackend()) do particle,
                                                                                          neighbor,
                                                                                          pos_diff,
                                                                                          distance
            counts[particle] += 1
        end
        @test counts == expected
    end
end
