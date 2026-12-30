@testset verbose=true "Merging" begin
    smoothing_kernel = WendlandC2Kernel{2}()
    sound_speed = 10.0
    reference_density = 1000.0
    state_equation = StateEquationCole(; sound_speed, reference_density, exponent=7)
    particle_spacing = 0.1
    smoothing_length = 1.2 * particle_spacing

    # The default update strategy does not support inactive particles
    neighborhood_search = GridNeighborhoodSearch{2}(update_strategy=SerialUpdate())

    refinement = TrixiParticles.ParticleRefinement(; spacing_ratio=1.2, min_spacing=0.05,
                                                   max_spacing=0.1, reference_density)

    # The reference mass of all particles is `reference_density * particle_spacing^2 = 10`,
    # so particles below 5 can merge after splitting and below 10.5 before splitting.
    tank = RectangularTank(particle_spacing, (0.9, 0.9), (1.1, 1.1), reference_density;
                           n_layers=3)
    boundary_model = BoundaryModelDummyParticles(tank.boundary.density, tank.boundary.mass,
                                                 AdamiPressureExtrapolation(),
                                                 smoothing_kernel, smoothing_length;
                                                 state_equation)
    coordinates = tank.fluid.coordinates
    nearest_particle(x) = argmin(vec(sum(abs2, coordinates .- x, dims=1)))

    # Two neighbors in the middle of the tank
    particle_a = nearest_particle([0.45, 0.45])
    particle_b = nearest_particle([0.55, 0.45])

    function wcsph(; density_calculator=ContinuityDensity(), buffer_size=10,
                   particle_refinement=refinement, kwargs...)
        return WeaklyCompressibleSPHSystem(tank.fluid; smoothing_kernel, smoothing_length,
                                           state_equation, density_calculator,
                                           particle_refinement, buffer_size,
                                           kwargs...)
    end

    function edac(; density_calculator=SummationDensity(), buffer_size=10,
                  particle_refinement=refinement, kwargs...)
        return EntropicallyDampedSPHSystem(tank.fluid; smoothing_kernel, smoothing_length,
                                           sound_speed, density_calculator,
                                           particle_refinement, buffer_size,
                                           kwargs...)
    end

    function semidiscretize_systems(fluid_system; backend=SerialBackend())
        semi = Semidiscretization(fluid_system,
                                  WallBoundarySystem(tank.boundary, boundary_model);
                                  neighborhood_search,
                                  parallelization_backend=backend)
        ode = semidiscretize(semi, (0.0, 0.1))
        v_ode, u_ode = ode.u0.x

        return v_ode, u_ode, ode.p
    end

    function rhs(v_ode, u_ode, p)
        dv_ode = zero(v_ode)
        TrixiParticles.kick!(dv_ode, v_ode, u_ode, p, 0.0)

        return dv_ode
    end

    W(r, h) = TrixiParticles.kernel(smoothing_kernel, r, h)

    setups = [
        ("WCSPH with `ContinuityDensity`", () -> wcsph()),
        ("WCSPH with `SummationDensity`",
         () -> wcsph(density_calculator=SummationDensity())),
        ("EDAC with `ContinuityDensity`",
         () -> edac(density_calculator=ContinuityDensity())),
        ("EDAC with `SummationDensity`", () -> edac())
    ]

    @testset verbose=true "$name" for (name, create_fluid) in setups
        v_ode, u_ode, p = semidiscretize_systems(create_fluid())
        (; semi) = p
        fluid_system = semi.systems[1]
        (; buffer) = fluid_system

        v = TrixiParticles.wrap_v(v_ode, fluid_system, semi)
        u = TrixiParticles.wrap_u(u_ode, fluid_system, semi)
        n_active = buffer.active_particle_count[]

        # Use a non-trivial state
        for particle in TrixiParticles.each_active_particle(fluid_system)
            TrixiParticles.set_particle_velocity!(v, fluid_system, particle,
                                                  [sin(particle), cos(particle)])
            TrixiParticles.set_particle_density!(v, fluid_system, particle,
                                                 reference_density + particle)
            TrixiParticles.set_particle_pressure!(v, fluid_system, particle,
                                                  10.0 * particle)
        end

        # Two light particles with different masses
        m_a, m_b = 3.0, 4.0
        TrixiParticles.set_particle_mass!(fluid_system, particle_a, m_a)
        TrixiParticles.set_particle_mass!(fluid_system, particle_b, m_b)

        mass = copy(fluid_system.mass)
        active = collect(TrixiParticles.each_active_particle(fluid_system))
        momentum = sum(particle -> mass[particle] *
                                   TrixiParticles.current_velocity(v, fluid_system,
                                                                   particle), active)
        pos_a = TrixiParticles.current_coords(u, fluid_system, particle_a)
        pos_b = TrixiParticles.current_coords(u, fluid_system, particle_b)
        vel_a = TrixiParticles.current_velocity(v, fluid_system, particle_a)
        vel_b = TrixiParticles.current_velocity(v, fluid_system, particle_b)
        p_a = TrixiParticles.current_pressure(v, fluid_system, particle_a)
        p_b = TrixiParticles.current_pressure(v, fluid_system, particle_b)
        density_a = TrixiParticles.current_density(v, fluid_system, particle_a)
        density_b = TrixiParticles.current_density(v, fluid_system, particle_b)

        # Only the two light particles are candidates
        TrixiParticles.merge_particles!(semi, v_ode, u_ode)

        # The particle with the smaller index takes the merged properties
        merged, deleted = minmax(particle_a, particle_b)
        m = m_a + m_b
        position = (m_a * pos_a + m_b * pos_b) / m

        @testset "Only the Light Pair is Merged" begin
            @test buffer.active_particle_count[] == n_active - 1
            @test !buffer.active_particle[deleted]
            @test all(==(1e16), u[:, deleted])
            @test fluid_system.mass[merged] == m
        end

        @testset "Mass and Momentum are Conserved" begin
            new_active = TrixiParticles.each_active_particle(fluid_system)
            new_momentum = sum(particle -> fluid_system.mass[particle] *
                                           TrixiParticles.current_velocity(v,
                                                                           fluid_system,
                                                                           particle),
                               new_active)

            @test sum(fluid_system.mass[new_active]) ≈ sum(mass[active])
            @test new_momentum ≈ momentum
        end

        @testset "Merged Properties" begin
            @test TrixiParticles.current_coords(u, fluid_system, merged) ≈ position
            @test TrixiParticles.current_velocity(v, fluid_system, merged) ≈
                  (m_a * vel_a + m_b * vel_b) / m
            @test TrixiParticles.current_pressure(v, fluid_system, merged) ≈
                  (m_a * p_a + m_b * p_b) / m

            # The merged particle keeps the volume of both particles
            density = TrixiParticles.current_density(v, fluid_system, merged)
            @test density ≈ m / (m_a / density_a + m_b / density_b)
            @test m / density ≈ m_a / density_a + m_b / density_b

            # Eq. 34
            h = smoothing_length
            h_expected = sqrt(m * W(0.0, 1.0) /
                              (m_a * W(norm(position - pos_a), h) +
                               m_b * W(norm(position - pos_b), h)))
            @test TrixiParticles.smoothing_length(fluid_system, merged) ≈ h_expected

            # The target spacing is not changed
            @test fluid_system.cache.target_spacing[merged] == particle_spacing
        end

        @testset "Other Particles are Unchanged" begin
            others = setdiff(active, [particle_a, particle_b])

            @test fluid_system.mass[others] == mass[others]
            @test all(==(smoothing_length),
                      TrixiParticles.smoothing_length(fluid_system)[others])
        end

        @testset "Deleted Particle Does Not Interact" begin
            u = TrixiParticles.wrap_u(u_ode, fluid_system, semi)
            coords = TrixiParticles.current_coordinates(u, fluid_system)
            neighbors = Int[]
            TrixiParticles.foreach_point_neighbor(fluid_system, fluid_system, coords,
                                                  coords, semi) do particle, neighbor,
                                                                   _, _
                push!(neighbors, particle, neighbor)
            end

            @test !(deleted in neighbors)
            @test merged in neighbors

            dv_ode = rhs(v_ode, u_ode, p)
            dv = TrixiParticles.wrap_v(dv_ode, fluid_system, semi)
            @test all(isfinite, dv_ode)
            @test all(iszero, dv[:, deleted])
            @test any(!iszero, dv[:, merged])
        end
    end

    @testset verbose=true "Mass Limits Before and After Splitting" begin
        # Both particles are below `m_max` and their merged mass is below `m_max`,
        # but `particle_a` is not below `m_min`.
        function setup()
            v_ode, u_ode, p = semidiscretize_systems(wcsph())
            fluid_system = p.semi.systems[1]
            TrixiParticles.set_particle_mass!(fluid_system, particle_a, 6.0)
            TrixiParticles.set_particle_mass!(fluid_system, particle_b, 4.0)

            return v_ode, u_ode, p.semi, fluid_system
        end

        v_ode, u_ode, semi, fluid_system = setup()
        n_active = fluid_system.buffer.active_particle_count[]
        TrixiParticles.merge_particles!(semi, v_ode, u_ode)
        @test fluid_system.buffer.active_particle_count[] == n_active

        v_ode, u_ode, semi, fluid_system = setup()
        TrixiParticles.merge_particles!(semi, v_ode, u_ode, before_splitting=true)
        @test fluid_system.buffer.active_particle_count[] == n_active - 1
        @test fluid_system.mass[min(particle_a, particle_b)] == 10.0
    end

    @testset verbose=true "No Merging Above the Mass Limit" begin
        v_ode, u_ode, p = semidiscretize_systems(wcsph())
        (; semi) = p
        fluid_system = semi.systems[1]
        n_active = fluid_system.buffer.active_particle_count[]

        # The merged mass would be above `m_max`
        TrixiParticles.set_particle_mass!(fluid_system, particle_a, 6.0)
        TrixiParticles.set_particle_mass!(fluid_system, particle_b, 5.0)
        TrixiParticles.merge_particles!(semi, v_ode, u_ode, before_splitting=true)

        @test fluid_system.buffer.active_particle_count[] == n_active

        # Particles with the reference mass are never merged
        v_ode, u_ode, p = semidiscretize_systems(wcsph())
        (; semi) = p
        fluid_system = semi.systems[1]
        TrixiParticles.merge_particles!(semi, v_ode, u_ode, before_splitting=true)
        TrixiParticles.merge_particles!(semi, v_ode, u_ode)

        @test fluid_system.buffer.active_particle_count[] == n_active
    end

    @testset verbose=true "Pairs Must Choose Each Other" begin
        # `particle_c` is closer to `particle_b` than `particle_a`, so `particle_a`
        # does not find a partner in the first round. In the second round,
        # it merges with the merged particle.
        particle_c = nearest_particle([0.65, 0.45])

        function setup()
            v_ode, u_ode, p = semidiscretize_systems(wcsph())
            (; semi) = p
            fluid_system = semi.systems[1]
            u = TrixiParticles.wrap_u(u_ode, fluid_system, semi)
            TrixiParticles.set_particle_position!(u, fluid_system, particle_c, [0.58, 0.45])
            TrixiParticles.update_nhs!(semi, u_ode)

            for particle in (particle_a, particle_b, particle_c)
                TrixiParticles.set_particle_mass!(fluid_system, particle, 2.0)
            end

            return v_ode, u_ode, semi, fluid_system
        end

        # Only one round before splitting
        v_ode, u_ode, semi, fluid_system = setup()
        n_active = fluid_system.buffer.active_particle_count[]
        TrixiParticles.merge_particles!(semi, v_ode, u_ode, before_splitting=true)

        @test fluid_system.buffer.active_particle_count[] == n_active - 1
        @test fluid_system.mass[particle_a] == 2.0
        @test fluid_system.mass[min(particle_b, particle_c)] == 4.0

        # Up to three rounds after splitting
        v_ode, u_ode, semi, fluid_system = setup()
        TrixiParticles.merge_particles!(semi, v_ode, u_ode)

        @test fluid_system.buffer.active_particle_count[] == n_active - 2
        @test fluid_system.mass[min(particle_a, particle_b, particle_c)] == 6.0
    end

    @testset verbose=true "Periodic Boundaries" begin
        fluid = RectangularShape(particle_spacing, (9, 9), (0.0, 0.0);
                                 density=reference_density)
        periodic_box = PeriodicBox(min_corner=[0.0, 0.0], max_corner=[0.9, 0.9])
        periodic_nhs = GridNeighborhoodSearch{2}(; periodic_box,
                                                 update_strategy=SerialUpdate())
        fluid_system = WeaklyCompressibleSPHSystem(fluid; smoothing_kernel,
                                                   smoothing_length, state_equation,
                                                   density_calculator=ContinuityDensity(),
                                                   particle_refinement=refinement,
                                                   buffer_size=10)
        semi = Semidiscretization(fluid_system; neighborhood_search=periodic_nhs,
                                  parallelization_backend=SerialBackend())
        ode = semidiscretize(semi, (0.0, 0.1))
        v_ode, u_ode = ode.u0.x
        semi = ode.p.semi
        fluid_system = semi.systems[1]

        # Two particles on opposite sides of the periodic box
        nearest_fluid(x) = argmin(vec(sum(abs2, fluid.coordinates .- x, dims=1)))
        left = nearest_fluid([0.05, 0.45])
        right = nearest_fluid([0.85, 0.45])
        TrixiParticles.set_particle_mass!(fluid_system, left, 3.0)
        TrixiParticles.set_particle_mass!(fluid_system, right, 1.0)

        TrixiParticles.merge_particles!(semi, v_ode, u_ode)

        # The center of mass across the periodic boundary
        u = TrixiParticles.wrap_u(u_ode, fluid_system, semi)
        merged = min(left, right)
        h_expected = sqrt(4 * W(0.0, 1.0) /
                          (3 * W(0.025, smoothing_length) +
                           1 * W(0.075, smoothing_length)))

        @test fluid_system.buffer.active_particle_count[] == nparticles(fluid) - 1
        @test TrixiParticles.current_coords(u, fluid_system, merged) ≈ [0.025, 0.45]
        @test TrixiParticles.smoothing_length(fluid_system, merged) ≈ h_expected
    end

    @testset "Mass Factors Are Checked" begin
        refinement_kwargs = (; spacing_ratio=1.2, min_spacing=0.05, max_spacing=0.1,
                             reference_density)

        for min_mass_factor in (0, -1 // 2, 11 // 10)
            @test_throws ArgumentError TrixiParticles.ParticleRefinement(;
                                                                         refinement_kwargs...,
                                                                         min_mass_factor)
        end

        @test TrixiParticles.ParticleRefinement(; refinement_kwargs...,
                                                min_mass_factor=21 // 20) isa
              TrixiParticles.ParticleRefinement
    end

    @testset verbose=true "Merged Density Does Not Depend on the Particle Order" begin
        function merged_density(mass_a, mass_b, density_a, density_b)
            v_ode, u_ode, p = semidiscretize_systems(wcsph())
            (; semi) = p
            fluid_system = semi.systems[1]
            v = TrixiParticles.wrap_v(v_ode, fluid_system, semi)

            TrixiParticles.set_particle_mass!(fluid_system, particle_a, mass_a)
            TrixiParticles.set_particle_mass!(fluid_system, particle_b, mass_b)
            TrixiParticles.set_particle_density!(v, fluid_system, particle_a, density_a)
            TrixiParticles.set_particle_density!(v, fluid_system, particle_b, density_b)
            TrixiParticles.merge_particles!(semi, v_ode, u_ode)

            merged = min(particle_a, particle_b)
            return TrixiParticles.current_density(v, fluid_system, merged),
                   fluid_system.mass[merged]
        end

        density, mass = merged_density(3.0, 4.0, 900.0, 1100.0)
        @test mass == 7.0
        @test mass / density ≈ 3.0 / 900.0 + 4.0 / 1100.0

        # The same two particles with the roles of the particle indices exchanged
        @test merged_density(4.0, 3.0, 1100.0, 900.0) == (density, mass)
    end

    @testset verbose=true "Different Reference Masses" begin
        # `particle_b` has the target spacing `particle_spacing / 2`, so its reference mass
        # is 2.5 instead of 10. The pair is limited by the smaller reference mass:
        # merged mass < 1.05 * 2.5 = 2.625
        function merge_masses(mass_a, mass_b)
            v_ode, u_ode, p = semidiscretize_systems(wcsph())
            (; semi) = p
            fluid_system = semi.systems[1]
            fluid_system.cache.target_spacing[particle_b] = particle_spacing / 2
            TrixiParticles.set_particle_mass!(fluid_system, particle_a, mass_a)
            TrixiParticles.set_particle_mass!(fluid_system, particle_b, mass_b)
            n_active = fluid_system.buffer.active_particle_count[]
            TrixiParticles.merge_particles!(semi, v_ode, u_ode, before_splitting=true)

            return n_active - fluid_system.buffer.active_particle_count[]
        end

        @test merge_masses(1.0, 1.2) == 1
        # Below the limit of `particle_a` (10.5), but above the one of `particle_b`
        @test merge_masses(1.5, 1.2) == 0
        # `particle_b` is not below `0.5 * m_ref_b` after splitting. Before splitting,
        # it is below `1.05 * m_ref_b`.
        @test merge_masses(1.0, 2.0) == 0
    end

    # Particles on a line, where each pair of neighbors is the nearest neighbor of the other
    # particle in the first round, each pair of pairs in the second round, and so on.
    # The distances grow faster than the particle distances inside of the pairs,
    # but stay below the smoothing length.
    function setup_chain(; backend=SerialBackend())
        v_ode, u_ode, p = semidiscretize_systems(wcsph(); backend)
        (; semi) = p
        fluid_system = semi.systems[1]
        u = TrixiParticles.wrap_u(u_ode, fluid_system, semi)

        offsets = [0.0]
        for gap in (0.002, 0.008, 0.026, 0.08)
            offsets = vcat(offsets .- gap / 2, offsets .+ gap / 2)
        end

        chain = 1:length(offsets)
        for (particle, offset) in zip(chain, offsets)
            TrixiParticles.set_particle_position!(u, fluid_system, particle,
                                                  [0.45 + offset, 0.45])
            TrixiParticles.set_particle_mass!(fluid_system, particle, 0.1)
        end
        TrixiParticles.update_nhs!(semi, u_ode)

        return v_ode, u_ode, semi, fluid_system, chain
    end

    @testset verbose=true "Round Cap" begin
        # 16 particles need 4 rounds to merge into one
        v_ode, u_ode, semi, fluid_system, chain = setup_chain()
        (; active_particle, active_particle_count) = fluid_system.buffer
        n_active = active_particle_count[]
        TrixiParticles.merge_particles!(semi, v_ode, u_ode)

        # 3 rounds after splitting: 16 -> 8 -> 4 -> 2
        @test active_particle_count[] == n_active - 14
        @test count(active_particle[chain]) == 2
        @test all(≈(0.8), fluid_system.mass[chain][active_particle[chain]])

        # 1 round before splitting: 16 -> 8
        v_ode, u_ode, semi, fluid_system, chain = setup_chain()
        (; active_particle, active_particle_count) = fluid_system.buffer
        TrixiParticles.merge_particles!(semi, v_ode, u_ode, before_splitting=true)

        @test active_particle_count[] == n_active - 8
        @test count(active_particle[chain]) == 8
        @test all(≈(0.2), fluid_system.mass[chain][active_particle[chain]])
    end

    @testset verbose=true "Threads" begin
        function merge_chain(backend)
            v_ode, u_ode, semi, fluid_system, _ = setup_chain(; backend)
            TrixiParticles.merge_particles!(semi, v_ode, u_ode)

            return copy(v_ode), copy(u_ode), copy(fluid_system.mass),
                   copy(TrixiParticles.smoothing_length(fluid_system)),
                   copy(fluid_system.buffer.active_particle)
        end

        # The merged particles do not depend on the order of the threads
        serial = merge_chain(SerialBackend())
        for backend in (PolyesterBackend(), ThreadsStaticBackend())
            @test merge_chain(backend) == serial
        end
    end

    @testset verbose=true "`Float32`" begin
        fluid32 = InitialCondition(; coordinates=Float32.(tank.fluid.coordinates),
                                   mass=Float32.(tank.fluid.mass),
                                   density=Float32.(tank.fluid.density),
                                   particle_spacing=Float32(particle_spacing))
        system32 = WeaklyCompressibleSPHSystem(fluid32; smoothing_kernel,
                                               smoothing_length=Float32(smoothing_length),
                                               state_equation,
                                               density_calculator=ContinuityDensity(),
                                               particle_refinement=refinement,
                                               buffer_size=10)
        semi = Semidiscretization(system32; neighborhood_search,
                                  parallelization_backend=SerialBackend())
        ode = semidiscretize(semi, (0.0, 0.1))
        v_ode, u_ode = ode.u0.x
        semi = ode.p.semi
        system32 = semi.systems[1]

        TrixiParticles.set_particle_mass!(system32, particle_a, 3.0f0)
        TrixiParticles.set_particle_mass!(system32, particle_b, 4.0f0)
        TrixiParticles.merge_particles!(semi, v_ode, u_ode)

        merged = min(particle_a, particle_b)
        u = TrixiParticles.wrap_u(u_ode, system32, semi)
        v = TrixiParticles.wrap_v(v_ode, system32, semi)

        @test eltype(u_ode) == Float32
        @test system32.mass[merged] == 7.0f0
        @test TrixiParticles.smoothing_length(system32, merged) isa Float32
        @test TrixiParticles.current_density(v, system32, merged) isa Float32
        @test system32.buffer.active_particle_count[] == nparticles(fluid32) - 1
    end

    @testset verbose=true "Splitting Reuses the Free Slot" begin
        v_ode, u_ode, p = semidiscretize_systems(wcsph(buffer_size=6))
        (; semi) = p
        fluid_system = semi.systems[1]
        (; buffer) = fluid_system
        n_active = buffer.active_particle_count[]

        TrixiParticles.set_particle_mass!(fluid_system, particle_a, 3.0)
        TrixiParticles.set_particle_mass!(fluid_system, particle_b, 4.0)
        TrixiParticles.merge_particles!(semi, v_ode, u_ode)
        deleted = max(particle_a, particle_b)

        # Split a particle far away from the merged pair. The slot of the deleted particle
        # is the first free slot, so it is reused for the first new particle.
        heavy = nearest_particle([0.15, 0.15])
        fluid_system.cache.target_spacing[heavy] = particle_spacing / 2
        TrixiParticles.split_particles!(semi, v_ode, u_ode)

        @test buffer.active_particle[deleted]
        @test buffer.active_particle_count[] == n_active - 1 + 6
    end

    @testset verbose=true "Merging Requires a Buffer" begin
        v_ode, u_ode, p = semidiscretize_systems(wcsph(buffer_size=nothing))
        (; semi) = p
        fluid_system = semi.systems[1]

        # Without candidates, nothing happens
        TrixiParticles.merge_particles!(semi, v_ode, u_ode)

        TrixiParticles.set_particle_mass!(fluid_system, particle_a, 3.0)
        TrixiParticles.set_particle_mass!(fluid_system, particle_b, 4.0)

        @test_throws "merging particles requires a `SystemBuffer`" TrixiParticles.merge_particles!(semi,
                                                                                                   v_ode,
                                                                                                   u_ode)
    end

    @testset verbose=true "PolyesterBackend Merging" begin
        fluid_system = wcsph(buffer_size=4)
        semi = Semidiscretization(fluid_system; neighborhood_search,
                                  parallelization_backend=PolyesterBackend())
        ode = semidiscretize(semi, (0.0, 0.1))
        v_ode, u_ode = ode.u0.x
        semi = ode.p.semi
        fluid_system = semi.systems[1]
        n_active = fluid_system.buffer.active_particle_count[]

        TrixiParticles.set_particle_mass!(fluid_system, particle_a, 3.0)
        TrixiParticles.set_particle_mass!(fluid_system, particle_b, 4.0)
        TrixiParticles.merge_particles!(semi, v_ode, u_ode)

        @test fluid_system.buffer.active_particle_count[] == n_active - 1
    end
end
