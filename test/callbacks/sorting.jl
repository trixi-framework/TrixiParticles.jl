@testset verbose=true "SortingCallback" begin
    @testset verbose=true "show" begin
        # Default
        @test_throws "either `interval` or `dt` must be set to" SortingCallback()

        callback1 = SortingCallback(interval=11)

        show_compact = "SortingCallback(interval=11, initial_sort=true)"
        @test repr(callback1) == show_compact

        show_box = """
        ┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
        │ SortingCallback                                                                                  │
        │ ═══════════════                                                                                  │
        │ interval: ……………………………………………………… 11                                                               │
        │ initial_sort: …………………………………………… yes                                                              │
        └──────────────────────────────────────────────────────────────────────────────────────────────────┘"""
        @test repr("text/plain", callback1) == show_box

        callback2 = SortingCallback(dt=1.2)

        show_compact = "SortingCallback(dt=1.2, initial_sort=true)"
        @test repr(callback2) == show_compact

        show_box = """
        ┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
        │ SortingCallback                                                                                  │
        │ ═══════════════                                                                                  │
        │ dt: ……………………………………………………………………… 1.2                                                              │
        │ initial_sort: …………………………………………… yes                                                              │
        └──────────────────────────────────────────────────────────────────────────────────────────────────┘"""
        @test repr("text/plain", callback2) == show_box
    end

    @testset verbose=true "initial_sort" begin
        struct SortingCallbackMockSystem <: TrixiParticles.AbstractFluidSystem{2}
            sorted_count::Base.RefValue{Int}
        end

        TrixiParticles.v_nvariables(::SortingCallbackMockSystem) = 2
        TrixiParticles.u_nvariables(::SortingCallbackMockSystem) = 2
        TrixiParticles.n_integrated_particles(::SortingCallbackMockSystem) = 1
        TrixiParticles.derivative_discontinuity!(::NamedTuple, _) = nothing

        function TrixiParticles.sort_particles!(system::SortingCallbackMockSystem, v, u,
                                                semi)
            system.sorted_count[] += 1
            return system
        end

        # Test that `initial_sort=false` doesn't trigger sorting.
        callback = SortingCallback(interval=1, initial_sort=false)
        system = SortingCallbackMockSystem(Ref(0))
        semi = (; systems=(system,), ranges_v=[1:2], ranges_u=[1:2])
        integrator = (; p=(; semi), u=(; x=(zeros(2), zeros(2))), t=0.0)

        callback.initialize(callback, nothing, 0.0, integrator)

        @test system.sorted_count[] == 0

        # Test that `initial_sort=true` triggers sorting.
        callback = SortingCallback(interval=1, initial_sort=true)
        callback.initialize(callback, nothing, 0.0, integrator)
        @test system.sorted_count[] == 1
    end

    @testset verbose=true "condition" begin
        TrixiParticles.isfinished(integrator::NamedTuple) = integrator.isfinished

        callback = SortingCallback(interval=3)

        # Don't trigger after only 2 accepted steps.
        integrator = (; t=0.1, stats=(; naccept=2), isfinished=false)
        @test callback.condition(nothing, 0.1, integrator) == false

        # Trigger after 3 accepted steps.
        integrator = (; t=0.1, stats=(; naccept=3), isfinished=false)
        @test callback.condition(nothing, 0.1, integrator) == true

        # Don't trigger if the integrator is finished.
        integrator = (; t=0.1, stats=(; naccept=3), isfinished=true)
        @test callback.condition(nothing, 0.1, integrator) == false

        callback = SortingCallback(dt=0.02)
        integrator = (; isfinished=false)
        @test callback.condition(nothing, 0.019, integrator) == false
        @test callback.condition(nothing, 0.021, integrator) == true

        # Don't trigger again until the time has advanced by another 0.02.
        callback.affect!.last_t = 0.021
        @test callback.condition(nothing, 0.022, integrator) == false

        # Don't trigger if the integrator is finished.
        integrator = (; isfinished=true)
        @test callback.condition(nothing, 0.05, integrator) == false
    end

    @testset verbose=true "sort_system!" begin
        n_particles = 4
        coordinates = zeros(2, n_particles)
        initial_condition = InitialCondition(; coordinates, density=100.0, mass=1.0,
                                             particle_spacing=0.1)
        refinement = TrixiParticles.ParticleRefinement(; spacing_ratio=2.0,
                                                       min_spacing=0.05, max_spacing=0.1,
                                                       smoothing_length_factor=1.0,
                                                       reference_density=100.0)

        # Each field holds the particle index, so that every field can be checked
        # after sorting
        function set_traceable_data!(system, v, u)
            n = size(u, 2)
            u .= [(1:n)'; 10 .* (1:n)']
            v .= [10 .+ (1:n)'; 20 .+ (1:n)']
            system.cache.density .= 100 .+ (1:n)
            system.pressure .= 200 .+ (1:n)
            # Masses differ between particles also without refinement
            system.mass .= 1:n
            if TrixiParticles.has_variable_smoothing_length(system)
                system.smoothing_length .= 0.01 .* (1:n)
            end

            return system
        end

        # Without buffer, the particles are sorted by `perm`.
        # With buffer, the two inactive buffer particles are moved to the end.
        @testset "Buffer Size $buffer_size" for buffer_size in (0, 2)
            @testset "Refinement: $(!isnothing(particle_refinement))" for particle_refinement in
                                                                          (nothing,
                                                                           refinement)
                buffer_size_ = buffer_size == 0 ? nothing : buffer_size
                system = WeaklyCompressibleSPHSystem(initial_condition;
                                                     smoothing_kernel=SchoenbergCubicSplineKernel{2}(),
                                                     smoothing_length=0.1,
                                                     density_calculator=SummationDensity(),
                                                     state_equation=Val(:state_equation),
                                                     buffer_size=buffer_size_,
                                                     particle_refinement)
                n = TrixiParticles.nparticles(system)
                @test n == n_particles + buffer_size

                u = zeros(2, n)
                v = zeros(2, n)
                set_traceable_data!(system, v, u)

                if buffer_size == 0
                    perm = [2, 4, 1, 3]
                    expected_perm = perm
                else
                    perm = [6, 5, 4, 3, 2, 1]
                    expected_perm = [4, 3, 2, 1, 6, 5]
                end

                TrixiParticles.sort_system!(system, v, u, perm, system.buffer)

                @test u == [expected_perm'; 10 .* expected_perm']
                @test v == [10 .+ expected_perm'; 20 .+ expected_perm']
                @test system.cache.density == 100 .+ expected_perm
                @test system.pressure == 200 .+ expected_perm
                @test system.mass == expected_perm

                if isnothing(particle_refinement)
                    @test TrixiParticles.smoothing_length(system) == 0.1
                else
                    @test system.smoothing_length ≈ 0.01 .* expected_perm
                end

                if buffer_size > 0
                    @test system.buffer.active_particle ==
                          [true, true, true, true, false, false]
                    @test system.buffer.active_particle_count[] == n_particles
                end
            end
        end
    end

    @testset verbose=true "sort_system! Shifting Velocity" begin
        coordinates = [3.0 1.0 4.0 2.0
                       30.0 10.0 40.0 20.0]
        velocity = zeros(2, 4)
        density = fill(1000.0, 4)
        mass = ones(4)
        initial_condition = InitialCondition(; coordinates, velocity, mass, density,
                                             particle_spacing=0.1)
        # The shifting velocity of the `UpdateCallback` is used in the next time step,
        # so it follows the particles
        delta_v = [1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0]

        @testset "Without Buffer" begin
            system = EntropicallyDampedSPHSystem(initial_condition;
                                                 smoothing_kernel=SchoenbergCubicSplineKernel{2}(),
                                                 smoothing_length=0.1, sound_speed=10.0,
                                                 shifting_technique=ParticleShiftingTechnique())
            system.cache.delta_v .= delta_v
            v = vcat(copy(velocity), zeros(1, 4))

            TrixiParticles.sort_system!(system, v, copy(coordinates), [2, 4, 1, 3], nothing)

            @test system.cache.delta_v == [2.0, 20.0, 4.0, 40.0, 1.0, 10.0, 3.0, 30.0]
        end

        @testset "With Buffer" begin
            system = EntropicallyDampedSPHSystem(initial_condition;
                                                 smoothing_kernel=SchoenbergCubicSplineKernel{2}(),
                                                 smoothing_length=0.1, sound_speed=10.0,
                                                 shifting_technique=ParticleShiftingTechnique(),
                                                 buffer_size=2)
            system.cache.delta_v .= vcat(delta_v, [5.0, 50.0, 6.0, 60.0])
            v = copy(system.initial_condition.velocity)
            v = vcat(v, zeros(1, 6))
            u = copy(system.initial_condition.coordinates)

            # The two inactive buffer particles are moved to the end
            TrixiParticles.sort_system!(system, v, u, [6, 5, 4, 3, 2, 1], system.buffer)

            @test system.cache.delta_v ==
                  [4.0, 40.0, 3.0, 30.0, 2.0, 20.0, 1.0, 10.0, 6.0, 60.0, 5.0, 50.0]
        end

        @testset "Without Shifting" begin
            system = EntropicallyDampedSPHSystem(initial_condition;
                                                 smoothing_kernel=SchoenbergCubicSplineKernel{2}(),
                                                 smoothing_length=0.1, sound_speed=10.0)
            @test !haskey(system.cache, :delta_v)
            v = vcat(copy(velocity), zeros(1, 4))
            u = copy(coordinates)

            TrixiParticles.sort_system!(system, v, u, [2, 4, 1, 3], nothing)

            @test u == coordinates[:, [2, 4, 1, 3]]
        end
    end

    @testset verbose=true "Sorting Does Not Change the Right-Hand Side" begin
        # A refined fluid with a buffer and the shifting velocity of the `UpdateCallback`,
        # on the threaded CPU backend (`wrap_u` and `wrap_v` return
        # `ThreadedBroadcastArray`s, which could not be indexed with a permutation)
        initial_condition = rectangular_patch(0.1, (12, 12), perturbation_factor=0.0)
        refinement = TrixiParticles.ParticleRefinement(; spacing_ratio=1.2,
                                                       min_spacing=0.05,
                                                       max_spacing=0.1,
                                                       smoothing_length_factor=1.2,
                                                       reference_density=1000.0)
        fluid_system = EntropicallyDampedSPHSystem(initial_condition;
                                                   smoothing_kernel=WendlandC2Kernel{2}(),
                                                   smoothing_length=0.12,
                                                   sound_speed=10.0,
                                                   shifting_technique=ParticleShiftingTechnique(),
                                                   particle_refinement=refinement,
                                                   buffer_size=20)
        # The default update strategy doesn't support the inactive particles of the buffer
        neighborhood_search = GridNeighborhoodSearch{2}(update_strategy=SerialUpdate())
        semi = Semidiscretization(fluid_system; neighborhood_search,
                                  parallelization_backend=PolyesterBackend())
        ode = semidiscretize(semi, (0.0, 0.1))
        semi = ode.p.semi
        # The shifting velocity is computed below, as in the `UpdateCallback`
        semi.update_callback_used[] = true
        system = semi.systems[1]
        v_ode, u_ode = ode.u0.x
        u = TrixiParticles.wrap_u(u_ode, system, semi)
        v = TrixiParticles.wrap_v(v_ode, system, semi)

        # Shuffle the particles, refine one side, and set a velocity and pressure field
        Random.seed!(1)
        perm = Random.randperm(TrixiParticles.nparticles(system))
        TrixiParticles.sort_system!(system, v, u, perm, system.buffer)
        for particle in TrixiParticles.each_active_particle(system)
            x = u[1, particle]
            y = u[2, particle]
            if x > 0.5
                TrixiParticles.set_particle_smoothing_length!(system, particle, 0.06)
            end
            v[1, particle] = sin(7 * x) * cos(5 * y)
            v[2, particle] = cos(3 * x) * y
            v[3, particle] = 100 * sin(4 * x + 3 * y)
        end

        function right_hand_side()
            TrixiParticles.update_systems_and_nhs(v_ode, u_ode, semi, 0.0)
            dv_ode = zero(v_ode)
            du_ode = zero(u_ode)
            TrixiParticles.kick!(dv_ode, v_ode, u_ode, ode.p, 0.0)
            TrixiParticles.drift!(du_ode, v_ode, u_ode, ode.p, 0.0)
            dv_ = Array(TrixiParticles.wrap_v(dv_ode, system, semi))
            du_ = Array(TrixiParticles.wrap_u(du_ode, system, semi))
            particles = collect(TrixiParticles.each_active_particle(system))

            # Each particle is identified by its position
            positions_ = [Tuple(u[:, particle]) for particle in particles]
            order = sortperm(positions_)
            return positions_[order], dv_[:, particles[order]], du_[:, particles[order]]
        end

        # The shifting velocity of the `UpdateCallback` (after the update of the systems and
        # the neighborhood search), kept until the next time step
        TrixiParticles.update_systems_and_nhs(v_ode, u_ode, semi, 0.0)
        TrixiParticles.update_shifting_from_callback!(system,
                                                      TrixiParticles.shifting_technique(system),
                                                      v_ode, u_ode, semi)
        @test any(!iszero, system.cache.delta_v)
        positions, dv, du = right_hand_side()

        # The `affect!` of the `SortingCallback`
        index_order() = [Tuple(u[:, particle])
                         for particle in TrixiParticles.each_active_particle(system)]
        order_before = index_order()
        callback = SortingCallback(interval=1)
        integrator = (; p=ode.p, u=ode.u0, t=0.0)
        TrixiParticles.derivative_discontinuity!(::NamedTuple, _) = nothing
        callback.affect!(integrator)
        @test index_order() != order_before
        positions_sorted, dv_sorted, du_sorted = right_hand_side()

        @test !any(isnan, dv)
        @test positions_sorted == positions
        # The sums over the neighbors run in another order
        @test isapprox(dv_sorted, dv, rtol=1e-12)
        @test isapprox(du_sorted, du, rtol=1e-12)
    end

    @testset "Illegal Input" begin
        error_str = "setting both `interval` and `dt` is not supported"
        @test_throws ArgumentError(error_str) SortingCallback(dt=0.1, interval=1)
    end
end
