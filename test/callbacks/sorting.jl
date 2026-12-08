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

    @testset "Illegal Input" begin
        error_str = "setting both `interval` and `dt` is not supported"
        @test_throws ArgumentError(error_str) SortingCallback(dt=0.1, interval=1)
    end
end
