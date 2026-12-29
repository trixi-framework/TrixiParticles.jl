@testset verbose=true "Refinement Callback" begin
    @testset verbose=true "Default Startup Rounds" begin
        function refinement_(; min_spacing=0.05, max_spacing=0.1, spacing_ratio=1.2)
            return TrixiParticles.ParticleRefinement(; spacing_ratio, min_spacing,
                                                     max_spacing, reference_density=1000.0)
        end

        # `ceil(log(0.1 / 0.05) / log(1.2)) = 4` levels, three rounds per level
        @test TrixiParticles.default_n_startup_rounds(refinement_()) == 12

        # At least three rounds without a spacing band
        @test TrixiParticles.default_n_startup_rounds(refinement_(min_spacing=0.1)) == 3

        # Three levels, but the quotient of the logarithms is just above 3 in `Float64`
        min_spacing = 0.1 / 1.1^3
        @test log(0.1 / min_spacing) / log(1.1) > 3
        @test TrixiParticles.default_n_startup_rounds(refinement_(; min_spacing,
                                                                  spacing_ratio=1.1)) == 9

        # All systems are refined in every round, so the system that needs the most rounds
        # determines the number. Systems without refinement need none.
        systems = map((refinement_(), refinement_(min_spacing=0.1), nothing)) do refinement
            fluid = RectangularShape(0.1, (2, 2), (0.0, 0.0), density=1000.0)
            return EntropicallyDampedSPHSystem(fluid;
                                               smoothing_kernel=WendlandC2Kernel{2}(),
                                               smoothing_length=0.12, sound_speed=10.0,
                                               particle_refinement=refinement)
        end
        @test TrixiParticles.default_n_startup_rounds(systems) == 12
        @test TrixiParticles.default_n_startup_rounds(systems[2:3]) == 3
        @test TrixiParticles.default_n_startup_rounds(systems[3:3]) == 0
    end

    @testset verbose=true "ParticleRefinement Constructor" begin
        function refinement_(; min_spacing=0.05, max_spacing=0.1, spacing_ratio=1.2,
                             smoothing_length_factor=1.2, reference_density=1000.0)
            return TrixiParticles.ParticleRefinement(; spacing_ratio, min_spacing,
                                                     max_spacing, smoothing_length_factor,
                                                     reference_density)
        end

        error_str = "`spacing_ratio` must be larger than 1"
        @test_throws ArgumentError(error_str) refinement_(spacing_ratio=1.0)
        error_str = "`min_spacing` must be positive and not larger than `max_spacing`"
        @test_throws ArgumentError(error_str) refinement_(min_spacing=0.2)
        @test_throws ArgumentError(error_str) refinement_(min_spacing=0.0)
        error_str = "`smoothing_length_factor` must be positive"
        @test_throws ArgumentError(error_str) refinement_(smoothing_length_factor=0.0)
        error_str = "`reference_density` must be positive"
        @test_throws ArgumentError(error_str) refinement_(reference_density=0.0)
    end

    @testset verbose=true "Show of ParticleRefinement" begin
        refinement = TrixiParticles.ParticleRefinement(; spacing_ratio=1.2,
                                                       min_spacing=0.05, max_spacing=0.1,
                                                       reference_density=1000.0)
        @test repr(refinement) ==
              "ParticleRefinement(spacing_ratio=1.2, min_spacing=0.05, max_spacing=0.1)"

        show_box = """
            ┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
            │ ParticleRefinement                                                                               │
            │ ══════════════════                                                                               │
            │ spacing ratio: ………………………………………… 1.2                                                              │
            │ min spacing: ……………………………………………… 0.05                                                             │
            │ max spacing: ……………………………………………… 0.1                                                              │
            │ smoothing length factor: ……………… 1.2                                                              │
            │ reference density: ……………………………… 1000.0                                                           │
            │ refinement criteria: ………………………… SpatialRefinementCriterion                                       │
            │ splitting pattern: ……………………………… HexagonalSplitting                                               │
            │ max mass factor: …………………………………… 1.05                                                             │
            │ min mass factor: …………………………………… 0.5                                                              │
            │ shifting technique: …………………………… ShiftingHaftu(max_iterations=100…eta=0.5, max_shift_factor=0.05) │
            └──────────────────────────────────────────────────────────────────────────────────────────────────┘"""
        @test repr("text/plain", refinement) == show_box
    end

    @testset verbose=true "Show" begin
        callback = TrixiParticles.ParticleRefinementCallback()
        @test repr(callback) == "ParticleRefinementCallback(interval=1)"

        show_box = """
            ┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
            │ ParticleRefinementCallback                                                                       │
            │ ══════════════════════════                                                                       │
            │ interval: ……………………………………………………… 1                                                                │
            │ n_startup_rounds: ………………………………… auto                                                             │
            └──────────────────────────────────────────────────────────────────────────────────────────────────┘"""
        @test repr("text/plain", callback) == show_box

        callback = TrixiParticles.ParticleRefinementCallback(dt=0.1)
        @test repr(callback) == "ParticleRefinementCallback(dt=0.1)"

        show_box = """
            ┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
            │ ParticleRefinementCallback                                                                       │
            │ ══════════════════════════                                                                       │
            │ dt: ……………………………………………………………………… 0.1                                                              │
            │ n_startup_rounds: ………………………………… auto                                                             │
            └──────────────────────────────────────────────────────────────────────────────────────────────────┘"""
        @test repr("text/plain", callback) == show_box

        error_str = "setting both `interval` and `dt` is not supported"
        @test_throws ArgumentError(error_str) TrixiParticles.ParticleRefinementCallback(interval=2,
                                                                                        dt=0.1)
        error_str = "`interval` must be positive"
        @test_throws ArgumentError(error_str) TrixiParticles.ParticleRefinementCallback(interval=0)
        error_str = "`n_startup_rounds` must be a non-negative integer"
        @test_throws ArgumentError(error_str) TrixiParticles.ParticleRefinementCallback(n_startup_rounds=-1)
    end

    # A fluid at `max_spacing` in a tank with walls at `min_spacing`, so the startup
    # refines the fluid near the walls
    particle_spacing = 0.1
    reference_density = 1000.0
    sound_speed = 10.0
    smoothing_kernel = WendlandC2Kernel{2}()
    smoothing_length = 1.2 * particle_spacing
    state_equation = StateEquationCole(; sound_speed, reference_density, exponent=7)

    # The wall spacing is `particle_spacing / 2 = 0.05`
    tank = RectangularTank(particle_spacing, (0.6, 0.6), (0.6, 0.8), reference_density;
                           n_layers=4, spacing_ratio=2)
    wall_spacing = tank.boundary.particle_spacing
    boundary_model = BoundaryModelDummyParticles(tank.boundary.density, tank.boundary.mass,
                                                 AdamiPressureExtrapolation(),
                                                 smoothing_kernel, 1.2 * wall_spacing;
                                                 state_equation)

    refinement = TrixiParticles.ParticleRefinement(; spacing_ratio=1.2,
                                                   min_spacing=wall_spacing,
                                                   max_spacing=particle_spacing,
                                                   reference_density)

    # The default update strategy does not support inactive particles
    neighborhood_search = GridNeighborhoodSearch{2}(update_strategy=SerialUpdate())

    function create_integrator(callbacks...; particle_refinement=refinement,
                               buffer_size=10, tspan=(0.0, 1.0), kwargs...)
        fluid_system = EntropicallyDampedSPHSystem(tank.fluid; smoothing_kernel,
                                                   smoothing_length, sound_speed,
                                                   particle_refinement,
                                                   buffer_size, kwargs...)
        semi = Semidiscretization(fluid_system,
                                  WallBoundarySystem(tank.boundary, boundary_model);
                                  neighborhood_search,
                                  parallelization_backend=SerialBackend())
        ode = semidiscretize(semi, tspan)

        return init(ode, SymplecticPositionVerlet(), dt=1e-4, save_everystep=false,
                    callback=CallbackSet(callbacks...))
    end

    n_initial = nparticles(tank.fluid)
    count_active(system) = length(TrixiParticles.each_active_particle(system))

    callbacks = [
        ("`interval`", TrixiParticles.ParticleRefinementCallback()),
        # The `PeriodicCallback` passes its own `initialize` to the startup
        ("`dt`", TrixiParticles.ParticleRefinementCallback(dt=0.01))
    ]

    @testset verbose=true "Startup With $name" for (name, callback) in callbacks
        integrator = create_integrator(callback)
        (; semi) = integrator.p
        fluid_system = semi.systems[1]
        v_ode, u_ode = integrator.u.x

        n_active = count_active(fluid_system)

        # The startup splits the particles near the walls
        @test n_active > n_initial

        # The integrator has the size of the resized systems
        sizes_u, sizes_v = TrixiParticles.sizes_uv(semi.systems)
        @test length(v_ode) == sum(sizes_v)
        @test length(u_ode) == sum(sizes_u)

        # Before the startup, all particles have the target spacing `particle_spacing`.
        # Afterwards, the particles next to the walls have the wall spacing,
        # and the others lie in the band between both spacings.
        u = TrixiParticles.wrap_u(u_ode, fluid_system, semi)
        active = collect(TrixiParticles.each_active_particle(fluid_system))
        target_spacing = fluid_system.cache.target_spacing[active]
        x = u[1, active]
        y = u[2, active]
        near_wall = min.(x, 0.6 .- x, y) .< wall_spacing

        @test count(near_wall) > 0
        @test all(target_spacing[near_wall] .≈ wall_spacing)
        @test all(wall_spacing - eps() .<= target_spacing .<= particle_spacing + eps())
        @test maximum(target_spacing) > wall_spacing

        # Splitting and merging conserve the mass
        @test sum(fluid_system.mass[active]) ≈ sum(tank.fluid.mass)

        # Time integration works with the resized integrator
        for _ in 1:3
            step!(integrator)
        end
        @test integrator.t > 0
        @test all(isfinite, TrixiParticles.wrap_v(v_ode, fluid_system, semi))
        @test all(isfinite, TrixiParticles.wrap_u(u_ode, fluid_system, semi))
    end

    @testset verbose=true "Missing `SystemBuffer` With $name" for (name,
                                                                   callback) in callbacks
        # Refinement would only fail at the first split, so the startup throws before
        error_str = "particle refinement requires a `SystemBuffer`. Pass `buffer_size` " *
                    "to the `EntropicallyDampedSPHSystem` when using `particle_refinement`."
        @test_throws ArgumentError(error_str) create_integrator(callback;
                                                                buffer_size=nothing)
    end

    @testset verbose=true "Order of Callbacks" begin
        # Without a startup, the refinement in the first time step splits the particles.
        # The `UpdateCallback` comes first, so the shifting velocity of the particles
        # that the refinement adds or moves would be stale without the update
        # in the refinement callback. The shifting velocity is computed from the speed
        # of sound, since the fluid is at rest.
        integrator = create_integrator(UpdateCallback(),
                                       TrixiParticles.ParticleRefinementCallback(n_startup_rounds=0);
                                       shifting_technique=ParticleShiftingTechnique(v_max_factor=0,
                                                                                    sound_speed_factor=0.1))
        (; semi) = integrator.p
        fluid_system = semi.systems[1]
        v_ode, u_ode = integrator.u.x

        @test count_active(fluid_system) == n_initial

        step!(integrator)

        @test count_active(fluid_system) > n_initial

        # The new particles are in slots that were inactive when the `UpdateCallback`
        # computed the shifting velocities, so their values would be stale (zero)
        # without the update in the refinement callback
        delta_v = copy(fluid_system.cache.delta_v)
        new_particles = filter(>(n_initial),
                               collect(TrixiParticles.each_active_particle(fluid_system)))
        @test any(particle -> !iszero(TrixiParticles.delta_v(fluid_system, particle)),
                  new_particles)

        # Recompute the shifting velocity like the `UpdateCallback`
        TrixiParticles.update_systems_and_nhs(v_ode, u_ode, semi, integrator.t)
        TrixiParticles.update_shifting_from_callback!(fluid_system,
                                                      TrixiParticles.shifting_technique(fluid_system),
                                                      v_ode, u_ode, semi)

        @test fluid_system.cache.delta_v ≈ delta_v
    end

    @testset verbose=true "No Refinement After the Last Step" begin
        # Three time steps, and the refinement interval is longer
        callback = TrixiParticles.ParticleRefinementCallback(interval=1000,
                                                             n_startup_rounds=0)
        integrator = create_integrator(callback; tspan=(0.0, 3e-4))
        fluid_system = integrator.p.semi.systems[1]

        solve!(integrator)

        @test integrator.t ≈ 3e-4
        @test count_active(fluid_system) == n_initial

        # The condition depends on the number of accepted steps only
        n_steps = integrator.stats.naccept
        for interval in (n_steps, n_steps + 1)
            callback_ = TrixiParticles.ParticleRefinementCallback(; interval)
            @test callback_.condition(integrator.u, integrator.t, integrator) ==
                  (interval == n_steps)
        end
    end

    @testset verbose=true "Inactive Particles in `drift!`" begin
        # The entries of the inactive particles in `du_ode` are uninitialized after
        # the integrator is resized. `drift!` sets them to zero.
        fluid_system = EntropicallyDampedSPHSystem(tank.fluid; smoothing_kernel,
                                                   smoothing_length, sound_speed,
                                                   particle_refinement=refinement,
                                                   buffer_size=10)
        semi = Semidiscretization(fluid_system; neighborhood_search,
                                  parallelization_backend=SerialBackend())
        ode = semidiscretize(semi, (0.0, 1.0))
        v_ode, u_ode = ode.u0.x
        du_ode = fill(NaN, length(u_ode))

        TrixiParticles.drift!(du_ode, v_ode, u_ode, ode.p, 0.0)

        fluid_system = ode.p.semi.systems[1]
        du = TrixiParticles.wrap_u(du_ode, fluid_system, ode.p.semi)
        inactive = setdiff(axes(du, 2), TrixiParticles.each_active_particle(fluid_system))

        @test length(inactive) == 10
        @test all(iszero(du[i, particle]) for i in axes(du, 1), particle in inactive)
        @test all(isfinite, du_ode)
    end

    @testset verbose=true "`dt` Variant Skips Final Time" begin
        integrator = create_integrator(TrixiParticles.ParticleRefinementCallback(dt=0.0002,
                                                                                 n_startup_rounds=0);
                                       tspan=(0.0, 0.0002))
        solve!(integrator)
        fluid_system = integrator.p.semi.systems[1]
        @test count_active(fluid_system) == n_initial
    end

    @testset verbose=true "Early Return Without Refined Systems" begin
        fluid_system = EntropicallyDampedSPHSystem(tank.fluid; smoothing_kernel,
                                                   smoothing_length, sound_speed)
        semi = Semidiscretization(fluid_system; neighborhood_search,
                                  parallelization_backend=SerialBackend())
        ode = semidiscretize(semi, (0.0, 0.0002))
        integrator = init(ode, SymplecticPositionVerlet(), dt=1e-4, save_everystep=false,
                          callback=TrixiParticles.ParticleRefinementCallback())
        @test integrator.p.semi.systems[1] === semi.systems[1]
        step!(integrator)
        @test integrator.t > 0
    end

    @testset verbose=true "WCSPH Startup and Resize" begin
        fluid_system = WeaklyCompressibleSPHSystem(tank.fluid; smoothing_kernel,
                                                   smoothing_length, state_equation,
                                                   density_calculator=ContinuityDensity(),
                                                   particle_refinement=refinement,
                                                   buffer_size=10)
        semi = Semidiscretization(fluid_system,
                                  WallBoundarySystem(tank.boundary, boundary_model);
                                  neighborhood_search,
                                  parallelization_backend=SerialBackend())
        ode = semidiscretize(semi, (0.0, 0.001))
        integrator = init(ode, SymplecticPositionVerlet(), dt=1e-4, save_everystep=false,
                          callback=TrixiParticles.ParticleRefinementCallback())
        fluid_system = integrator.p.semi.systems[1]

        @test count_active(fluid_system) > n_initial
        for _ in 1:3
            step!(integrator)
        end
        @test all(isfinite, integrator.u)
    end

    @testset verbose=true "PolyesterBackend Startup" begin
        fluid_system = EntropicallyDampedSPHSystem(tank.fluid; smoothing_kernel,
                                                   smoothing_length, sound_speed,
                                                   particle_refinement=refinement,
                                                   buffer_size=10)
        semi = Semidiscretization(fluid_system,
                                  WallBoundarySystem(tank.boundary, boundary_model);
                                  neighborhood_search,
                                  parallelization_backend=PolyesterBackend())
        ode = semidiscretize(semi, (0.0, 0.001))
        integrator = init(ode, SymplecticPositionVerlet(), dt=1e-4, save_everystep=false,
                          callback=TrixiParticles.ParticleRefinementCallback())
        @test count_active(integrator.p.semi.systems[1]) > n_initial
    end

    @testset verbose=true "KernelAbstractions.CPU() Float32" begin
        tank32 = RectangularTank(0.1f0, (0.6f0, 0.6f0), (0.6f0, 0.8f0), 1000.0f0;
                                 n_layers=4, spacing_ratio=2, coordinates_eltype=Float32)
        wall_spacing32 = tank32.boundary.particle_spacing
        se32 = StateEquationCole(; sound_speed=10.0f0, reference_density=1000.0f0,
                                 exponent=7)
        bm32 = BoundaryModelDummyParticles(tank32.boundary.density, tank32.boundary.mass,
                                           AdamiPressureExtrapolation(),
                                           WendlandC2Kernel{2}(), 1.2f0 * wall_spacing32;
                                           state_equation=se32)
        ref32 = TrixiParticles.ParticleRefinement(; spacing_ratio=1.2f0,
                                                  min_spacing=wall_spacing32,
                                                  max_spacing=0.1f0,
                                                  reference_density=1000.0f0)
        fs32 = EntropicallyDampedSPHSystem(tank32.fluid;
                                           smoothing_kernel=WendlandC2Kernel{2}(),
                                           smoothing_length=0.12f0, sound_speed=10.0f0,
                                           particle_refinement=ref32, buffer_size=10)
        nhs32 = GridNeighborhoodSearch{2}(;
                                          cell_list=FullGridCellList(;
                                                                     min_corner=[-0.3f0,
                                                                         -0.3f0],
                                                                     max_corner=[1.0f0,
                                                                         1.2f0],
                                                                     max_points_per_cell=100),
                                          update_strategy=ParallelUpdate())
        semi32 = Semidiscretization(fs32, WallBoundarySystem(tank32.boundary, bm32);
                                    neighborhood_search=nhs32,
                                    parallelization_backend=TrixiParticles.KernelAbstractions.CPU())
        ode32 = semidiscretize(semi32, (0.0f0, 0.001f0))
        integrator32 = init(ode32, SymplecticPositionVerlet(), dt=1.0f-4,
                            save_everystep=false,
                            callback=TrixiParticles.ParticleRefinementCallback())
        @test count_active(integrator32.p.semi.systems[1]) > nparticles(tank32.fluid)
        for _ in 1:3
            step!(integrator32)
        end
        @test eltype(integrator32.u) == Float32
        @test all(isfinite, integrator32.u)
    end
end
