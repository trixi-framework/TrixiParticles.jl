@testset verbose=true "Restart" begin
    # A fluid at `max_spacing` in a tank with walls at `min_spacing`, so the startup
    # refines the fluid near the walls (as in "callback.jl")
    particle_spacing = 0.1
    reference_density = 1000.0
    sound_speed = 10.0
    smoothing_kernel = WendlandC2Kernel{2}()
    smoothing_length = 1.2 * particle_spacing
    state_equation = StateEquationCole(; sound_speed, reference_density, exponent=7)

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

    buffer_size = 10

    # Create new systems for every simulation, as in a new Julia session
    function create_semi(; particle_refinement=refinement)
        fluid_system = EntropicallyDampedSPHSystem(tank.fluid; smoothing_kernel,
                                                   smoothing_length, sound_speed,
                                                   density_calculator=ContinuityDensity(),
                                                   particle_refinement, buffer_size)
        boundary_system = WallBoundarySystem(tank.boundary, boundary_model)

        return Semidiscretization(fluid_system, boundary_system; neighborhood_search,
                                  parallelization_backend=SerialBackend())
    end

    function create_integrator(ode)
        return init(ode, SymplecticPositionVerlet(), dt=1e-4, save_everystep=false,
                    callback=TrixiParticles.ParticleRefinementCallback())
    end

    count_active(system) = length(TrixiParticles.each_active_particle(system))

    # The data of the active particles, in the order in which they are written
    function active_data(system, v_ode, u_ode, semi)
        v = TrixiParticles.wrap_v(v_ode, system, semi)
        u = TrixiParticles.wrap_u(u_ode, system, semi)
        particles = collect(TrixiParticles.each_active_particle(system))

        return (; u=Array(u)[:, particles], v=Array(v)[:, particles],
                mass=TrixiParticles.hydrodynamic_mass.(Ref(system), particles),
                smoothing_length=TrixiParticles.smoothing_length.(Ref(system), particles),
                target_spacing=system.cache.target_spacing[particles])
    end

    output_directory = mktempdir()
    restart_files = (joinpath(output_directory, "fluid_1.vtu"),
                     joinpath(output_directory, "boundary_1.vtu"))

    # Run the startup and a few time steps, then write the restart files
    integrator = create_integrator(semidiscretize(create_semi(), (0.0, 1.0)))
    for _ in 1:3
        step!(integrator)
    end
    (; semi) = integrator.p
    fluid_system = semi.systems[1]
    v_ode, u_ode = integrator.u.x
    trixi2vtk(integrator.u, semi, integrator.t; output_directory, overwrite=false)

    n_active = count_active(fluid_system)
    data_written = active_data(fluid_system, v_ode, u_ode, semi)

    @testset verbose=true "Particle Data" begin
        # The startup has added more particles than the buffer of a new system can hold
        @test n_active > nparticles(tank.fluid) + buffer_size

        ode = semidiscretize(create_semi(), (0.0, 1.0); restart_with=restart_files)
        semi_restart = ode.p.semi
        fluid_restart = semi_restart.systems[1]
        v_ode_restart, u_ode_restart = ode.u0.x

        @test ode.tspan[1] == integrator.t

        # The system is resized and has `buffer_size` free particles
        @test nparticles(fluid_restart) == n_active + buffer_size
        @test count_active(fluid_restart) == n_active
        sizes_u, sizes_v = TrixiParticles.sizes_uv(semi_restart.systems)
        @test length(v_ode_restart) == sum(sizes_v)
        @test length(u_ode_restart) == sum(sizes_u)

        # The particles are restored exactly
        data_restart = active_data(fluid_restart, v_ode_restart, u_ode_restart,
                                   semi_restart)
        @test data_restart == data_written

        # The inactive particles have the values of new particles (see `resize_system!`)
        inactive = (n_active + 1):nparticles(fluid_restart)
        @test all(==(reference_density * particle_spacing^2),
                  fluid_restart.mass[inactive])
        @test all(==(smoothing_length), fluid_restart.smoothing_length[inactive])
        @test all(==(particle_spacing), fluid_restart.cache.target_spacing[inactive])

        # The particles are already graded, so the callback skips the startup
        @test !fluid_restart.cache.needs_startup[]
        integrator_restart = create_integrator(ode)
        @test active_data(fluid_restart, integrator_restart.u.x..., semi_restart) ==
              data_written

        # Time integration continues with refinement
        for _ in 1:3
            step!(integrator_restart)
        end
        @test integrator_restart.t > integrator.t
        @test all(isfinite, integrator_restart.u)
    end

    @testset verbose=true "No Resize" begin
        # Files written before the startup have the particles of the initial condition,
        # which fit into a new system with its full buffer
        output_directory_initial = mktempdir()
        semi_initial = create_semi()
        ode_initial = semidiscretize(semi_initial, (0.0, 1.0))
        trixi2vtk(ode_initial.u0, semi_initial, 0.0;
                  output_directory=output_directory_initial, overwrite=false)
        files_initial = (joinpath(output_directory_initial, "fluid_1.vtu"),
                         joinpath(output_directory_initial, "boundary_1.vtu"))

        ode = semidiscretize(create_semi(), (0.0, 1.0); restart_with=files_initial)
        fluid_restart = ode.p.semi.systems[1]
        @test nparticles(fluid_restart) == nparticles(tank.fluid) + buffer_size
        @test count_active(fluid_restart) == nparticles(tank.fluid)
    end

    @testset verbose=true "Startup Without Restart" begin
        # A new `semidiscretize` without restart files runs the startup again
        ode = semidiscretize(create_semi(), (0.0, 1.0))
        @test ode.p.semi.systems[1].cache.needs_startup[]
    end

    @testset verbose=true "Files Without Refinement Data" begin
        # Files written by a simulation without refinement
        output_directory_uniform = mktempdir()
        semi_uniform = create_semi(particle_refinement=nothing)
        ode_uniform = semidiscretize(semi_uniform, (0.0, 1.0))
        trixi2vtk(ode_uniform.u0, semi_uniform, 0.0;
                  output_directory=output_directory_uniform, overwrite=false)
        files_uniform = (joinpath(output_directory_uniform, "fluid_1.vtu"),
                         joinpath(output_directory_uniform, "boundary_1.vtu"))

        error_str = "restart file '$(files_uniform[1])' has no field(s) 'mass', " *
                    "'smoothing_length', 'target_spacing'. Systems with particle " *
                    "refinement can only be restarted from files that were written by " *
                    "a simulation with particle refinement."
        @test_throws ArgumentError(error_str) semidiscretize(create_semi(), (0.0, 1.0);
                                                             restart_with=files_uniform)
    end

    @testset verbose=true "`restart_with!`" begin
        error_str = "`restart_with!` is not supported with particle refinement. " *
                    "Restart from the VTK files of the simulation with " *
                    "`semidiscretize(semi, tspan; restart_with)` instead."
        @test_throws ArgumentError(error_str) restart_with!(semi, integrator.sol)
    end

    @testset verbose=true "Open Boundary" begin
        # The open boundary carries the masses and smoothing lengths of fluid particles
        fluid = RectangularShape(particle_spacing, (5, 5), (0.0, 0.0);
                                 density=reference_density)
        boundary_zone = BoundaryZone(; boundary_face=([0.0, 0.0], [0.0, 0.5]),
                                     face_normal=[1.0, 0.0], boundary_type=InFlow(),
                                     open_boundary_layers=5, density=reference_density,
                                     particle_spacing=wall_spacing)

        function create_semi_open_boundary()
            fluid_system = EntropicallyDampedSPHSystem(fluid; smoothing_kernel,
                                                       smoothing_length, sound_speed,
                                                       density_calculator=ContinuityDensity(),
                                                       particle_refinement=refinement,
                                                       buffer_size=4)
            open_boundary = OpenBoundarySystem(boundary_zone; fluid_system, buffer_size=4,
                                               boundary_model=BoundaryModelDynamicalPressureZhang())

            return Semidiscretization(fluid_system, open_boundary; neighborhood_search,
                                      parallelization_backend=SerialBackend())
        end

        semi_ob = create_semi_open_boundary()
        ode = semidiscretize(semi_ob, (0.0, 1.0))
        open_boundary = semi_ob.systems[2]

        # A particle that came from the refined fluid
        TrixiParticles.set_particle_mass!(open_boundary, 2, 0.123)
        TrixiParticles.set_particle_smoothing_length!(open_boundary, 2, 0.0456)

        output_directory_ob = mktempdir()
        trixi2vtk(ode.u0, semi_ob, 0.0; output_directory=output_directory_ob,
                  overwrite=false)
        files = (joinpath(output_directory_ob, "fluid_1.vtu"),
                 joinpath(output_directory_ob, "open_boundary_1.vtu"))

        ode_restart = semidiscretize(create_semi_open_boundary(), (0.0, 1.0);
                                     restart_with=files)
        open_boundary_restart = ode_restart.p.semi.systems[2]
        particles = TrixiParticles.each_active_particle(open_boundary)

        @test count_active(open_boundary_restart) == length(particles)
        @test open_boundary_restart.mass[1:length(particles)] ==
              open_boundary.mass[particles]
        @test open_boundary_restart.smoothing_length[1:length(particles)] ==
              open_boundary.smoothing_length[particles]
        @test open_boundary_restart.mass[2] == 0.123
        @test open_boundary_restart.smoothing_length[2] == 0.0456
    end

    @testset verbose=true "Reusing `ode` After Resize Throws and `needs_startup` Resets" begin
        fluid_system = EntropicallyDampedSPHSystem(tank.fluid; smoothing_kernel,
                                                   smoothing_length, sound_speed,
                                                   particle_refinement=refinement,
                                                   buffer_size=4)
        semi = Semidiscretization(fluid_system,
                                  WallBoundarySystem(tank.boundary, boundary_model);
                                  neighborhood_search,
                                  parallelization_backend=SerialBackend())
        ode = semidiscretize(semi, (0.0, 0.001))
        cb = TrixiParticles.ParticleRefinementCallback()
        integrator = init(ode, SymplecticPositionVerlet(), dt=1e-4, save_everystep=false,
                          callback=cb)

        @test !integrator.p.semi.systems[1].cache.needs_startup[]
        @test_throws ArgumentError("`semi` was resized in place by a previous simulation. " *
                                   "Call `semidiscretize` again before solving.") init(ode,
                                                                                       SymplecticPositionVerlet(),
                                                                                       dt=1e-4,
                                                                                       save_everystep=false,
                                                                                       callback=cb)
    end

    @testset verbose=true "WCSPH Restart" begin
        fluid_wcsph = WeaklyCompressibleSPHSystem(tank.fluid; smoothing_kernel,
                                                  smoothing_length, state_equation,
                                                  density_calculator=ContinuityDensity(),
                                                  particle_refinement=refinement,
                                                  buffer_size=4)
        semi_w = Semidiscretization(fluid_wcsph,
                                    WallBoundarySystem(tank.boundary, boundary_model);
                                    neighborhood_search,
                                    parallelization_backend=SerialBackend())
        ode_w = semidiscretize(semi_w, (0.0, 0.001))
        integrator_w = init(ode_w, SymplecticPositionVerlet(), dt=1e-4,
                            save_everystep=false,
                            callback=TrixiParticles.ParticleRefinementCallback())
        step!(integrator_w)
        semi_w = integrator_w.p.semi
        fs_w = semi_w.systems[1]

        dir_w = mktempdir()
        trixi2vtk(integrator_w.u, semi_w, integrator_w.t; output_directory=dir_w,
                  overwrite=false)
        files_w = (joinpath(dir_w, "fluid_1.vtu"), joinpath(dir_w, "boundary_1.vtu"))

        fluid_wcsph2 = WeaklyCompressibleSPHSystem(tank.fluid; smoothing_kernel,
                                                   smoothing_length, state_equation,
                                                   density_calculator=ContinuityDensity(),
                                                   particle_refinement=refinement,
                                                   buffer_size=4)
        semi_w2 = Semidiscretization(fluid_wcsph2,
                                     WallBoundarySystem(tank.boundary, boundary_model);
                                     neighborhood_search,
                                     parallelization_backend=SerialBackend())
        ode_w_restart = semidiscretize(semi_w2, (0.0, 0.002); restart_with=files_w)
        fs_w_restart = ode_w_restart.p.semi.systems[1]

        @test count_active(fs_w_restart) == count_active(fs_w)
        @test !fs_w_restart.cache.needs_startup[]
        active_w = TrixiParticles.each_active_particle(fs_w)
        @test fs_w_restart.mass[1:length(active_w)] == fs_w.mass[active_w]
    end
end
