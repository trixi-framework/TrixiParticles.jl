@testset verbose=true "Fluid" begin
    @trixi_testset "fluid/hydrostatic_water_column_2d.jl" begin
        # Import variables into scope
        trixi_include(@__MODULE__,
                      joinpath(examples_dir(), "fluid",
                               "hydrostatic_water_column_2d.jl"),
                      sol=nothing, ode=nothing)

        # Neighborhood search for `FullGridCellList` test below
        min_corner = minimum(tank.boundary.coordinates, dims=2)
        max_corner = maximum(tank.boundary.coordinates, dims=2)
        cell_list = FullGridCellList(; min_corner, max_corner)
        semi_fullgrid = Semidiscretization(fluid_system, boundary_system,
                                           neighborhood_search=GridNeighborhoodSearch{2}(;
                                                                                         cell_list))
        semi_pairs = Semidiscretization(fluid_system, boundary_system,
                                        neighborhood_search_handler=PairsNHSHandler)

        hydrostatic_water_column_tests = Dict(
            "WCSPH default" => (),
            "with Threads.@threads :static" => (parallelization_backend=ThreadsStaticBackend(),),
            "with Threads.@threads :dynamic" => (parallelization_backend=ThreadsDynamicBackend(),),
            "with SerialBackend" => (parallelization_backend=SerialBackend(),),
            "WCSPH with FullGridCellList" => (semi=semi_fullgrid,),
            "WCSPH with PairsNHSHandler" => (semi=semi_pairs,),
            "WCSPH with SortingCallback" => (extra_callback=SortingCallback(dt=0.02),),
            "WCSPH with source term damping" => (source_terms=SourceTermDamping(damping_coefficient=1e-4),),
            "WCSPH with SummationDensity" => (fluid_density_calculator=SummationDensity(),
                                              clip_negative_pressure=true),
            "WCSPH with ViscosityAdami" => (
                                            # from 0.02*10.0*1.2*0.05/8
                                            viscosity_fluid=ViscosityAdami(nu=0.0015),),
            "WCSPH with ViscosityMorris" => (
                                             # from 0.02*10.0*1.2*0.05/8
                                             viscosity_fluid=ViscosityMorris(nu=0.0015),),
            "WCSPH with ViscosityAdami and SummationDensity" => (
                                                                 # from 0.02*10.0*1.2*0.05/8
                                                                 viscosity_fluid=ViscosityAdami(nu=0.0015),
                                                                 fluid_density_calculator=SummationDensity(),
                                                                 clip_negative_pressure=true),
            "WCSPH with ViscosityMorris and SummationDensity" => (
                                                                  # from 0.02*10.0*1.2*0.05/8
                                                                  viscosity_fluid=ViscosityMorris(nu=0.0015),
                                                                  fluid_density_calculator=SummationDensity(),
                                                                  clip_negative_pressure=true),
            "WCSPH with smoothing_length=1.3" => (smoothing_length=1.3 *
                                                                   fluid_particle_spacing,),
            "WCSPH with SchoenbergQuarticSplineKernel" => (smoothing_length=1.1 *
                                                                            fluid_particle_spacing,
                                                           smoothing_kernel=SchoenbergQuarticSplineKernel{2}()),
            "WCSPH with SchoenbergQuinticSplineKernel" => (smoothing_length=1.1 *
                                                                            fluid_particle_spacing,
                                                           smoothing_kernel=SchoenbergQuinticSplineKernel{2}()),
            "WCSPH with WendlandC2Kernel" => (smoothing_length=1.5 * fluid_particle_spacing,
                                              smoothing_kernel=WendlandC2Kernel{2}()),
            "WCSPH with WendlandC4Kernel" => (smoothing_length=1.75 *
                                                               fluid_particle_spacing,
                                              smoothing_kernel=WendlandC4Kernel{2}()),
            "WCSPH with WendlandC6Kernel" => (smoothing_length=2.0 * fluid_particle_spacing,
                                              smoothing_kernel=WendlandC6Kernel{2}()),
            "EDAC with source term damping" => (source_terms=SourceTermDamping(damping_coefficient=1e-4),
                                                fluid_system=EntropicallyDampedSPHSystem(tank.fluid;
                                                                                         smoothing_kernel,
                                                                                         smoothing_length,
                                                                                         sound_speed,
                                                                                         viscosity=viscosity_fluid,
                                                                                         density_calculator=ContinuityDensity(),
                                                                                         acceleration=(0.0,
                                                                                                       -gravity))),
            "EDAC with SummationDensity" => (fluid_system=EntropicallyDampedSPHSystem(tank.fluid;
                                                                                      smoothing_kernel,
                                                                                      smoothing_length,
                                                                                      sound_speed,
                                                                                      viscosity=viscosity_fluid,
                                                                                      density_calculator=SummationDensity(),
                                                                                      acceleration=(0.0,
                                                                                                    -gravity)),),
            "EDAC with ViscosityAdami" => (fluid_system=EntropicallyDampedSPHSystem(tank.fluid;
                                                                                    smoothing_kernel,
                                                                                    smoothing_length,
                                                                                    sound_speed,
                                                                                    viscosity=ViscosityAdami(nu=0.0015),
                                                                                    density_calculator=ContinuityDensity(),
                                                                                    acceleration=(0.0,
                                                                                                  -gravity)),),
            "EDAC with ViscosityMorris" => (fluid_system=EntropicallyDampedSPHSystem(tank.fluid;
                                                                                     smoothing_kernel,
                                                                                     smoothing_length,
                                                                                     sound_speed,
                                                                                     viscosity=ViscosityMorris(nu=0.0015),
                                                                                     density_calculator=ContinuityDensity(),
                                                                                     acceleration=(0.0,
                                                                                                   -gravity)),)
        )

        for (test_description, kwargs) in hydrostatic_water_column_tests
            @testset "$test_description" begin
                println("═"^100)
                println("$test_description")

                @trixi_test_nowarn trixi_include(@__MODULE__,
                                                 joinpath(examples_dir(), "fluid",
                                                          "hydrostatic_water_column_2d.jl");
                                                 kwargs...)

                @test sol.retcode == ReturnCode.Success
                if test_description == "WCSPH with PairsNHSHandler"
                    @test semi.neighborhood_search_handler isa
                          TrixiParticles.PairsNHSHandler
                end
                @test count_rhs_allocations(sol) == 0
            end
        end
    end

    @trixi_testset "fluid/oscillating_drop_2d.jl" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "oscillating_drop_2d.jl"))
        @test sol.retcode == ReturnCode.Success
        # This error varies between serial and multithreaded runs
        @test isapprox(error_A, 0, atol=2e-4)
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/hydrostatic_water_column_3d.jl" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "hydrostatic_water_column_3d.jl"),
                                         tspan=(0.0, 0.1))
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/hydrostatic_water_column_3d.jl with SummationDensity" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "hydrostatic_water_column_3d.jl"),
                                         tspan=(0.0, 0.1),
                                         fluid_density_calculator=SummationDensity(),
                                         clip_negative_pressure=true)
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/accelerated_tank_2d.jl" begin
        @trixi_test_nowarn trixi_include(@__MODULE__, tspan=(0.0, 0.5),
                                         joinpath(examples_dir(), "fluid",
                                                  "accelerated_tank_2d.jl"))
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/dam_break_2d.jl" begin
        # Import variables into scope
        trixi_include(@__MODULE__, joinpath(examples_dir(), "fluid", "dam_break_2d.jl"),
                      boundary_layers=1, spacing_ratio=3, sol=nothing, semi=nothing,
                      ode=nothing)

        dam_break_tests = Dict(
            "default" => (),
            "with SummationDensity" => (fluid_density_calculator=SummationDensity(),
                                        clip_negative_pressure=true),
            "with DensityDiffusionMolteniColagrossi" => (density_diffusion=DensityDiffusionMolteniColagrossi(delta=0.1),),
            "no density diffusion" => (density_diffusion=nothing,),
            "with KernelAbstractions" => (parallelization_backend=TrixiParticles.KernelAbstractions.CPU(),),
            "with BoundaryModelMonaghanKajtar" => (boundary_model=BoundaryModelMonaghanKajtar(gravity,
                                                                                              spacing_ratio,
                                                                                              boundary_particle_spacing,
                                                                                              tank.boundary.mass),
                                                   boundary_layers=1, spacing_ratio=3),
            "with SurfaceTensionAkinci" => (surface_tension=SurfaceTensionAkinci(surface_tension_coefficient=0.025),
                                            fluid_particle_spacing=0.5 *
                                                                   fluid_particle_spacing,
                                            smoothing_kernel=SchoenbergCubicSplineKernel{2}(),
                                            smoothing_length=0.5 *
                                                             fluid_particle_spacing,
                                            correction=AkinciFreeSurfaceCorrection(fluid_density),
                                            density_diffusion=nothing,
                                            adhesion_coefficient=0.05,
                                            sound_speed=100.0,
                                            reference_particle_spacing=fluid_particle_spacing)
        )

        for (test_description, kwargs) in dam_break_tests
            @testset "$test_description" begin
                println("═"^100)
                println("$test_description")

                @trixi_test_nowarn trixi_include(@__MODULE__,
                                                 joinpath(examples_dir(), "fluid",
                                                          "dam_break_2d.jl");
                                                 tspan=(0, 0.1), kwargs...) [
                    r"┌ Info: The desired tank length in y-direction .*\n",
                    r"└ New tank length in y-direction.*\n"
                ]

                @test sol.retcode == ReturnCode.Success
                @test count_rhs_allocations(sol) == 0
            end
        end

        @testset "Float32" begin
            @trixi_test_nowarn trixi_include_changeprecision(Float32,
                                                             @__MODULE__,
                                                             joinpath(examples_dir(),
                                                                      "fluid",
                                                                      "dam_break_2d.jl"),
                                                             tspan=(0, 0.1)) [
                r"┌ Info: The desired tank length in y-direction .*\n",
                r"└ New tank length in y-direction.*\n"
            ]
            @test sol.retcode == ReturnCode.Success
            @test count_rhs_allocations(sol) == 0
            v_ode, u_ode = sol.u[end].x
            @test eltype(v_ode) == Float32
            @test eltype(u_ode) == Float64
        end
    end

    @trixi_testset "fluid/dam_break_2d_iisph.jl" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "dam_break_2d_iisph.jl"),
                                         tspan=(0.0, 0.1)) [
            r"┌ Info: The desired tank length in y-direction .*\n",
            r"└ New tank length in y-direction.*\n"
        ]
        @test sol.retcode == ReturnCode.Success
        if VERSION < v"1.11"
            # For some reason, 1.10 produces allocations here
            @test count_rhs_allocations(sol) <= 32
        else
            @test count_rhs_allocations(sol) == 0
        end
    end

    @trixi_testset "fluid/dam_break_2d_iisph.jl with PressureMirroring" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "dam_break_2d_iisph.jl"),
                                         tspan=(0.0, 0.1),
                                         boundary_density_calculator=PressureMirroring()) [
            r"┌ Info: The desired tank length in y-direction .*\n",
            r"└ New tank length in y-direction.*\n"
        ]
        @test sol.retcode == ReturnCode.Success
        if VERSION < v"1.11"
            # For some reason, 1.10 produces allocations here
            @test count_rhs_allocations(sol) <= 32
        else
            @test count_rhs_allocations(sol) == 0
        end
    end

    @trixi_testset "fluid/dam_break_2d_iisph.jl with AdamiPressureExtrapolation" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "dam_break_2d_iisph.jl"),
                                         tspan=(0.0, 0.1),
                                         boundary_density_calculator=AdamiPressureExtrapolation()) [
            r"┌ Info: The desired tank length in y-direction .*\n",
            r"└ New tank length in y-direction.*\n"
        ]
        @test sol.retcode == ReturnCode.Success
        if VERSION < v"1.11"
            # For some reason, 1.10 produces allocations here
            @test count_rhs_allocations(sol) <= 32
        else
            @test count_rhs_allocations(sol) == 0
        end
    end

    @trixi_testset "fluid/dam_break_2d_iisph.jl with BernoulliPressureExtrapolation" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "dam_break_2d_iisph.jl"),
                                         tspan=(0.0, 0.1),
                                         boundary_density_calculator=BernoulliPressureExtrapolation()) [
            r"┌ Info: The desired tank length in y-direction .*\n",
            r"└ New tank length in y-direction.*\n"
        ]
        @test sol.retcode == ReturnCode.Success
        if VERSION < v"1.11"
            # For some reason, 1.10 produces allocations here
            @test count_rhs_allocations(sol) <= 32
        else
            @test count_rhs_allocations(sol) == 0
        end
    end

    @trixi_testset "fluid/dam_break_2d_iisph.jl with PressureBoundaries" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "dam_break_2d_iisph_pressure_boundaries.jl"),
                                         tspan=(0.0, 0.1)) [
            r"┌ Info: The desired tank length in y-direction .*\n",
            r"└ New tank length in y-direction.*\n"
        ]
        @test sol.retcode == ReturnCode.Success
        if VERSION < v"1.11"
            # For some reason, 1.10 produces allocations here
            @test count_rhs_allocations(sol) <= 32
        else
            @test count_rhs_allocations(sol) == 0
        end
    end

    @trixi_testset "fluid/dam_break_2d_gpu.jl" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "dam_break_2d_gpu.jl"),
                                         tspan=(0.0, 0.1)) [
            r"┌ Info: The desired tank length in y-direction .*\n",
            r"└ New tank length in y-direction.*\n"
        ]
        @test TrixiParticles.get_neighborhood_search(first(semi.systems), semi).cell_list isa
              FullGridCellList
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/dam_break_oil_film_2d.jl" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "dam_break_oil_film_2d.jl"),
                                         tspan=(0.0, 0.05)) [
            r"┌ Info: The desired tank length in y-direction .*\n",
            r"└ New tank length in y-direction.*\n"
        ]
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/dam_break_2phase_2d.jl" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "dam_break_2phase_2d.jl"),
                                         tspan=(0.0, 0.05)) [
            r"┌ Info: The desired tank length in y-direction .*\n",
            r"└ New tank length in y-direction.*\n"
        ]
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/custom_interphase_drag_2d.jl" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "custom_interphase_drag_2d.jl"),
                                         tspan=(0.0, 0.02))
        @test sol.retcode == ReturnCode.Success
        @test semi.interaction_matrix[1, 2] isa InterfacialTangentialDrag
        @test semi.interaction_matrix[2, 1] isa InterfacialTangentialDrag
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/dam_break_3d.jl" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "dam_break_3d.jl"),
                                         tspan=(0.0, 0.1), fluid_particle_spacing=0.1)
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/falling_water_column_2d.jl" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "falling_water_column_2d.jl"),
                                         tspan=(0.0, 0.4))
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/periodic_channel_2d.jl" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "periodic_channel_2d.jl"),
                                         tspan=(0.0, 0.4))
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/periodic_channel_2d.jl with PST" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "periodic_channel_2d.jl"),
                                         tspan=(0.0, 0.2),
                                         shifting_technique=ParticleShiftingTechniqueSun2017(),
                                         extra_callback=UpdateCallback())
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/periodic_channel_2d.jl with TVF" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "periodic_channel_2d.jl"),
                                         tspan=(0.0, 0.2),
                                         shifting_technique=TransportVelocityAdami(background_pressure=50_000.0),
                                         extra_callback=UpdateCallback())
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/periodic_channel_2d.jl with PST and TIC" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "periodic_channel_2d.jl"),
                                         tspan=(0.0, 0.2),
                                         shifting_technique=ParticleShiftingTechniqueSun2017(),
                                         pressure_acceleration=tensile_instability_control,
                                         extra_callback=UpdateCallback())
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/periodic_channel_2d.jl with consistent PST and TIC" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "periodic_channel_2d.jl"),
                                         tspan=(0.0, 0.2),
                                         shifting_technique=ConsistentShiftingSun2019(),
                                         pressure_acceleration=tensile_instability_control,
                                         extra_callback=UpdateCallback())
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/pipe_flow_2d.jl - BoundaryModelCharacteristicsLastiwka (WCSPH)" begin
        @trixi_test_nowarn trixi_include(@__MODULE__, tspan=(0.0, 0.5),
                                         open_boundary_model=BoundaryModelCharacteristicsLastiwka(),
                                         joinpath(examples_dir(), "fluid",
                                                  "pipe_flow_2d.jl"))
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/pipe_flow_2d.jl - BoundaryModelCharacteristicsLastiwka (EDAC)" begin
        @trixi_test_nowarn trixi_include(@__MODULE__, tspan=(0.0, 0.5), wcsph=false,
                                         open_boundary_model=BoundaryModelCharacteristicsLastiwka(),
                                         joinpath(examples_dir(), "fluid",
                                                  "pipe_flow_2d.jl"))
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/pipe_flow_2d.jl - BoundaryModelMirroringTafuni (EDAC)" begin
        @trixi_test_nowarn trixi_include(@__MODULE__, tspan=(0.0, 0.5), wcsph=false,
                                         joinpath(examples_dir(), "fluid",
                                                  "pipe_flow_2d.jl"),
                                         open_boundary_model=BoundaryModelMirroringTafuni(;
                                                                                          mirror_method=ZerothOrderMirroring()),
                                         boundary_type_in=BidirectionalFlow(),
                                         boundary_type_out=BidirectionalFlow())
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/pipe_flow_2d.jl - BoundaryModelMirroringTafuni (WCSPH)" begin
        @trixi_test_nowarn trixi_include(@__MODULE__, tspan=(0.0, 0.5), wcsph=true,
                                         joinpath(examples_dir(), "fluid",
                                                  "pipe_flow_2d.jl"),
                                         open_boundary_model=BoundaryModelMirroringTafuni(;
                                                                                          mirror_method=ZerothOrderMirroring()),
                                         boundary_type_in=BidirectionalFlow(),
                                         boundary_type_out=BidirectionalFlow())
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/pipe_flow_2d.jl - steady state reached (`dt`)" begin
        steady_state_reached = SteadyStateReachedCallback(; dt=0.002, interval_size=5,
                                                          reltol=1e-3)

        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "pipe_flow_2d.jl"),
                                         open_boundary_model=BoundaryModelCharacteristicsLastiwka(),
                                         extra_callback=steady_state_reached,
                                         tspan=(0.0, 1.5), viscosity_boundary=nothing)

        # Make sure that the simulation is terminated after a reasonable amount of time
        @test 0.1 < sol.t[end] < 1.0
        @test sol.retcode == ReturnCode.Terminated
    end

    @trixi_testset "fluid/pipe_flow_3d.jl" begin
        @trixi_test_nowarn trixi_include(@__MODULE__, tspan=(0, 0.1),
                                         joinpath(examples_dir(), "fluid",
                                                  "pipe_flow_3d.jl"))
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/poiseuille_carreau_2d.jl" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "poiseuille_carreau_2d.jl"),
                                         ny=8, tspan=(0.0, 0.001), power_law_index=0.5,
                                         output_directory=mktempdir())
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/poiseuille_flow_2d.jl (WCSPH)" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "poiseuille_flow_2d.jl"),
                                         tspan=(0.0, 0.05))
        @test fluid_system isa WeaklyCompressibleSPHSystem
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/poiseuille_flow_2d.jl (EDAC)" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "poiseuille_flow_2d.jl"),
                                         tspan=(0.0, 0.05), use_wcsph=false)
        @test fluid_system isa EntropicallyDampedSPHSystem
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/poiseuille_flow_3d.jl (WCSPH)" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "poiseuille_flow_3d.jl"),
                                         tspan=(0.0, 0.05)) [
            r"┌ Info: .*edge 2 length.*\n",
            r"└ New edge 2 length.*\n",
            r"┌ Warning: .*boundary face.*\n",
            r"└ @ TrixiParticles .*boundary_zones\.jl:\d+\n"
        ]
        @test fluid_system isa WeaklyCompressibleSPHSystem
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/pulsative_channel_flow_3d.jl" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "pulsative_channel_flow_3d.jl"),
                                         simulation_end_time=0.05) [
            r"┌ Info: .*edge 2 length.*\n",
            r"└ New edge 2 length.*\n",
            r"┌ Warning: .*boundary face.*\n",
            r"└ @ TrixiParticles .*boundary_zones\.jl:\d+\n"
        ]
        @test fluid_system isa WeaklyCompressibleSPHSystem
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/vortex_street_2d.jl" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "vortex_street_2d.jl"),
                                         tspan=(0.0, 0.2))
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/lid_driven_cavity_2d.jl (EDAC)" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "lid_driven_cavity_2d.jl"),
                                         tspan=(0.0, 0.1))
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/lid_driven_cavity_2d.jl (WCSPH)" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "lid_driven_cavity_2d.jl"),
                                         tspan=(0.0, 0.1), wcsph=true)
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "Taylor–Green initial conditions and timestep bounds" begin
        example = joinpath(examples_dir(), "fluid", "taylor_green_vortex_2d.jl")
        dx = 1 / 12 # too few cells for a periodic grid during relaxation
        trixi_include(@__MODULE__, example; particle_spacing=dx, ode=nothing, sol=nothing)
        @test particle_layout === :relaxed
        x = copy(fluid.coordinates)
        @test fluid.pressure ≈ initial_pressure.(eachcol(x))
        @test fluid.velocity ≈ reduce(hcat, initial_velocity.(eachcol(x)))
        @test dtmax * (sound_speed + reference_velocity) / smoothing_length ≈ 0.25

        trixi_include(@__MODULE__, example; particle_spacing=dx, sound_speed=20.0,
                      wcsph=true,
                      ode=nothing, sol=nothing)
        @test density_calculator isa ContinuityDensity && particle_layout === :relaxed
        @test x == fluid.coordinates
        @test dtmax * (sound_speed + reference_velocity) / smoothing_length ≈ 0.25

        trixi_include(@__MODULE__, example; particle_spacing=dx, relaxation_seed=42,
                      ode=nothing, sol=nothing)
        @test x != fluid.coordinates

        # A model override takes precedence over the viscosity inferred from Re. Check
        # the decay, spatial period, pressure units, EOS initialization and viscous cap.
        trixi_include(@__MODULE__, example; box_length=2.0, reference_velocity=3.0,
                      fluid_density=7.0,
                      viscosity=ViscosityMorris(nu=4.0), particle_spacing=2dx,
                      particle_layout=:lattice, wcsph=true, ode=nothing, sol=nothing)
        t = 0.01
        decay = exp(-2 * 4.0 * pi^2 * t)
        @test analytical_velocity((0.5, 0.0), t) ≈ [0.0, 3 * decay]
        @test analytical_pressure((0.0, 0.0), t) ≈ -7 * 3^2 / 2 * decay^2
        @test state_equation.(fluid.density) ≈ fluid.pressure
        @test dtmax ≈ smoothing_length^2 / (8 * 4.0)

        # A non-tiling request rounds to an 8×8 lattice and needs a direct search.
        trixi_include(@__MODULE__, example; particle_spacing=0.12, tspan=(0.0, 0.01),
                      saving_callback=nothing, info_callback=nothing)
        @test fluid.particle_spacing == smoothing_length == 1 / 8
        @test sum(fluid.mass) ≈ fluid_density * box_length^2
        @test neighborhood_search isa TrivialNeighborhoodSearch
        @test sol.retcode == ReturnCode.Success

        # With five particles per axis, the uncapped kernel would include the wrong image.
        trixi_include(@__MODULE__, example; particle_spacing=0.2, particle_layout=:lattice,
                      sol=nothing)
        coordinates = fluid.coordinates
        a = findfirst(x -> x ≈ [0.1, 0.1], eachcol(coordinates))
        b = findfirst(x -> x ≈ [0.7, 0.1], eachcol(coordinates))
        search = TrixiParticles.get_neighborhood_search(fluid_system, fluid_system, semi)
        distances = Float64[]
        TrixiParticles.foreach_point_neighbor(coordinates, coordinates, search; points=[a],
                                              parallelization_backend=SerialBackend()) do i,
                                                                                          j,
                                                                                          d,
                                                                                          r
            j == b && push!(distances, r)
        end
        @test distances ≈ [0.4]
    end

    @trixi_testset "fluid/taylor_green_vortex_2d.jl (EDAC)" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "taylor_green_vortex_2d.jl"),
                                         tspan=(0.0, 0.1))
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/taylor_green_vortex_2d.jl (WCSPH)" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "taylor_green_vortex_2d.jl"),
                                         tspan=(0.0, 0.1), wcsph=true)
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/sphere_surface_tension_2d.jl" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "sphere_surface_tension_2d.jl"))
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/periodic_array_of_cylinders_2d.jl" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "periodic_array_of_cylinders_2d.jl"),
                                         tspan=(0.0, 20.0),
                                         density_diffusion=DensityDiffusionMolteniColagrossi(delta=0.1))
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/sphere_surface_tension_3d.jl" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "sphere_surface_tension_3d.jl"))
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    @trixi_testset "fluid/falling_water_spheres_2d.jl" begin
        surface_tension_models = Dict(
            "SurfaceTensionAkinci" => SurfaceTensionAkinci(surface_tension_coefficient=0.05),
            "SurfaceTensionMorris" => SurfaceTensionMorris(surface_tension_coefficient=0.05),
            "SurfaceTensionMomentumMorris" => SurfaceTensionMomentumMorris(surface_tension_coefficient=0.05),
            "SurfaceTensionNone" => nothing  # For cases without surface tension
        )

        for (model_name, surface_tension) in surface_tension_models
            @testset "$model_name" begin
                println("═"^100)
                println("Running falling_water_spheres_2d.jl with $model_name")

                # Execute the example script with the current surface tension model
                @trixi_test_nowarn trixi_include(@__MODULE__,
                                                 joinpath(examples_dir(), "fluid",
                                                          "falling_water_spheres_2d.jl");
                                                 tspan=(0, 0.1), surface_tension)

                # Assert that the simulation ran successfully
                @test sol.retcode == ReturnCode.Success

                # Optionally, verify no unexpected RHS allocations
                @test count_rhs_allocations(sol) == 0
            end
        end
    end

    @trixi_testset "fluid/falling_water_spheres_3d.jl" begin
        surface_tension_models = Dict(
            "SurfaceTensionAkinci" => SurfaceTensionAkinci(surface_tension_coefficient=0.05),
            "SurfaceTensionMorris" => SurfaceTensionMorris(surface_tension_coefficient=0.05),
            "SurfaceTensionMomentumMorris" => SurfaceTensionMomentumMorris(surface_tension_coefficient=0.05),
            "SurfaceTensionNone" => nothing  # For cases without surface tension
        )

        for (model_name, surface_tension) in surface_tension_models
            @testset "$model_name" begin
                println("═"^100)
                println("Running falling_water_spheres_3d.jl with $model_name")

                # Execute the example script with the current surface tension model
                @trixi_test_nowarn trixi_include(@__MODULE__,
                                                 joinpath(examples_dir(), "fluid",
                                                          "falling_water_spheres_3d.jl");
                                                 tspan=(0, 0.05),
                                                 fluid_particle_spacing=0.01,
                                                 surface_tension) [
                    # Optional: Add regex patterns to ignore specific warnings or logs
                    r"┌ Info: The desired tank length in x-direction .*\n",
                    r"└ New tank length in x-direction.*\n",
                    r"┌ Info: The desired tank length in y-direction .*\n",
                    r"└ New tank length in y-direction.*\n",
                    r"┌ Info: The desired tank length in z-direction .*\n",
                    r"└ New tank length in z-direction.*\n"
                ]

                # Assert that the simulation ran successfully
                @test sol.retcode == ReturnCode.Success

                # Optionally, verify no unexpected RHS allocations
                @test count_rhs_allocations(sol) == 0
            end
        end
    end

    @trixi_testset "fluid/sphere_surface_tension_wall_2d.jl" begin
        @trixi_test_nowarn trixi_include(@__MODULE__,
                                         joinpath(examples_dir(), "fluid",
                                                  "sphere_surface_tension_wall_2d.jl"))
    end

    @trixi_testset "fluid/moving_wall_2d.jl" begin
        @trixi_test_nowarn trixi_include(@__MODULE__, tspan=(0.0, 0.5),
                                         joinpath(examples_dir(), "fluid",
                                                  "moving_wall_2d.jl"))
        @test sol.retcode == ReturnCode.Success
        @test count_rhs_allocations(sol) == 0
    end

    include("dam_break_2d_corrections.jl")

    @testset "`SymplecticPositionVerlet`" begin
        symplectic_rk_extension = Base.get_extension(TrixiParticles,
                                                     :TrixiParticlesOrdinaryDiffEqSymplecticRKExt)
        @test !symplectic_rk_extension.OrdinaryDiffEqCore.isfsal(SymplecticPositionVerlet())

        @testset "2D unstable" begin
            @trixi_test_nowarn trixi_include(@__MODULE__,
                                             joinpath(examples_dir(), "fluid",
                                                      "dam_break_2d.jl"),
                                             tspan=(0, 0.3), sol=nothing) [
                r"┌ Info: The desired tank length in y-direction .*\n",
                r"└ New tank length in y-direction.*\n"]

            sol = solve(ode, SymplecticPositionVerlet(),
                        dt=1.0, # This is overwritten by the stepsize callback
                        save_everystep=false, callback=callbacks)
            @test sol.retcode == ReturnCode.Success
            @test count_rhs_allocations(sol) == 0

            # Unstable with this CFL
            @test maximum(abs, sol.u[end]) > 2^15
        end

        @testset "2D stable" begin
            @trixi_test_nowarn trixi_include(@__MODULE__,
                                             joinpath(examples_dir(), "fluid",
                                                      "dam_break_2d.jl"),
                                             tspan=(0, 0.3), sol=nothing,
                                             cfl=0.25) [
                r"┌ Info: The desired tank length in y-direction .*\n",
                r"└ New tank length in y-direction.*\n"]

            sol = solve(ode, SymplecticPositionVerlet(),
                        dt=1.0, # This is overwritten by the stepsize callback
                        save_everystep=false, callback=callbacks)
            @test sol.retcode == ReturnCode.Success
            @test count_rhs_allocations(sol) == 0

            # Stable with this CFL
            @test maximum(abs, sol.u[end]) < 2^15
        end

        @testset "3D" begin
            @trixi_test_nowarn trixi_include(@__MODULE__,
                                             joinpath(examples_dir(), "fluid",
                                                      "dam_break_3d.jl"),
                                             fluid_particle_spacing=0.1,
                                             tspan=(0, 0.1), sol=nothing)
            stepsize_callback = StepsizeCallback(cfl=0.65)
            callbacks = CallbackSet(info_callback, saving_callback, stepsize_callback)

            sol = solve(ode, SymplecticPositionVerlet(),
                        dt=1.0, # This is overwritten by the stepsize callback
                        save_everystep=false, callback=callbacks)
            @test sol.retcode == ReturnCode.Success
            @test count_rhs_allocations(sol) == 0
            @test maximum(abs, sol.u[end]) < 2^15
        end
    end
end
