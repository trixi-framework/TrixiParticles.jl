const TRIXIPARTICLES_TEST_ = lowercase(get(ENV, "TRIXIPARTICLES_TEST", "all"))

if TRIXIPARTICLES_TEST_ == "cuda"
    using CUDA
    CUDA.versioninfo()
    parallelization_backend = CUDABackend()
    supports_double_precision = true
    fp64_fastdiv = true
elseif TRIXIPARTICLES_TEST_ == "amdgpu"
    using AMDGPU
    AMDGPU.versioninfo()
    parallelization_backend = ROCBackend()
    supports_double_precision = true
    fp64_fastdiv = false
elseif TRIXIPARTICLES_TEST_ == "metal"
    using Metal
    Metal.versioninfo()
    parallelization_backend = MetalBackend()
    supports_double_precision = false
elseif TRIXIPARTICLES_TEST_ == "oneapi"
    using oneAPI
    oneAPI.versioninfo()
    parallelization_backend = oneAPIBackend()
    # The runners are using an iGPU, which does not support double precision
    supports_double_precision = false
else
    error("Unknown GPU backend: $TRIXIPARTICLES_TEST_")
end

@testset verbose=true "div_fast $TRIXIPARTICLES_TEST_" begin
    @testset verbose=true "CPU Float64" begin
        x = Float64(pi)
        y = rand(Float64, 1024) .+ 1

        # We expect exact equality for `Float64` on the CPU
        @test TrixiParticles.div_fast.(x, y) == x ./ y
    end

    @testset verbose=true "CPU Float32" begin
        x = Float32(pi)
        y = rand(Float32, 1024) .+ 1

        # We don't test `max_error > 0`, since this might be exact on some CPUs
        # (we observed this on ARM CPUs).
        max_error = maximum(abs.(TrixiParticles.div_fast.(x, y) - x ./ y))
        @test max_error < 1.0f-6
    end

    @testset verbose=true "GPU Float32" begin
        x = Float32(pi)
        y = Adapt.adapt(parallelization_backend, rand(Float32, 1024) .+ 1)

        max_error = maximum(abs.(TrixiParticles.div_fast.(x, y) - x ./ y))
        @test max_error < 1.0f-6

        # Make sure that this is actually using a fast division
        @test max_error > 0
    end

    if supports_double_precision
        @testset verbose=true "GPU Float64" begin
            x = Float64(pi)
            y = Adapt.adapt(parallelization_backend, rand(Float64, 1024) .+ 1)

            max_error = maximum(abs.(TrixiParticles.div_fast.(x, y) - x ./ y))

            if fp64_fastdiv
                @test max_error < 1e-15

                # Make sure that this is actually using a fast division
                @test max_error > 0
            else
                # If fast division for Float64 is not supported, we expect exact equality
                @test max_error == 0
            end
        end
    end
end

@testset verbose=true "Examples $TRIXIPARTICLES_TEST_" begin
    @testset verbose=true "Fluid" begin
        @trixi_testset "fluid/dam_break_2d_gpu.jl Float64" begin
            if Main.supports_double_precision
                @trixi_test_nowarn trixi_include(@__MODULE__,
                                                 joinpath(examples_dir(), "fluid",
                                                          "dam_break_2d_gpu.jl"),
                                                 tspan=(0.0, 0.1),
                                                 parallelization_backend=Main.parallelization_backend) [
                    r"\[ Info: To move data to the GPU, `semidiscretize` creates a deep copy.*\n",
                    r"┌ Info: The desired tank length in y-direction.*\n",
                    r"└ New tank length in y-direction.*\n"
                ]
                # Since Julia 1.12 has issues with world age, we need to use `@invokelatest`
                # everywhere here. For some reason, this is only necessary in this and the
                # next test, but not in the other tests in this file.
                # Perhaps because this is inside an `if` block?
                semi_ = @invokelatest (@__MODULE__).semi
                @test TrixiParticles.get_neighborhood_search(first(semi_.systems),
                                                             semi_).cell_list isa
                      FullGridCellList
                @test (@invokelatest (@__MODULE__).sol).retcode ==
                      (@invokelatest (@__MODULE__).ReturnCode).Success
                v_ode, u_ode = (@invokelatest (@__MODULE__).sol).u[end].x
                backend = TrixiParticles.KernelAbstractions.get_backend(v_ode)
                @test backend == Main.parallelization_backend
                @test eltype(v_ode) == Float64
                @test eltype(u_ode) == Float64
            else
                error = "Metal does not support Float64 values, try using Float32 instead"
                @test_throws error trixi_include(@__MODULE__,
                                                 joinpath(examples_dir(), "fluid",
                                                          "dam_break_2d_gpu.jl"),
                                                 tspan=(0.0, 0.1),
                                                 parallelization_backend=Main.parallelization_backend)
            end
        end

        @trixi_testset "fluid/dam_break_2d_gpu.jl Float32 + Float64 coordinates" begin
            if Main.supports_double_precision
                @trixi_test_nowarn trixi_include_changeprecision(Float32, @__MODULE__,
                                                                 joinpath(examples_dir(),
                                                                          "fluid",
                                                                          "dam_break_2d_gpu.jl"),
                                                                 tspan=(0.0f0, 0.1f0),
                                                                 parallelization_backend=Main.parallelization_backend) [
                    r"\[ Info: To move data to the GPU, `semidiscretize` creates a deep copy.*\n",
                    r"┌ Info: The desired tank length in y-direction .*\n",
                    r"└ New tank length in y-direction.*\n"
                ]
                # See the comment in the previous test about `@invokelatest`
                semi_ = @invokelatest (@__MODULE__).semi
                @test TrixiParticles.get_neighborhood_search(first(semi_.systems),
                                                             semi_).cell_list isa
                      FullGridCellList
                @test (@invokelatest (@__MODULE__).sol).retcode ==
                      (@invokelatest (@__MODULE__).ReturnCode).Success
                v_ode, u_ode = (@invokelatest (@__MODULE__).sol).u[end].x
                backend = TrixiParticles.KernelAbstractions.get_backend(v_ode)
                @test backend == Main.parallelization_backend
                @test eltype(v_ode) == Float32
                @test eltype(u_ode) == Float64
            else
                error = "Metal does not support Float64 values, try using Float32 instead"
                @test_throws error trixi_include_changeprecision(Float32, @__MODULE__,
                                                                 joinpath(examples_dir(),
                                                                          "fluid",
                                                                          "dam_break_2d_gpu.jl"),
                                                                 tspan=(0.0f0, 0.1f0),
                                                                 parallelization_backend=Main.parallelization_backend)
            end
        end

        @trixi_testset "fluid/dam_break_2d_gpu.jl Float32" begin
            # Import variables into scope
            trixi_include_changeprecision(Float32, @__MODULE__,
                                          joinpath(examples_dir(),
                                                   "fluid", "dam_break_2d.jl");
                                          coordinates_eltype=Float32,
                                          sol=nothing, ode=nothing)

            dam_break_tests = Dict(
                "no density diffusion" => (density_diffusion=nothing,),
                "DensityDiffusionMolteniColagrossi" => (density_diffusion=DensityDiffusionMolteniColagrossi(delta=0.1f0),),
                "DensityDiffusionFerrari" => (density_diffusion=DensityDiffusionFerrari(),),
                "DensityDiffusionAntuono" => (density_diffusion=DensityDiffusionAntuono(delta=0.1f0),)
            )

            for (test_description, kwargs) in dam_break_tests
                @testset "$test_description" begin
                    println("═"^100)
                    println("$test_description")

                    @trixi_test_nowarn trixi_include_changeprecision(Float32, @__MODULE__,
                                                                     joinpath(examples_dir(),
                                                                              "fluid",
                                                                              "dam_break_2d_gpu.jl");
                                                                     tspan=(0.0f0, 0.1f0),
                                                                     coordinates_eltype=Float32,
                                                                     parallelization_backend=Main.parallelization_backend,
                                                                     kwargs...) [
                        r"\[ Info: To move data to the GPU, `semidiscretize` creates a deep copy.*\n",
                        r"┌ Info: The desired tank length in y-direction.*\n",
                        r"└ New tank length in y-direction.*\n"
                    ]
                    @test TrixiParticles.get_neighborhood_search(first(semi.systems),
                                                                 semi).cell_list isa
                          FullGridCellList
                    @test sol.retcode == ReturnCode.Success
                    v_ode, u_ode = sol.u[end].x
                    backend = TrixiParticles.KernelAbstractions.get_backend(v_ode)
                    @test backend == Main.parallelization_backend
                    @test eltype(v_ode) == Float32
                    @test eltype(u_ode) == Float32
                end
            end
        end

        @trixi_testset "fluid/dam_break_2d_gpu.jl Float32 with ContinuityDensity boundary density" begin
            @trixi_test_nowarn trixi_include_changeprecision(Float32, @__MODULE__,
                                                             joinpath(examples_dir(),
                                                                      "fluid",
                                                                      "dam_break_2d_gpu.jl");
                                                             tspan=(0.0f0, 0.1f0),
                                                             coordinates_eltype=Float32,
                                                             parallelization_backend=Main.parallelization_backend,
                                                             boundary_density_calculator=ContinuityDensity()) [
                r"\[ Info: To move data to the GPU, `semidiscretize` creates a deep copy.*\n",
                r"┌ Info: The desired tank length in y-direction.*\n",
                r"└ New tank length in y-direction.*\n"
            ]
            @test TrixiParticles.get_neighborhood_search(first(semi.systems),
                                                         semi).cell_list isa
                  FullGridCellList
            @test sol.retcode == ReturnCode.Success
            backend = TrixiParticles.KernelAbstractions.get_backend(sol.u[end].x[1])
            @test backend == Main.parallelization_backend
        end

        @trixi_testset "fluid/dam_break_2d_gpu.jl Float32 BoundaryModelMonaghanKajtar" begin
            # Import variables into scope
            trixi_include_changeprecision(Float32, @__MODULE__,
                                          joinpath(examples_dir(),
                                                   "fluid", "dam_break_2d.jl");
                                          boundary_layers=1, spacing_ratio=3,
                                          coordinates_eltype=Float32,
                                          sol=nothing, ode=nothing)

            boundary_model = BoundaryModelMonaghanKajtar(0.5f0,
                                                         spacing_ratio,
                                                         boundary_particle_spacing,
                                                         tank.boundary.mass)

            @trixi_test_nowarn trixi_include_changeprecision(Float32, @__MODULE__,
                                                             joinpath(examples_dir(),
                                                                      "fluid",
                                                                      "dam_break_2d_gpu.jl");
                                                             tspan=(0.0f0, 0.1f0),
                                                             coordinates_eltype=Float32,
                                                             boundary_layers=1,
                                                             spacing_ratio=3,
                                                             boundary_model,
                                                             parallelization_backend=Main.parallelization_backend) [
                r"\[ Info: To move data to the GPU, `semidiscretize` creates a deep copy.*\n",
                r"┌ Info: The desired tank length in y-direction.*\n",
                r"└ New tank length in y-direction.*\n"
            ]
            @test TrixiParticles.get_neighborhood_search(first(semi.systems),
                                                         semi).cell_list isa
                  FullGridCellList
            @test sol.retcode == ReturnCode.Success
            backend = TrixiParticles.KernelAbstractions.get_backend(sol.u[end].x[1])
            @test backend == Main.parallelization_backend
        end

        @trixi_testset "fluid/dam_break_3d.jl" begin
            # Import variables into scope
            trixi_include_changeprecision(Float32, @__MODULE__,
                                          joinpath(examples_dir(), "fluid",
                                                   "dam_break_3d.jl"),
                                          fluid_particle_spacing=0.1,
                                          coordinates_eltype=Float32,
                                          sol=nothing, ode=nothing)

            # Neighborhood search with `FullGridCellList` for GPU compatibility
            min_corner = minimum(tank.boundary.coordinates, dims=2)
            max_corner = maximum(tank.boundary.coordinates, dims=2)
            cell_list = FullGridCellList(; min_corner, max_corner)
            semi_fullgrid = Semidiscretization(fluid_system, boundary_system,
                                               neighborhood_search=GridNeighborhoodSearch{3}(;
                                                                                             cell_list),
                                               parallelization_backend=Main.parallelization_backend)

            # Note that this simulation only takes 42 time steps on the CPU.
            # TODO This takes 44 time steps on Metal.
            # Maybe related to https://github.com/JuliaGPU/Metal.jl/issues/549
            ismetal = nameof(typeof(Main.parallelization_backend)) == :MetalBackend
            maxiters = ismetal ? 44 : 42
            @trixi_test_nowarn trixi_include_changeprecision(Float32, @__MODULE__,
                                                             joinpath(examples_dir(),
                                                                      "fluid",
                                                                      "dam_break_3d.jl");
                                                             tspan=(0.0f0, 0.1f0),
                                                             coordinates_eltype=Float32,
                                                             fluid_particle_spacing=0.1,
                                                             semi=semi_fullgrid, maxiters) [
                r"\[ Info: To move data to the GPU, `semidiscretize` creates a deep copy.*\n"
            ]
            @test sol.retcode == ReturnCode.Success
            v_ode, u_ode = sol.u[end].x
            backend = TrixiParticles.KernelAbstractions.get_backend(v_ode)
            @test backend == Main.parallelization_backend
            @test eltype(v_ode) == Float32
            @test eltype(u_ode) == Float32

            @testset "`SymplecticPositionVerlet`" begin
                stepsize_callback = StepsizeCallback(cfl=0.65)
                callbacks = CallbackSet(info_callback, saving_callback, stepsize_callback)

                @trixi_test_nowarn sol = solve(ode, SymplecticPositionVerlet(),
                                               dt=1, # This is overwritten by the stepsize callback
                                               save_everystep=false, callback=callbacks)
                @test sol.retcode == ReturnCode.Success
                @test maximum(maximum.(abs, sol.u[end].x)) < 2^15
                v_ode, u_ode = sol.u[end].x
                backend = TrixiParticles.KernelAbstractions.get_backend(v_ode)
                @test backend == Main.parallelization_backend
                @test eltype(v_ode) == Float32
                @test eltype(u_ode) == Float32
            end
        end

        # Short tests to make sure that different models and kernels work on GPUs
        @trixi_testset "fluid/hydrostatic_water_column_2d.jl" begin
            # Import variables into scope
            trixi_include_changeprecision(Float32, @__MODULE__,
                                          joinpath(examples_dir(), "fluid",
                                                   "hydrostatic_water_column_2d.jl"),
                                          sol=nothing, ode=nothing)

            # Create tank with Float32 coordinates
            tank = RectangularTank(fluid_particle_spacing, initial_fluid_size, tank_size,
                                   fluid_density; n_layers=boundary_layers,
                                   acceleration=(0.0f0, -gravity), state_equation,
                                   coordinates_eltype=Float32)

            trixi_include_changeprecision(Float32, @__MODULE__,
                                          joinpath(examples_dir(), "fluid",
                                                   "hydrostatic_water_column_2d.jl");
                                          sol=nothing, ode=nothing, tank)

            # Neighborhood search with `FullGridCellList` for GPU compatibility
            min_corner = minimum(tank.boundary.coordinates, dims=2)
            max_corner = maximum(tank.boundary.coordinates, dims=2)
            cell_list = FullGridCellList(; min_corner, max_corner,
                                         max_points_per_cell=500)
            semi_fullgrid = Semidiscretization(fluid_system, boundary_system,
                                               neighborhood_search=GridNeighborhoodSearch{2}(;
                                                                                             cell_list),
                                               neighborhood_search_handler=SharedNHSHandler,
                                               parallelization_backend=Main.parallelization_backend)

            semi_pairs = Semidiscretization(fluid_system, boundary_system,
                                            neighborhood_search=GridNeighborhoodSearch{2}(;
                                                                                          cell_list),
                                            neighborhood_search_handler=PairsNHSHandler,
                                            parallelization_backend=Main.parallelization_backend)

            hydrostatic_water_column_tests = Dict(
                "WCSPH default" => (),
                "WCSPH with PairsNHSHandler" => (semi=semi_pairs,),
                "WCSPH with source term damping" => (source_terms=SourceTermDamping(damping_coefficient=1.0f-4),),
                "WCSPH with SummationDensity" => (fluid_density_calculator=SummationDensity(),
                                                  clip_negative_pressure=true),
                "WCSPH with ViscosityAdami" => (
                                                # from 0.02*10.0*1.2*0.05/8
                                                viscosity_fluid=ViscosityAdami(nu=0.0015f0),),
                "WCSPH with ViscosityMorris" => (
                                                 # from 0.02*10.0*1.2*0.05/8
                                                 viscosity_fluid=ViscosityMorris(nu=0.0015f0),),
                "WCSPH with ViscosityAdami and SummationDensity" => (
                                                                     # from 0.02*10.0*1.2*0.05/8
                                                                     viscosity_fluid=ViscosityAdami(nu=0.0015f0),
                                                                     fluid_density_calculator=SummationDensity(),
                                                                     maxiters=38, # 38 time steps on CPU
                                                                     clip_negative_pressure=true),
                "WCSPH with SchoenbergQuarticSplineKernel" => (smoothing_length=1.1,
                                                               smoothing_kernel=SchoenbergQuarticSplineKernel{2}()),
                "WCSPH with SchoenbergQuinticSplineKernel" => (smoothing_length=1.1,
                                                               smoothing_kernel=SchoenbergQuinticSplineKernel{2}()),
                "WCSPH with WendlandC2Kernel" => (smoothing_length=1.5,
                                                  smoothing_kernel=WendlandC2Kernel{2}()),
                "WCSPH with WendlandC4Kernel" => (smoothing_length=1.75,
                                                  smoothing_kernel=WendlandC4Kernel{2}()),
                "WCSPH with WendlandC6Kernel" => (smoothing_length=2.0,
                                                  smoothing_kernel=WendlandC6Kernel{2}()),
                "EDAC with source term damping" => (source_terms=SourceTermDamping(damping_coefficient=1.0f-4),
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
                                                                                                        -gravity)),)
            )

            for (test_description, kwargs) in hydrostatic_water_column_tests
                @testset "$test_description" begin
                    println("═"^100)
                    println("$test_description")

                    @trixi_test_nowarn trixi_include_changeprecision(Float32, @__MODULE__,
                                                                     joinpath(examples_dir(),
                                                                              "fluid",
                                                                              "hydrostatic_water_column_2d.jl");
                                                                     semi=semi_fullgrid,
                                                                     tank,
                                                                     tspan=(0.0f0, 0.1f0),
                                                                     kwargs...) [
                        r"\[ Info: To move data to the GPU, `semidiscretize` creates a deep copy.*\n",
                    ]

                    @test sol.retcode == ReturnCode.Success
                    if test_description == "WCSPH with PairsNHSHandler"
                        @test semi.neighborhood_search_handler isa
                              TrixiParticles.PairsNHSHandler
                    end
                    v_ode, u_ode = sol.u[end].x
                    backend = TrixiParticles.KernelAbstractions.get_backend(v_ode)
                    @test backend == Main.parallelization_backend
                    @test eltype(v_ode) == Float32
                    @test eltype(u_ode) == Float32
                end
            end
        end

        # Test periodic neighborhood search
        @trixi_testset "fluid/periodic_channel_2d.jl" begin
            # Import variables into scope
            trixi_include_changeprecision(Float32, @__MODULE__,
                                          joinpath(examples_dir(), "fluid",
                                                   "periodic_channel_2d.jl"),
                                          coordinates_eltype=Float32,
                                          sol=nothing, ode=nothing)

            # Neighborhood search with `FullGridCellList` for GPU compatibility
            search_radius = TrixiParticles.compact_support(smoothing_kernel,
                                                           smoothing_length)
            min_corner = minimum(tank.boundary.coordinates, dims=2)
            max_corner = maximum(tank.boundary.coordinates, dims=2) .+ 2 * search_radius
            cell_list = FullGridCellList(; min_corner, max_corner)
            semi_fullgrid = Semidiscretization(fluid_system, boundary_system,
                                               neighborhood_search=GridNeighborhoodSearch{2}(;
                                                                                             cell_list),
                                               parallelization_backend=Main.parallelization_backend)

            @trixi_test_nowarn trixi_include_changeprecision(Float32, @__MODULE__,
                                                             joinpath(examples_dir(),
                                                                      "fluid",
                                                                      "periodic_channel_2d.jl"),
                                                             tspan=(0.0f0, 0.1f0),
                                                             coordinates_eltype=Float32,
                                                             semi=semi_fullgrid) [
                r"\[ Info: To move data to the GPU, `semidiscretize` creates a deep copy.*\n"
            ]
            @test sol.retcode == ReturnCode.Success
            backend = TrixiParticles.KernelAbstractions.get_backend(sol.u[end].x[1])
            @test backend == Main.parallelization_backend
        end

        @trixi_testset "fluid/poiseuille_flow_2d.jl - BoundaryModelDynamicalPressureZhang (WCSPH)" begin
            @trixi_test_nowarn trixi_include_changeprecision(Float32, @__MODULE__,
                                                             tspan=(0.0f0, 0.04f0),
                                                             joinpath(examples_dir(),
                                                                      "fluid",
                                                                      "poiseuille_flow_2d.jl"),
                                                             use_wcsph=true,
                                                             coordinates_eltype=Float32,
                                                             parallelization_backend=Main.parallelization_backend) [
                r"\[ Info: To move data to the GPU, `semidiscretize` creates a deep copy.*\n"
            ]
            @test sol.retcode == ReturnCode.Success
            backend = TrixiParticles.KernelAbstractions.get_backend(sol.u[end].x[1])
            @test backend == Main.parallelization_backend
        end

        @trixi_testset "fluid/poiseuille_flow_2d.jl - BoundaryModelDynamicalPressureZhang (EDAC)" begin
            @trixi_test_nowarn trixi_include_changeprecision(Float32, @__MODULE__,
                                                             tspan=(0.0f0, 0.04f0),
                                                             joinpath(examples_dir(),
                                                                      "fluid",
                                                                      "poiseuille_flow_2d.jl"),
                                                             use_wcsph=false,
                                                             coordinates_eltype=Float32,
                                                             parallelization_backend=Main.parallelization_backend) [
                r"\[ Info: To move data to the GPU, `semidiscretize` creates a deep copy.*\n"
            ]
            @test sol.retcode == ReturnCode.Success
            backend = TrixiParticles.KernelAbstractions.get_backend(sol.u[end].x[1])
            @test backend == Main.parallelization_backend
        end

        # Test open boundaries and steady-state callback
        @trixi_testset "fluid/pipe_flow_2d.jl - BoundaryModelCharacteristicsLastiwka (WCSPH)" begin
            @trixi_test_nowarn trixi_include_changeprecision(Float32, @__MODULE__,
                                                             tspan=(0.0f0, 0.5f0),
                                                             joinpath(examples_dir(),
                                                                      "fluid",
                                                                      "pipe_flow_2d.jl"),
                                                             wcsph=true,
                                                             coordinates_eltype=Float32,
                                                             parallelization_backend=Main.parallelization_backend) [
                r"\[ Info: To move data to the GPU, `semidiscretize` creates a deep copy.*\n"
            ]
            @test sol.retcode == ReturnCode.Success
            backend = TrixiParticles.KernelAbstractions.get_backend(sol.u[end].x[1])
            @test backend == Main.parallelization_backend
        end

        @trixi_testset "fluid/pipe_flow_2d.jl - BoundaryModelCharacteristicsLastiwka (EDAC)" begin
            @trixi_test_nowarn trixi_include_changeprecision(Float32, @__MODULE__,
                                                             tspan=(0.0f0, 0.5f0),
                                                             joinpath(examples_dir(),
                                                                      "fluid",
                                                                      "pipe_flow_2d.jl"),
                                                             coordinates_eltype=Float32,
                                                             parallelization_backend=Main.parallelization_backend) [
                r"\[ Info: To move data to the GPU, `semidiscretize` creates a deep copy.*\n"
            ]
            @test sol.retcode == ReturnCode.Success
            backend = TrixiParticles.KernelAbstractions.get_backend(sol.u[end].x[1])
            @test backend == Main.parallelization_backend
        end

        @trixi_testset "fluid/pipe_flow_2d.jl - BoundaryModelMirroringTafuni (EDAC)" begin
            @trixi_test_nowarn trixi_include_changeprecision(Float32, @__MODULE__,
                                                             tspan=(0.0f0, 0.5f0),
                                                             joinpath(examples_dir(),
                                                                      "fluid",
                                                                      "pipe_flow_2d.jl"),
                                                             wcsph=false,
                                                             coordinates_eltype=Float32,
                                                             open_boundary_model=BoundaryModelMirroringTafuni(;
                                                                                                              mirror_method=ZerothOrderMirroring()),
                                                             boundary_type_in=BidirectionalFlow(),
                                                             boundary_type_out=BidirectionalFlow(),
                                                             parallelization_backend=Main.parallelization_backend) [
                r"\[ Info: To move data to the GPU, `semidiscretize` creates a deep copy.*\n"
            ]
            @test sol.retcode == ReturnCode.Success
            backend = TrixiParticles.KernelAbstractions.get_backend(sol.u[end].x[1])
            @test backend == Main.parallelization_backend
        end

        @trixi_testset "fluid/pipe_flow_2d.jl - BoundaryModelMirroringTafuni (WCSPH)" begin
            @trixi_test_nowarn trixi_include_changeprecision(Float32, @__MODULE__,
                                                             tspan=(0.0f0, 0.5f0),
                                                             joinpath(examples_dir(),
                                                                      "fluid",
                                                                      "pipe_flow_2d.jl"),
                                                             wcsph=true,
                                                             coordinates_eltype=Float32,
                                                             open_boundary_model=BoundaryModelMirroringTafuni(;
                                                                                                              mirror_method=ZerothOrderMirroring()),
                                                             boundary_type_in=BidirectionalFlow(),
                                                             boundary_type_out=BidirectionalFlow(),
                                                             parallelization_backend=Main.parallelization_backend) [
                r"\[ Info: To move data to the GPU, `semidiscretize` creates a deep copy.*\n"
            ]
            @test sol.retcode == ReturnCode.Success
            backend = TrixiParticles.KernelAbstractions.get_backend(sol.u[end].x[1])
            @test backend == Main.parallelization_backend
        end

        @trixi_testset "fluid/pipe_flow_2d.jl - steady state reached (`dt`)" begin
            steady_state_reached = SteadyStateReachedCallback(; dt=0.002f0, interval_size=5,
                                                              reltol=1.0f-3)

            @trixi_test_nowarn trixi_include_changeprecision(Float32, @__MODULE__,
                                                             joinpath(examples_dir(),
                                                                      "fluid",
                                                                      "pipe_flow_2d.jl"),
                                                             coordinates_eltype=Float32,
                                                             open_boundary_model=BoundaryModelCharacteristicsLastiwka(),
                                                             extra_callback=steady_state_reached,
                                                             tspan=(0.0f0, 1.5f0),
                                                             parallelization_backend=Main.parallelization_backend,
                                                             viscosity_boundary=nothing) [
                r"\[ Info: To move data to the GPU, `semidiscretize` creates a deep copy.*\n"
            ]

            # Make sure that the simulation is terminated after a reasonable amount of time
            @test 0.1 < sol.t[end] < 1.0
            @test sol.retcode == ReturnCode.Terminated
        end
    end

    @testset verbose=true "Structure" begin
        @trixi_testset "structure/oscillating_beam_2d.jl" begin
            @trixi_test_nowarn trixi_include_changeprecision(Float32, @__MODULE__,
                                                             joinpath(examples_dir(),
                                                                      "structure",
                                                                      "oscillating_beam_2d.jl"),
                                                             coordinates_eltype=Float32,
                                                             tspan=(0.0f0, 0.1f0),
                                                             parallelization_backend=Main.parallelization_backend) [
                r"\[ Info: To create the self-interaction neighborhood search.*\n",
                r"\[ Info: To move data to the GPU, `semidiscretize` creates a deep copy.*\n"
            ]
            @test sol.retcode == ReturnCode.Success
            backend = TrixiParticles.KernelAbstractions.get_backend(sol.u[end].x[1])
            @test backend == Main.parallelization_backend
        end

        @trixi_testset "structure/oscillating_beam_2d.jl with PostprocessCallback" begin
            pp = PostprocessCallback(; interval=5, total_mass,
                                     write_file_interval=0)
            @trixi_test_nowarn trixi_include_changeprecision(Float32, @__MODULE__,
                                                             joinpath(examples_dir(),
                                                                      "structure",
                                                                      "oscillating_beam_2d.jl"),
                                                             coordinates_eltype=Float32,
                                                             tspan=(0.0f0, 0.1f0),
                                                             saving_callback=pp,
                                                             parallelization_backend=Main.parallelization_backend) [
                r"\[ Info: To create the self-interaction neighborhood search.*\n",
                r"\[ Info: To move data to the GPU, `semidiscretize` creates a deep copy.*\n"
            ]
            @test sol.retcode == ReturnCode.Success
            backend = TrixiParticles.KernelAbstractions.get_backend(sol.u[end].x[1])
            @test backend == Main.parallelization_backend
            # Check that the postprocess callback was called and computed values
            @test !isempty(pp.affect!.func)
            @test !isempty(pp.affect!.times)
        end
    end

    @testset verbose=true "Preprocessing" begin
        @trixi_testset "preprocessing/packing_2d.jl" begin
            particle_spacing = 0.1f0
            boundary_thickness = 5 * particle_spacing
            filename = "circle"
            file = pkgdir(TrixiParticles, "examples", "preprocessing", "data",
                          filename * ".asc")
            geometry = load_geometry(file)

            # Neighborhood search with `FullGridCellList` for GPU compatibility
            search_radius = 2 * boundary_thickness
            min_corner = Float32.(geometry.min_corner .- search_radius)
            max_corner = Float32.(geometry.max_corner .+ search_radius)
            cell_list = FullGridCellList(; min_corner, max_corner)
            neighborhood_search = GridNeighborhoodSearch{2}(; cell_list)

            @trixi_test_nowarn trixi_include_changeprecision(Float32, @__MODULE__,
                                                             joinpath(examples_dir(),
                                                                      "preprocessing",
                                                                      "packing_2d.jl");
                                                             neighborhood_search,
                                                             parallelization_backend=Main.parallelization_backend,
                                                             tspan=(0.0f0, 0.1f0)) [
                r"\[ Info: To move data to the GPU, `semidiscretize` creates a deep copy.*\n"
            ]
            @test sol.retcode == ReturnCode.Success
            v_ode, u_ode = sol.u[end].x
            backend = TrixiParticles.KernelAbstractions.get_backend(v_ode)
            @test backend == Main.parallelization_backend
            @test eltype(v_ode) == Float32
            @test eltype(u_ode) == Float32
            @test packed_ic.coordinates isa Matrix{Float32}
            @test packed_boundary_ic.coordinates isa Matrix{Float32}
        end
    end

    @testset verbose=true "FSI" begin
        @trixi_testset "fsi/dam_break_gate_2d.jl" begin
            # Import variables into scope
            trixi_include_changeprecision(Float32, @__MODULE__,
                                          joinpath(examples_dir(), "fsi",
                                                   "dam_break_gate_2d.jl"),
                                          coordinates_eltype=Float32,
                                          sol=nothing, ode=nothing)

            # Neighborhood search with `FullGridCellList` for GPU compatibility
            min_corner = minimum(tank.boundary.coordinates, dims=2)
            max_corner = maximum(tank.boundary.coordinates, dims=2)
            max_corner[2] = gate_height + movement_function([0, 0], 0.1f0)[2]
            cell_list = FullGridCellList(; min_corner, max_corner)
            semi_fullgrid = Semidiscretization(fluid_system, boundary_system_tank,
                                               boundary_system_gate, structure_system,
                                               neighborhood_search=GridNeighborhoodSearch{2}(;
                                                                                             cell_list),
                                               parallelization_backend=Main.parallelization_backend)

            @trixi_test_nowarn trixi_include_changeprecision(Float32, @__MODULE__,
                                                             joinpath(examples_dir(), "fsi",
                                                                      "dam_break_gate_2d.jl"),
                                                             coordinates_eltype=Float32,
                                                             tspan=(0.0f0, 0.4f0),
                                                             semi=semi_fullgrid,
                                                             # Needs <1500 steps on the CPU
                                                             maxiters=1500) [
                r"\[ Info: To create the self-interaction neighborhood search.*\n",
                r"\[ Info: To move data to the GPU, `semidiscretize` creates a deep copy.*\n"
            ]
            @test sol.retcode == ReturnCode.Success
            backend = TrixiParticles.KernelAbstractions.get_backend(sol.u[end].x[1])
            @test backend == Main.parallelization_backend
        end

        @trixi_testset "fsi/dam_break_plate_2d.jl split integration" begin
            # Use split integration and verify that we need fewer than 400 iterations.
            # See the CPU test for more details.

            # Import variables into scope
            trixi_include_changeprecision(Float32, @__MODULE__,
                                          joinpath(examples_dir(), "fsi",
                                                   "dam_break_plate_2d.jl"),
                                          coordinates_eltype=Float32,
                                          # Use rounded dimensions to avoid warnings
                                          initial_fluid_size=(0.15f0, 0.29f0),
                                          # Move plate closer to be able to use a shorter
                                          # tspan and make CI faster.
                                          plate_position=(0.2f0, 0.0f0),
                                          E=1.0f7, # Stiffer plate
                                          sol=nothing, ode=nothing)

            # Neighborhood search with `FullGridCellList` for GPU compatibility
            min_corner = minimum(tank.boundary.coordinates, dims=2)
            max_corner = maximum(tank.boundary.coordinates, dims=2)
            cell_list = FullGridCellList(; min_corner, max_corner)
            semi = Semidiscretization(fluid_system, boundary_system, structure_system,
                                      neighborhood_search=GridNeighborhoodSearch{2}(;
                                                                                    cell_list),
                                      parallelization_backend=Main.parallelization_backend)
            ode = semidiscretize(semi, (0.0f0, 0.2f0))

            # Set up callbacks
            split_integration = SplitIntegrationCallback(CarpenterKennedy2N54(williamson_condition=false),
                                                         stage_coupling=true, dt=5.0f-5)
            stepsize_callback = StepsizeCallback(cfl=1.2f0)
            callbacks = CallbackSet(info_callback, saving_callback, split_integration,
                                    stepsize_callback)

            # Run the simulation
            sol = @trixi_test_nowarn solve(ode,
                                           CarpenterKennedy2N54(williamson_condition=false),
                                           maxiters=400, dt=1.0f0,
                                           save_everystep=false, callback=callbacks)

            @test sol.retcode == ReturnCode.Success
            backend = TrixiParticles.KernelAbstractions.get_backend(sol.u[end].x[1])
            @test backend == Main.parallelization_backend
        end

        @trixi_testset "fsi/dam_break_plate_2d.jl with SortingCallback" begin
            # Import variables into scope
            trixi_include_changeprecision(Float32, @__MODULE__,
                                          joinpath(examples_dir(), "fsi",
                                                   "dam_break_plate_2d.jl"),
                                          coordinates_eltype=Float32,
                                          # Use rounded dimensions to avoid warnings
                                          initial_fluid_size=(0.15f0, 0.29f0),
                                          sol=nothing, ode=nothing)

            # Neighborhood search with `FullGridCellList` for GPU compatibility
            min_corner = minimum(tank.boundary.coordinates, dims=2)
            max_corner = maximum(tank.boundary.coordinates, dims=2)
            cell_list = FullGridCellList(; min_corner, max_corner)
            semi = Semidiscretization(fluid_system, boundary_system, structure_system,
                                      neighborhood_search=GridNeighborhoodSearch{2}(;
                                                                                    cell_list),
                                      parallelization_backend=Main.parallelization_backend)
            ode = semidiscretize(semi, (0.0f0, 0.05f0))

            # Set up callbacks
            stepsize_callback = StepsizeCallback(cfl=1.2f0)
            sorting_callback = SortingCallback(dt=0.02)
            callbacks = CallbackSet(info_callback, stepsize_callback, sorting_callback)

            # Run the simulation
            sol = @trixi_test_nowarn solve(ode,
                                           CarpenterKennedy2N54(williamson_condition=false),
                                           dt=1.0f0, save_everystep=false,
                                           callback=callbacks)

            @test sol.retcode == ReturnCode.Success
            backend = TrixiParticles.KernelAbstractions.get_backend(sol.u[end].x[1])
            @test backend == Main.parallelization_backend
        end

        @trixi_testset "fsi/dam_break_plate_2d.jl with VTK plane interpolation" begin
            # Import variables into scope
            trixi_include_changeprecision(Float32, @__MODULE__,
                                          joinpath(examples_dir(), "fsi",
                                                   "dam_break_plate_2d.jl"),
                                          coordinates_eltype=Float32,
                                          # Use rounded dimensions to avoid warnings
                                          initial_fluid_size=(0.15f0, 0.29f0),
                                          sol=nothing, ode=nothing)

            # Neighborhood search with `FullGridCellList` for GPU compatibility
            min_corner = minimum(tank.boundary.coordinates, dims=2)
            max_corner = maximum(tank.boundary.coordinates, dims=2)
            cell_list = FullGridCellList(; min_corner, max_corner)
            semi = Semidiscretization(fluid_system, boundary_system, structure_system,
                                      neighborhood_search=GridNeighborhoodSearch{2}(;
                                                                                    cell_list),
                                      parallelization_backend=Main.parallelization_backend)
            ode = semidiscretize(semi, (0.0f0, 0.05f0))

            # Set up interpolation callback.
            # No interpolation for non-fluid systems.
            function plane_vtk(system, dv_ode, du_ode, v_ode, u_ode, semi, t)
                return nothing
            end
            function plane_vtk(::WeaklyCompressibleSPHSystem, dv_ode, du_ode, v_ode, u_ode,
                               semi, t)
                resolution = fluid_particle_spacing / 2
                interpolate_plane_2d_vtk(min_corner, max_corner, resolution,
                                         semi, semi.systems[1], v_ode, u_ode,
                                         include_wall_velocity=true,
                                         filename="plane_$t.vti")

                # Return something non-empty to create a CSV file.
                return 1
            end
            interpolation_callback = PostprocessCallback(; plane_vtk, filename="plane")
            stepsize_callback = StepsizeCallback(cfl=1.2f0)
            callbacks = CallbackSet(info_callback, stepsize_callback,
                                    interpolation_callback)

            # Run the simulation
            sol = @trixi_test_nowarn solve(ode,
                                           CarpenterKennedy2N54(williamson_condition=false),
                                           dt=1.0f0, save_everystep=false,
                                           callback=callbacks)

            @test sol.retcode == ReturnCode.Success
            backend = TrixiParticles.KernelAbstractions.get_backend(sol.u[end].x[1])
            @test backend == Main.parallelization_backend

            # Test that the callback only fired twice (once at the beginning and once at
            # the end of the simulation).
            @test countlines(joinpath("out", "plane.csv")) == 2 + 1 # header + 2 lines of data
            @test isfile(joinpath("out", "plane_0.0.vti"))
            @test isfile(joinpath("out", "plane_0.05.vti"))
        end
    end

    @testset verbose=true "DEM" begin
        @trixi_testset "dem/rectangular_tank_2d.jl" begin
            @trixi_test_nowarn trixi_include_changeprecision(Float32, @__MODULE__,
                                                             joinpath(examples_dir(), "dem",
                                                                      "rectangular_tank_2d.jl"),
                                                             coordinates_eltype=Float32,
                                                             ode=nothing, sol=nothing)
            # Neighborhood search with `FullGridCellList` for GPU compatibility
            min_corner = minimum(tank.boundary.coordinates, dims=2)
            max_corner = maximum(tank.boundary.coordinates, dims=2)
            cell_list = FullGridCellList(; min_corner, max_corner)
            neighborhood_search = GridNeighborhoodSearch{2}(; cell_list,
                                                            update_strategy=ParallelUpdate())

            @trixi_test_nowarn trixi_include_changeprecision(Float32, @__MODULE__,
                                                             joinpath(examples_dir(), "dem",
                                                                      "rectangular_tank_2d.jl");
                                                             tspan=(0.0f0, 0.05f0),
                                                             coordinates_eltype=Float32,
                                                             neighborhood_search,
                                                             parallelization_backend=Main.parallelization_backend) [
                r"\[ Info: To move data to the GPU, `semidiscretize` creates a deep copy.*\n"
            ]
            @test sol.retcode == ReturnCode.Success
            backend = TrixiParticles.KernelAbstractions.get_backend(sol.u[end].x[1])
            @test backend == Main.parallelization_backend
        end
    end

    @testset verbose=true "Postprocessing $TRIXIPARTICLES_TEST_" begin
        @testset verbose=true "Interpolation" begin
            # Run the dam break example to get a solution
            trixi_include_changeprecision(Float32, @__MODULE__,
                                          joinpath(examples_dir(), "fluid",
                                                   "dam_break_2d_gpu.jl");
                                          fluid_particle_spacing=0.05f0,
                                          coordinates_eltype=Float32,
                                          tspan=(0.0f0, 0.01f0),
                                          parallelization_backend=Main.parallelization_backend)

            semi_new = sol.prob.p.semi

            @testset verbose=true "Line" begin
                # Interpolation parameters
                n_interpolation_points = 10
                start_point = Float32[0.5, 0.0]
                end_point = Float32[0.5, 0.5]

                result = interpolate_line(start_point, end_point, n_interpolation_points,
                                          semi_new, semi_new.systems[1], sol;
                                          cut_off_bnd=false)

                @test isapprox(Array(result.computed_density),
                               Float32[500.96387, 859.06744, 989.0479, 1001.3735,
                                       1001.30927, 1001.0831, 1000.7325, 1000.3575,
                                       999.8011, 975.98553])

                @test isapprox(Array(result.density),
                               Float32[1002.1891, 1002.0748, 1001.8913, 1001.67126,
                                       1001.4529, 1001.2382, 1001.0298, 1000.81964,
                                       1000.594, 1000.3878])

                @test isapprox(Array(result.pressure),
                               Float32[5154.1177, 4885.1, 4452.6533, 3934.9075, 3420.5737,
                                       2915.0933, 2424.0908, 1929.7888, 1398.8309,
                                       913.2089])
            end

            @testset verbose=true "Line with different smoothing_length" begin
                # Interpolation parameters
                n_interpolation_points = 10
                start_point = Float32[0.5, 0.0]
                end_point = Float32[0.5, 0.5]

                result = interpolate_line(start_point, end_point, n_interpolation_points,
                                          semi_new, semi_new.systems[1], sol;
                                          cut_off_bnd=false, smoothing_length=0.2f0)

                @test isapprox(Array(result.computed_density),
                               Float32[501.10648, 700.15857, 852.81036, 944.48535,
                                       986.2611, 998.96576, 997.5659, 980.23236,
                                       929.7254, 825.95825])

                @test isapprox(Array(result.density),
                               Float32[1001.98303, 1001.8848, 1001.7575, 1001.59985,
                                       1001.41754, 1001.2164, 1001.0109, 1000.81616,
                                       1000.6457, 1000.5056])

                @test isapprox(Array(result.pressure),
                               Float32[4668.169, 4437.7715, 4137.7075, 3768.1145, 3337.1655,
                                       2863.6277, 2379.349, 1921.7727, 1519.3884,
                                       1190.5823])
            end

            @testset verbose=true "Plane" begin
                interpolation_start = Float32[0.0, 0.0]
                interpolation_end = Float32[1.0, 1.0]
                resolution = 0.4f0

                result = interpolate_plane_2d(interpolation_start, interpolation_end,
                                              resolution, semi_new, semi_new.systems[1],
                                              sol; cut_off_bnd=false)

                @test isapprox(Array(result.computed_density),
                               Float32[250.47523, 500.98248, 500.49924, 253.77109,
                                       500.0491, 1000.0818, 999.6527, 503.08704])

                @test isapprox(Array(result.density),
                               Float32[1002.2373, 1002.22516, 1001.4339, 999.3567,
                                       1000.8318, 1000.80237, 1000.3408, 999.92017])

                @test isapprox(Array(result.pressure),
                               Float32[5267.867, 5239.2466, 3376.045, -1514.4237,
                                       1958.2637, 1888.739, 802.3146, -187.81871])
            end
        end
    end

    @testset verbose=true "Restart" begin
        trixi_include_changeprecision(Float32, @__MODULE__,
                                      joinpath(examples_dir(), "fluid",
                                               "poiseuille_flow_2d.jl"),
                                      tspan=(0.0f0, 0.6f0), sound_speed_factor=10,
                                      particle_spacing=4.0f-5, sol=nothing,
                                      coordinates_eltype=Float32,
                                      parallelization_backend=Main.parallelization_backend)

        sol = solve(ode, CarpenterKennedy2N54(williamson_condition=false),
                    dt=1.0f0, save_everystep=false,
                    callback=CallbackSet(callbacks, StepsizeCallback(cfl=1.5f0)))

        # Since this is an open boundary simulation, the number of active particles may
        # differ. The results must be interpolated to enable comparison with the restart
        # simulation. The fluid domain starts at `x = 10 * particle_spacing`.
        n_interpolation_points = 10
        start_point = [0.0f0 + 10 * particle_spacing, channel_height / 2]
        end_point = [channel_length - 10 * particle_spacing, channel_height / 2]
        result_full = interpolate_line(start_point, end_point, n_interpolation_points,
                                       sol.prob.p.semi, sol.prob.p.semi.systems[1], sol,
                                       cut_off_bnd=false)

        # Run half simulation and safe checkpoint
        trixi_include_changeprecision(Float32, @__MODULE__,
                                      joinpath(examples_dir(), "fluid",
                                               "poiseuille_flow_2d.jl"),
                                      tspan=(0.0f0, 0.3f0), sound_speed_factor=10,
                                      particle_spacing=4.0f-5, sol=nothing,
                                      coordinates_eltype=Float32,
                                      parallelization_backend=Main.parallelization_backend)

        sol = solve(ode, CarpenterKennedy2N54(williamson_condition=false),
                    dt=1.0f0, save_everystep=false,
                    callback=CallbackSet(callbacks, StepsizeCallback(cfl=1.5f0)))

        iter = saving_callback.affect!.affect!.latest_saved_iter
        fluid_restart = joinpath("out", "fluid_1_$iter.vtu")
        open_boundary_restart = joinpath("out", "open_boundary_1_$iter.vtu")
        boundary_restart = joinpath("out", "boundary_1_$iter.vtu")

        ode_restart = semidiscretize(semi, (0.3f0, 0.6f0);
                                     restart_with=(fluid_restart, open_boundary_restart,
                                                   boundary_restart))

        sol_restart = solve(ode_restart, CarpenterKennedy2N54(williamson_condition=false),
                            dt=1.0f0, save_everystep=false,
                            callback=CallbackSet(UpdateCallback(),
                                                 StepsizeCallback(cfl=1.5f0)))

        result_restart = interpolate_line(start_point, end_point,
                                          n_interpolation_points, sol_restart.prob.p.semi,
                                          sol_restart.prob.p.semi.systems[1],
                                          sol_restart, cut_off_bnd=false)

        @test isapprox(result_full.velocity, result_restart.velocity, rtol=7.0f-5)
        @test isapprox(result_full.density, result_restart.density, rtol=5.0f-6)
        @test isapprox(result_full.pressure, result_restart.pressure, rtol=5.0f-4)
    end

    @trixi_testset "fluid/taylor_green_vortex_2d_refinement.jl" begin
        trixi_include_changeprecision(Float32, @__MODULE__,
                                      joinpath(examples_dir(), "fluid",
                                               "taylor_green_vortex_2d_refinement.jl"),
                                      tspan=(0.0f0, 0.05f0), sol=nothing)

        semi_gpu = Semidiscretization(fluid_system;
                                      neighborhood_search=nhs,
                                      parallelization_backend=Main.parallelization_backend)
        ode_gpu = semidiscretize(semi_gpu, tspan)
        sol_gpu = solve(ode_gpu, RDPK3SpFSAL49();
                        abstol=1.0f-5, reltol=1.0f-3, dtmax=dt_max,
                        save_everystep=false, callback=callbacks)

        @test sol_gpu.retcode == ReturnCode.Success
        @test length(TrixiParticles.each_active_particle(sol_gpu.prob.p.semi.systems[1])) >
              nparticles(fluid)
    end
end

# The system has to be resized for the restart file, which happens on the CPU before
# `semidiscretize` moves the systems and the neighborhood searches to the GPU
@testset verbose=true "Restart with Particle Refinement" begin
    particle_spacing = 0.1f0
    min_spacing = particle_spacing / 2
    reference_density = 1000.0f0
    smoothing_length = 1.2f0 * particle_spacing
    buffer_size = 20

    fluid = RectangularShape(particle_spacing, (10, 10), (0.0f0, 0.0f0);
                             density=reference_density, coordinates_eltype=Float32)

    # Refine the left half of the fluid
    criterion = SolutionRefinementCriterion((system, particle, v,
                                             u) -> u[1, particle] <
                                                   0.5f0 ? 0.05f0 :
                                                   0.1f0)
    refinement = ParticleRefinement(; spacing_ratio=1.2f0, min_spacing,
                                    max_spacing=particle_spacing, reference_density,
                                    refinement_criteria=criterion)

    cell_list = FullGridCellList(; min_corner=(-1.0f0, -1.0f0), max_corner=(2.0f0, 2.0f0))
    neighborhood_search = GridNeighborhoodSearch{2}(; cell_list,
                                                    update_strategy=ParallelUpdate())

    # Create a new system for every simulation, as in a new Julia session
    function create_ode(; kwargs...)
        fluid_system = EntropicallyDampedSPHSystem(fluid;
                                                   smoothing_kernel=WendlandC2Kernel{2}(),
                                                   smoothing_length, sound_speed=10.0f0,
                                                   density_calculator=SummationDensity(),
                                                   particle_refinement=refinement,
                                                   buffer_size)
        semi = Semidiscretization(fluid_system; neighborhood_search,
                                  parallelization_backend=Main.parallelization_backend)

        return semidiscretize(semi, (0.0f0, 1.0f0); kwargs...)
    end

    function create_integrator(ode)
        return init(ode, CarpenterKennedy2N54(williamson_condition=false), dt=1.0f-4,
                    save_everystep=false, callback=ParticleRefinementCallback())
    end

    # The data of the active particles on the CPU, in the order in which they are written
    function active_data(integrator)
        v_ode, u_ode, system,
        semi = TrixiParticles.transfer2cpu(integrator.u.x...,
                                           integrator.p.semi.systems[1],
                                           integrator.p.semi)
        particles = collect(TrixiParticles.each_active_particle(system))

        return (; u=Array(TrixiParticles.wrap_u(u_ode, system, semi))[:, particles],
                v=Array(TrixiParticles.wrap_v(v_ode, system, semi))[:, particles],
                mass=system.mass[particles],
                smoothing_length=system.smoothing_length[particles],
                target_spacing=system.cache.target_spacing[particles])
    end

    integrator = create_integrator(create_ode())
    for _ in 1:3
        step!(integrator)
    end

    output_directory = mktempdir()
    trixi2vtk(integrator.u, integrator.p.semi, integrator.t; output_directory,
              overwrite=false)
    data_written = active_data(integrator)
    n_active = length(data_written.mass)

    # A new system cannot hold the particles of the restart file without being resized
    @test n_active > nparticles(fluid) + buffer_size

    ode_restart = create_ode(restart_with=joinpath(output_directory, "fluid_1.vtu"))
    integrator_restart = create_integrator(ode_restart)
    fluid_restart = integrator_restart.p.semi.systems[1]
    backend = TrixiParticles.KernelAbstractions.get_backend(fluid_restart.mass)

    @test backend == Main.parallelization_backend
    @test nparticles(fluid_restart) == n_active + buffer_size
    @test active_data(integrator_restart) == data_written

    for _ in 1:3
        step!(integrator_restart)
    end
    @test integrator_restart.t > integrator.t
    @test all(isfinite, active_data(integrator_restart).v)
end
