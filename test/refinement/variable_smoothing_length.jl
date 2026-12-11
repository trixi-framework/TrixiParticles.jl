@testset verbose=true "Variable Smoothing Length" begin
    coordinates = [0.0 0.1 0.2
                   0.0 0.0 0.0]
    mass = [10.0, 10.0, 2.5]
    density = fill(1000.0, 3)
    initial_condition = InitialCondition(; coordinates, mass, density, particle_spacing=0.1)
    smoothing_kernel = WendlandC2Kernel{2}()
    state_equation = StateEquationCole(; sound_speed=10.0, reference_density=1000.0,
                                       exponent=1)

    # 0.12 is `smoothing_length_factor * particle_spacing` for the default factor 1.2
    wcsph(; smoothing_length=0.12,
          kwargs...) = WeaklyCompressibleSPHSystem(initial_condition; smoothing_kernel,
                                                   smoothing_length, state_equation,
                                                   density_calculator=ContinuityDensity(),
                                                   kwargs...)
    edac(;
         kwargs...) = EntropicallyDampedSPHSystem(initial_condition; smoothing_kernel,
                                                  smoothing_length=0.12,
                                                  sound_speed=10.0, kwargs...)

    refinement = TrixiParticles.ParticleRefinement(; spacing_ratio=2.0, min_spacing=0.05,
                                                   max_spacing=0.1,
                                                   reference_density=1000.0)

    @testset "`ParticleRefinement` Constructor" begin
        @test refinement.spacing_ratio == 2.0
        @test refinement.min_spacing == 0.05
        @test refinement.max_spacing == 0.1
        @test refinement.reference_density == 1000.0
        @test refinement.smoothing_length_factor == 1.2

        refinement_ = TrixiParticles.ParticleRefinement(; spacing_ratio=2.0,
                                                        min_spacing=0.05, max_spacing=0.1,
                                                        reference_density=1000.0,
                                                        smoothing_length_factor=1.5)
        @test refinement_.smoothing_length_factor == 1.5

        # Mixed types are promoted
        refinement_ = TrixiParticles.ParticleRefinement(; spacing_ratio=2, min_spacing=0.05,
                                                        max_spacing=0.1,
                                                        reference_density=1000)
        @test refinement_ isa TrixiParticles.ParticleRefinement{Float64}
        @test refinement_.reference_density == 1000.0

        # The default factor doesn't turn `Float32` values into `Float64`
        refinement_ = TrixiParticles.ParticleRefinement(; spacing_ratio=2.0f0,
                                                        min_spacing=0.05f0,
                                                        max_spacing=0.1f0,
                                                        reference_density=1000.0f0)
        @test refinement_ isa TrixiParticles.ParticleRefinement{Float32}
        @test refinement_.smoothing_length_factor == 1.2f0
    end

    @testset "$name Without Refinement" for (name, create_system) in ("WCSPH" => wcsph,
                                             "EDAC" => edac)
        system = create_system()

        @test isnothing(TrixiParticles.get_refinement(system))
        @test !TrixiParticles.has_variable_smoothing_length(system)
        @test TrixiParticles.smoothing_length(system) == 0.12
        @test TrixiParticles.smoothing_length(system, 2) == 0.12
        @test TrixiParticles.initial_smoothing_length(system) == 0.12
        @test TrixiParticles.particle_spacing(system, 3) == 0.1

        # The smoothing length is constant, so this must not change anything
        TrixiParticles.set_particle_smoothing_length!(system, 2, 0.2)
        @test TrixiParticles.smoothing_length(system, 2) == 0.12
    end

    @testset "$name With Refinement" for (name, create_system) in ("WCSPH" => wcsph,
                                          "EDAC" => edac)
        system = create_system(; particle_refinement=refinement)

        @test TrixiParticles.get_refinement(system) == refinement
        @test TrixiParticles.has_variable_smoothing_length(system)
        @test TrixiParticles.smoothing_length(system) == fill(0.12, 3)
        @test eltype(TrixiParticles.smoothing_length(system)) == eltype(system)
        @test TrixiParticles.initial_smoothing_length(system) ≈ 1.2 * 0.1

        TrixiParticles.set_particle_smoothing_length!(system, 2, 0.2)
        @test TrixiParticles.smoothing_length(system) == [0.12, 0.2, 0.12]
        @test TrixiParticles.smoothing_length(system, 2) == 0.2

        # The particle spacing follows from the mass
        @test TrixiParticles.particle_spacing(system, 1) ≈ 0.1
        @test TrixiParticles.particle_spacing(system, 3) ≈ 0.05

        TrixiParticles.set_particle_mass!(system, 1, 2.5)
        @test TrixiParticles.particle_spacing(system, 1) ≈ 0.05
    end

    @testset "Smoothing Length Must Match the Refinement" begin
        # The neighborhood search uses `smoothing_length_factor * particle_spacing` = 0.12.
        # A larger smoothing length would miss neighbors.
        error_str = "with particle refinement, `smoothing_length` (0.15) must be " *
                    "`smoothing_length_factor * particle_spacing` " *
                    "($(1.2 * 0.1))"
        @test_throws ArgumentError(error_str) wcsph(; smoothing_length=0.15,
                                                    particle_refinement=refinement)
    end

    @testset "`Float32` System With a `Float64` Refinement" begin
        initial_condition_32 = InitialCondition(; coordinates=Float32.(coordinates),
                                                mass=Float32.(mass),
                                                density=Float32.(density),
                                                particle_spacing=0.1f0)
        system = WeaklyCompressibleSPHSystem(initial_condition_32;
                                             smoothing_kernel, smoothing_length=0.12f0,
                                             state_equation,
                                             density_calculator=ContinuityDensity(),
                                             particle_refinement=refinement)

        # The refinement is converted to the element type of the system
        @test TrixiParticles.get_refinement(system) isa
              TrixiParticles.ParticleRefinement{Float32}
        @test eltype(TrixiParticles.smoothing_length(system)) == Float32
        @test TrixiParticles.initial_smoothing_length(system) isa Float32
        @test TrixiParticles.particle_spacing(system, 1) isa Float32
        @test TrixiParticles.particle_spacing(system, 1) ≈ 0.1f0
    end

    # `update_beta!`, `edac_damping_coefficients` and `pressure_evolution!` with variable
    # smoothing lengths must stay in `Float32`
    @testset "`Float32` EDAC With a `Float64` Refinement" begin
        initial_condition_32 = InitialCondition(; coordinates=Float32.(coordinates),
                                                mass=Float32.(mass),
                                                density=Float32.(density),
                                                pressure=Float32[10, 20, 30],
                                                velocity=Float32[1 0 -1; 0 0 0],
                                                particle_spacing=0.1f0)
        system = EntropicallyDampedSPHSystem(initial_condition_32;
                                             smoothing_kernel, smoothing_length=0.12f0,
                                             sound_speed=10.0f0,
                                             particle_refinement=refinement)
        semi = Semidiscretization(system; parallelization_backend=SerialBackend())
        ode = semidiscretize(semi, (0.0f0, 0.1f0))
        v_ode, u_ode = ode.u0.x
        dv_ode = zero(v_ode)
        TrixiParticles.kick!(dv_ode, v_ode, u_ode, ode.p, 0.0f0)

        @test eltype(dv_ode) == Float32
        @test eltype(ode.p.semi.systems[1].cache.beta) == Float32
        @test all(isfinite, dv_ode)
        @test any(!iszero, dv_ode)
    end

    @testset "`show` of the Systems Mentions the Refinement" for (name, create_system) in
                                                                 ("WCSPH" => wcsph,
                                                                  "EDAC" => edac)
        line = "particle refinement"

        box = repr("text/plain", create_system(; particle_refinement=refinement))
        @test occursin(line, box)
        @test occursin("spacing 0.05 to 0.1", box)

        @test !occursin(line, repr("text/plain", create_system()))
    end

    @testset "Buffer Particles Have a Smoothing Length" begin
        system = wcsph(; particle_refinement=refinement, buffer_size=2)

        @test TrixiParticles.smoothing_length(system) == fill(0.12, 5)
    end

    @testset "Semidiscretization, Right-Hand Side, Output and Adapt" begin
        system = wcsph(; particle_refinement=refinement)
        semi = Semidiscretization(system)
        ode = semidiscretize(semi, (0.0, 0.1))
        semi = ode.p.semi
        system = semi.systems[1]

        v_ode, u_ode = ode.u0.x
        dv_ode = zero(v_ode)
        TrixiParticles.kick!(dv_ode, v_ode, u_ode, ode.p, 0.0)
        @test all(isfinite, dv_ode)

        # The metadata holds scalars, the per-particle values are point data
        system_data = Dict{String, Any}()
        TrixiParticles.add_system_data!(system_data, system)
        @test system_data["smoothing_length"] ≈ 0.12
        @test system_data["particle_spacing"] == 0.1

        TrixiParticles.set_particle_smoothing_length!(system, 2, 0.2)
        mktempdir() do output_directory
            trixi2vtk(ode.u0, semi, 0.0; output_directory)
            file = only(filter(endswith(".vtu"), readdir(output_directory, join=true)))

            vtk_file = TrixiParticles.ReadVTK.VTKFile(file)
            point_data = TrixiParticles.ReadVTK.get_point_data(vtk_file)
            get_data(name) = Array(TrixiParticles.ReadVTK.get_data(point_data[name]))

            @test get_data("smoothing_length") == [0.12, 0.2, 0.12]
            @test get_data("particle_spacing") ≈ [0.1, 0.1, 0.05]
        end

        system_cpu = Adapt.adapt(Array, system)
        @test TrixiParticles.get_refinement(system_cpu) == refinement
        @test TrixiParticles.smoothing_length(system_cpu) == [0.12, 0.2, 0.12]
    end
end
