@testset verbose=true "Particle Setters and Smoothing Length" begin
    state_equation = StateEquationCole(; sound_speed=10.0, reference_density=1000.0,
                                       exponent=1)

    function initial_condition(NDIMS)
        coordinates = zeros(NDIMS, 2)
        coordinates[1, 2] = 0.1

        return InitialCondition(; coordinates, mass=[1.0, 1.0], density=[1000.0, 1000.0],
                                particle_spacing=0.1)
    end

    # Each system gets its own initial condition, since `set_particle_mass!` changes it
    function create_system(name, NDIMS)
        ic = initial_condition(NDIMS)
        smoothing_kernel = WendlandC2Kernel{NDIMS}()
        smoothing_length = 0.2

        if name == "WCSPH With `SummationDensity`"
            return WeaklyCompressibleSPHSystem(ic; smoothing_kernel, smoothing_length,
                                               density_calculator=SummationDensity(),
                                               state_equation)
        elseif name == "WCSPH With `ContinuityDensity`"
            return WeaklyCompressibleSPHSystem(ic; smoothing_kernel, smoothing_length,
                                               density_calculator=ContinuityDensity(),
                                               state_equation)
        elseif name == "EDAC"
            return EntropicallyDampedSPHSystem(ic; smoothing_kernel, smoothing_length,
                                               sound_speed=10.0)
        else
            return ImplicitIncompressibleSPHSystem(ic; smoothing_kernel, smoothing_length,
                                                   reference_density=1000.0,
                                                   time_step=1e-3)
        end
    end

    names = ("WCSPH With `SummationDensity`", "WCSPH With `ContinuityDensity`", "EDAC",
             "IISPH")

    @testset verbose=true "$name, $(NDIMS)D" for name in names, NDIMS in (2, 3)
        system = create_system(name, NDIMS)

        # Distinct values in all rows of `v`, including the pressure (EDAC) and the
        # density (`ContinuityDensity`) after the velocity rows
        n_v = TrixiParticles.v_nvariables(system)
        v = reshape(collect(1.0:(2 * n_v)), n_v, 2)
        v_before = copy(v)
        u = zeros(NDIMS, 2)

        velocity = ntuple(i -> 10.0 * i, NDIMS)
        TrixiParticles.set_particle_velocity!(v, system, 2, velocity)
        @test v[1:NDIMS, 2] == collect(velocity)
        # The other particle and the rows after the velocity are unchanged
        @test v[:, 1] == v_before[:, 1]
        @test v[(NDIMS + 1):end, 2] == v_before[(NDIMS + 1):end, 2]

        position = ntuple(i -> 3.0 + i, NDIMS)
        TrixiParticles.set_particle_position!(u, system, 2, position)
        @test u[:, 2] == collect(position)
        @test iszero(u[:, 1])

        TrixiParticles.set_particle_mass!(system, 2, 0.5)
        @test system.mass == [1.0, 0.5]

        @test TrixiParticles.smoothing_length(system) == 0.2

        # The smoothing length is written to the metadata of the VTK files
        system_data = Dict{String, Any}()
        TrixiParticles.add_system_data!(system_data, system)
        @test system_data["smoothing_length"] == 0.2
    end
end
