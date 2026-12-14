include("characteristic_variables.jl")
include("mirroring.jl")
include("boundary_zone.jl")
include("pressure_model.jl")

@testset verbose=true "Free-Surface Shifting Ramp" begin
    particle_spacing = 0.1
    smoothing_kernel = SchoenbergCubicSplineKernel{2}()
    smoothing_length = 0.5
    compact_support = TrixiParticles.compact_support(smoothing_kernel, smoothing_length)

    zone_width = 3 * compact_support
    distances_from_free_surface = compact_support .* [0.5, 1.0, 1.5, 2.0]
    coordinates = stack(SVector(-zone_width + distance, 0.5)
                        for distance in distances_from_free_surface)
    initial_condition = InitialCondition(; coordinates, density=1.0,
                                         particle_spacing)

    fluid = RectangularShape(particle_spacing, (2, 2), (0.0, 0.0), density=1.0)
    fluid_system = EntropicallyDampedSPHSystem(fluid; smoothing_kernel,
                                               smoothing_length, sound_speed=1.0,
                                               shifting_technique=ParticleShiftingTechnique())

    boundary_zone = BoundaryZone(; boundary_face=([0.0, 0.0], [0.0, 1.0]),
                                 face_normal=[1.0, 0.0], boundary_type=InFlow(),
                                 open_boundary_layers=round(Int,
                                                            zone_width / particle_spacing),
                                 initial_condition, density=1.0, particle_spacing)
    open_boundary = OpenBoundarySystem(boundary_zone; fluid_system, buffer_size=0,
                                       boundary_model=BoundaryModelDynamicalPressureZhang())
    open_boundary.boundary_zone_indices .= 1

    unmodified_delta_v = [1.0, -2.0]
    for particle in axes(open_boundary.cache.delta_v, 2)
        open_boundary.cache.delta_v[:, particle] .= unmodified_delta_v
    end

    TrixiParticles.modify_shifting_at_free_surfaces!(open_boundary,
                                                     initial_condition.coordinates,
                                                     DummySemidiscretization())

    kernel_max = TrixiParticles.smoothing_kernel(open_boundary, 0, 1)

    @test iszero(open_boundary.cache.delta_v[:, 1])
    @test iszero(open_boundary.cache.delta_v[:, 2])

    dist_from_cutoff = 2 * compact_support - distances_from_free_surface[3]
    shifting_weight = TrixiParticles.smoothing_kernel(open_boundary, dist_from_cutoff,
                                                      3) / kernel_max
    @test isapprox(open_boundary.cache.delta_v[:, 3],
                   unmodified_delta_v * shifting_weight)

    @test open_boundary.cache.delta_v[:, 4] == unmodified_delta_v
end

@trixi_testset "Sun transport of evolved Zhang buffer velocities" begin
    TP = TrixiParticles
    dx = 1 / 16
    h = 2dx
    kernel = WendlandC6Kernel{2}()
    profile(x) = SVector(x[1], 0.0)
    fluid = RectangularShape(dx, (16, 16), (0.0, 0.0); density=1.0, velocity=profile)
    system = EntropicallyDampedSPHSystem(fluid; smoothing_kernel=kernel, smoothing_length=h,
                                         sound_speed=10.0,
                                         density_calculator=ContinuityDensity(),
                                         shifting_technique=ConsistentShiftingSun2019(),
                                         buffer_size=0)
    coords = RectangularShape(dx, (12, 16), (-12dx, 0.0); density=1.0).coordinates
    coords[1, -2dx .< coords[1, :] .< -dx] .+= 0.18dx
    for prescribed in (false, true)
        ic = InitialCondition(; coordinates=coords, density=1.0, velocity=profile,
                              particle_spacing=dx)
        zone = BoundaryZone(; boundary_face=([0.0, 0.0], [0.0, 1.0]),
                            face_normal=[1.0, 0.0],
                            open_boundary_layers=12, initial_condition=ic, density=1.0,
                            particle_spacing=dx,
                            reference_velocity=prescribed ? ((x, t) -> profile(x)) :
                                               nothing)
        boundary = OpenBoundarySystem(zone; fluid_system=system, buffer_size=0,
                                      boundary_model=BoundaryModelDynamicalPressureZhang())
        semi = Semidiscretization(system, boundary; parallelization_backend=SerialBackend())
        ode = semidiscretize(semi, (0.0, 1.0); reset_threads=false)
        v, u = ode.u0.x
        dv = zero(v)
        TP.update_systems_and_nhs(v, u, semi, 0.0)
        TP.system_interaction!(dv, v, u, semi)
        # This buffer stencil has full support and includes particles across the transition face.
        a = findfirst(x -> -dx < x[1] < 0 && 2h < x[2] < 1-2h, eachcol(coords))
        w = boundary.cache.delta_v[:, a]
        expected = sum(eachcol(hcat(fluid.coordinates, coords))) do x
            r = SVector{2}(coords[:, a] - x)
            dx^2 * (x[1] - coords[1, a]) * dot(w, TP.kernel_grad(kernel, r, norm(r), h))
        end
        @test abs(expected) > 0.01
        GC.@preserve dv begin
            acceleration = TP.wrap_v(dv, boundary, semi)[1, a]
            @test acceleration ≈ (prescribed ? 0.0 : expected)
        end
    end
end

@testset verbose=true "Calculate Flow Rate" begin
    particle_spacing = 0.01

    # Define a parabolic velocity profile
    velocity_function(pos) = [4 * (pos[2] - 0.5) * (1.5 - pos[2]), 0.0]

    # Create fluid domain with the specified velocity profile
    n_particles_y = round(Int, 2 / particle_spacing)
    fluid = RectangularShape(particle_spacing, (4, n_particles_y), (0.0, 0.0),
                             density=1000.0, velocity=velocity_function)

    smoothing_length = 1.3 * particle_spacing
    smoothing_kernel = WendlandC2Kernel{ndims(fluid)}()
    fluid_system = EntropicallyDampedSPHSystem(fluid; smoothing_kernel,
                                               smoothing_length, sound_speed=1.0)
    fluid_system.cache.density .= fluid.density

    # Use a smaller cross-sectional area to test user-defined area functionality
    # and to perform interpolation within an embedded domain.
    # (In a simulation with solid boundaries, wall velocities would also be included.)
    sample_points = RectangularShape(particle_spacing, (1, round(Int, n_particles_y / 2)),
                                     (0.0, 0.5), density=1.0).coordinates

    zone = BoundaryZone(; boundary_face=([0.0, 0.0], [0.0, 2.0]), face_normal=(-1.0, 0.0),
                        open_boundary_layers=10, density=1000.0, particle_spacing,
                        sample_points,
                        reference_velocity=(pos, t) -> velocity_function(pos))

    open_boundary = OpenBoundarySystem(zone; fluid_system,
                                       boundary_model=BoundaryModelMirroringTafuni(),
                                       calculate_flow_rate=true, buffer_size=0)

    semi = Semidiscretization(fluid_system, open_boundary)
    TrixiParticles.initialize_neighborhood_searches!(semi)
    TrixiParticles.initialize!(open_boundary, semi)

    # Set up ODE for initial conditions
    ode = semidiscretize(semi, (0, 1))
    v_ode, u_ode = ode.u0.x

    boundary_zone = first(open_boundary.boundary_zones)

    @testset verbose=true "Velocity Interpolation" begin
        TrixiParticles.interpolate_velocity!(open_boundary, boundary_zone,
                                             v_ode, u_ode, semi)

        coords = reinterpret(reshape, SVector{2, Float64},
                             boundary_zone.cache.sample_points)
        vels_analytic = first.(velocity_function.(coords))
        vels_interpolated = first.(reinterpret(reshape, SVector{2, Float64},
                                               boundary_zone.cache.sample_velocity))

        @test isapprox(vels_interpolated, vels_analytic, rtol=1e-3)
    end

    @testset verbose=true "Flow Rate Calculation" begin
        TrixiParticles.calculate_flow_rate!(open_boundary, v_ode, u_ode, semi)

        Q_analytic = zone.cache.cross_sectional_area * (2 / 3)
        Q_calculated = first(open_boundary.cache.boundary_zones_flow_rate)[]

        @test isapprox(Q_analytic, Q_calculated; rtol=1e-3)
    end
end
