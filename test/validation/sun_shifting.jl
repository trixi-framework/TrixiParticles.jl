@trixi_testset "Density-neutral shifting with summation density" begin
    include(joinpath(validation_dir(), "general", "sun_shifting.jl"))
    TP = TrixiParticles
    sun = ConsistentShiftingSun2019()
    @test SunShiftingStudy.projected_sun(sun, 0) === sun
    @test_throws ArgumentError SunShiftingStudy.projected_sun(sun, -1)
    @test_throws ArgumentError SunShiftingStudy.projected_sun(sun, 1.5)
    n = 12
    dx = 1 / n
    h = 2dx
    kernel = WendlandC6Kernel{2}()
    eos = StateEquationCole(sound_speed=10.0, reference_density=1.0, exponent=1)
    fluid_ic = RectangularShape(dx, (n, n), (0.0, 0.0); density=1.0)
    fluid_ic.coordinates .+= 0.4dx .* (rand(Random.MersenneTwister(7), 2, n^2) .- 0.5)
    wall_ic = RectangularShape(dx, (n, 3), (0.0, -3dx); density=1.0)

    function shifted_state(iterations; wall, density_calculator=SummationDensity())
        shifting = SunShiftingStudy.projected_sun(sun, iterations)
        fluid = WeaklyCompressibleSPHSystem(deepcopy(fluid_ic); smoothing_kernel=kernel,
                                            smoothing_length=h, density_calculator,
                                            state_equation=eos,
                                            shifting_technique=shifting)
        systems,
        search = if wall
            model = BoundaryModelDummyParticles(wall_ic.density, wall_ic.mass,
                                                AdamiPressureExtrapolation(), kernel, h;
                                                state_equation=eos)
            ((fluid, WallBoundarySystem(wall_ic, model)), GridNeighborhoodSearch{2}())
        else
            box = PeriodicBox(min_corner=[0.0, 0.0], max_corner=[1.0, 1.0])
            ((fluid,), GridNeighborhoodSearch{2}(periodic_box=box))
        end
        semi = Semidiscretization(systems...; parallelization_backend=SerialBackend(),
                                  neighborhood_search=search)
        ode = semidiscretize(semi, (0.0, 1.0); reset_threads=false)
        v_ode, u_ode = ode.u0.x
        TP.kick!(similar(v_ode), v_ode, u_ode, ode.p, 0.0)
        semi = ode.p.semi
        fluid = first(semi.systems)
        return (; semi, fluid, v_ode, u_ode, shift=copy(fluid.cache.delta_v))
    end

    # Raw summed density of the fluid, including fixed wall particles
    function raw_density(x; wall)
        neighbors = wall ? hcat(x, wall_ic.coordinates) : x
        masses = wall ? vcat(fluid_ic.mass, wall_ic.mass) : fluid_ic.mass
        return map(axes(x, 2)) do a
            sum(axes(neighbors, 2)) do b
                d = x[:, a] - neighbors[:, b]
                wall || (d = d .- round.(d)) # periodic minimum image
                masses[b] * TP.kernel(kernel, norm(d), h)
            end
        end
    end
    directional_derivative(x, field;
                           wall) = (raw_density(x .+ 1e-7 .* field; wall) .-
                                    raw_density(x .- 1e-7 .* field; wall)) ./
                                   2e-7

    for wall in (false, true)
        plain = shifted_state(0; wall)
        # Enough iterations for the conjugate gradients to converge on this small cloud
        projected = shifted_state(300; wall)
        partial = shifted_state(5; wall)
        (; semi, fluid, v_ode, u_ode) = plain
        u = TP.wrap_u(u_ode, fluid, semi)
        x = Matrix(TP.current_coordinates(u, fluid))
        rate = similar(fluid.mass)

        # The rate operator is the derivative of the summed density along the shift.
        SunShiftingStudy.summation_density_rate!(rate, plain.shift, fluid, u, v_ode, u_ode,
                                                 semi)
        @test norm(rate) > 1e-3
        @test directional_derivative(x, plain.shift; wall) ≈ rate rtol=1e-5

        # The projected shift leaves the summed density unchanged to first order
        rate_plain = norm(rate)
        SunShiftingStudy.summation_density_rate!(rate, projected.shift, fluid, u, v_ode,
                                                 u_ode, semi)
        @test norm(rate) < 1e-10 * rate_plain
        @test norm(directional_derivative(x, projected.shift; wall)) <
              1e-4 * norm(directional_derivative(x, plain.shift; wall))
        @test norm(projected.shift .* sqrt.(fluid_ic.mass')) <
              norm(plain.shift .* sqrt.(fluid_ic.mass'))
        @test projected.shift != plain.shift

        # A few iterations already remove most of the change
        SunShiftingStudy.summation_density_rate!(rate, partial.shift, fluid, u, v_ode,
                                                 u_ode, semi)
        @test norm(rate) < 0.5 * rate_plain
    end

    # The projection only applies to summed densities.
    continuity = shifted_state(0; wall=false, density_calculator=ContinuityDensity())
    projected = shifted_state(5; wall=false, density_calculator=ContinuityDensity())
    @test projected.shift == continuity.shift
end

@trixi_testset "Local strain speed on disconnected 3D clouds" begin
    include(joinpath(validation_dir(), "general", "sun_shifting.jl"))
    for bad in (0.0, -1.0, Inf, NaN, :unknown)
        @test_throws ArgumentError SunShiftingStudy.local_sun(bad, 8.0f0)
    end
    # Both clouds have an irregular stencil and a nonzero geometric Sun shift.
    # Within a single system the rotation must not shift, but the shear must.
    dx = 0.1f0
    h = 2dx
    base = RectangularShape(dx, (5, 5, 5), (0.0f0, 0.0f0, 0.0f0); density=1.0f0).coordinates
    base .+= dx .* (rand(Random.MersenneTwister(21), Float32, size(base)) .- 0.5f0) / 4
    x = hcat(base, base .+ [1.0f0, 0.0f0, 0.0f0])
    rotate = Float32[0 0 -2; 0 0 0; 2 0 0]
    shear = Float32[0 0 -2; 0 0 0; 0 0 0]
    ic = InitialCondition(; coordinates=x, velocity=hcat(rotate * base, shear * base),
                          density=1.0f0, particle_spacing=dx)

    function shift(technique)
        eos = StateEquationCole(sound_speed=8.0f0, reference_density=1.0f0, exponent=1)
        fluid = WeaklyCompressibleSPHSystem(ic; state_equation=eos,
                                            smoothing_kernel=WendlandC6Kernel{3}(),
                                            smoothing_length=h,
                                            density_calculator=SummationDensity(),
                                            gradient_correction=GradientCorrection(),
                                            shifting_technique=technique)
        semi = Semidiscretization(fluid; parallelization_backend=SerialBackend())
        ode = semidiscretize(semi, (0.0f0, 0.01f0); reset_threads=false)
        v, u = ode.u0.x
        TrixiParticles.update_systems_and_nhs(v, u, ode.p.semi, 0.0f0)
        return only(ode.p.semi.systems).cache.delta_v
    end
    unit = shift(ConsistentShiftingSun2019(sound_speed_factor=0.125f0))
    measured = shift(SunShiftingStudy.local_sun(3.6f0, 8.0f0))
    n = size(base, 2)
    @test norm(unit[:, 1:n]) > 0.1f0
    @test norm(measured[:, 1:n]) < 1.0f-5 * norm(unit[:, 1:n])
    @test measured[:, (n + 1):end] ≈ (3.6f0 * dx * 2) .* unit[:, (n + 1):end]

    # In the shear cloud v_x = -2z: d|r|/dt = -2 r_x r_z / |r|.
    # Independently enumerate the actual supported pairs (no SPH gradient).
    automatic = SunShiftingStudy.local_sun(:auto, 8.0f0)
    pair_shift = shift(automatic)
    @test eltype(pair_shift) == Float32
    @test norm(pair_shift[:, 1:n]) < 1.0f-5 * norm(unit[:, 1:n])
    speeds = map(eachcol(base)) do xa
        maximum(eachcol(base)) do xb
            d = xa - xb
            r = norm(d)
            0 < r < 2h ? abs(2 * d[1] * d[3]) / r : 0.0f0
        end
    end
    @test pair_shift[:, (n + 1):end] ≈ unit[:, (n + 1):end] .* transpose(speeds)
    ic.velocity .+= Float32[2, -1, 0.5]
    @test shift(automatic) ≈ pair_shift
end
