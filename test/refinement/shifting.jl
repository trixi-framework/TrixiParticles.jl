@testset verbose=true "Shifting" begin
    smoothing_kernel = WendlandC2Kernel{2}()
    sound_speed = 10.0
    reference_density = 1000.0
    state_equation = StateEquationCole(; sound_speed, reference_density, exponent=7)
    particle_spacing = 0.05
    smoothing_length = 1.2 * particle_spacing

    # The default update strategy does not support inactive particles
    neighborhood_search = GridNeighborhoodSearch{2}(update_strategy=SerialUpdate())

    refinement = TrixiParticles.ParticleRefinement(; spacing_ratio=1.2, min_spacing=0.025,
                                                   max_spacing=0.05, reference_density)

    # A closed tank, so that the lattice continues into the walls
    tank = RectangularTank(particle_spacing, (1.0, 1.0), (1.0, 1.0), reference_density;
                           n_layers=3)
    boundary_model = BoundaryModelDummyParticles(tank.boundary.density, tank.boundary.mass,
                                                 AdamiPressureExtrapolation(),
                                                 smoothing_kernel, smoothing_length;
                                                 state_equation)
    nearest_particle(coordinates,
                     x) = argmin(vec(sum(abs2, coordinates .- x, dims=1)))

    # A particle in the middle of the tank, far away from the walls
    center = nearest_particle(tank.fluid.coordinates, [0.475, 0.475])

    function wcsph(fluid; density_calculator=ContinuityDensity(), buffer_size=4,
                   particle_refinement=refinement, kwargs...)
        return WeaklyCompressibleSPHSystem(fluid; smoothing_kernel, smoothing_length,
                                           state_equation, density_calculator,
                                           particle_refinement, buffer_size, kwargs...)
    end

    function edac(fluid; density_calculator=SummationDensity(), buffer_size=4,
                  particle_refinement=refinement, kwargs...)
        return EntropicallyDampedSPHSystem(fluid; smoothing_kernel, smoothing_length,
                                           sound_speed, density_calculator,
                                           particle_refinement, buffer_size, kwargs...)
    end

    function semidiscretize_systems(fluid_system; compute_rhs=true,
                                    boundary_model=boundary_model)
        semi = Semidiscretization(fluid_system,
                                  WallBoundarySystem(tank.boundary, boundary_model);
                                  neighborhood_search,
                                  parallelization_backend=SerialBackend())
        ode = semidiscretize(semi, (0.0, 0.1))
        v_ode, u_ode = ode.u0.x

        # Compute the summation density and the boundary pressure
        compute_rhs && TrixiParticles.kick!(zero(v_ode), v_ode, u_ode, ode.p, 0.0)

        return v_ode, u_ode, ode.p.semi
    end

    @testset verbose=true "ShiftingHaftu Constructor and Kernel Check" begin
        @test_throws ArgumentError("`max_iterations` must be at least 1") TrixiParticles.ShiftingHaftu(max_iterations=0)
        @test_throws ArgumentError("`tolerance` must be non-negative") TrixiParticles.ShiftingHaftu(tolerance=-0.1)
        @test TrixiParticles.ShiftingHaftu(tolerance=0.0).tolerance == 0.0
        @test_throws ArgumentError("`theta` must be positive") TrixiParticles.ShiftingHaftu(theta=0.0)
        @test_throws ArgumentError("`max_shift_factor` must be positive") TrixiParticles.ShiftingHaftu(max_shift_factor=0.0)

        fluid_bad_kernel = EntropicallyDampedSPHSystem(tank.fluid;
                                                       smoothing_kernel=WendlandC4Kernel{2}(),
                                                       smoothing_length, sound_speed,
                                                       particle_refinement=refinement,
                                                       buffer_size=4)
        @test_throws ArgumentError Semidiscretization(fluid_bad_kernel; neighborhood_search,
                                                      parallelization_backend=SerialBackend())
    end

    # The fluid of the tank with the particle `center` moved by `offset`
    function perturbed_fluid(offset)
        fluid = deepcopy(tank.fluid)
        fluid.coordinates[:, center] .+= offset

        return fluid
    end

    @testset verbose=true "Kernel Inflection Point" begin
        kernels = (SchoenbergCubicSplineKernel{2}(), SchoenbergQuinticSplineKernel{2}(),
                   WendlandC2Kernel{2}())

        @testset "$(nameof(typeof(kernel)))" for kernel in kernels
            h = 0.3
            xi = TrixiParticles.kernel_inflection_point(kernel)
            dW(r) = TrixiParticles.kernel_deriv(kernel, r, h)

            # The second derivative of the kernel changes its sign at `xi * h`
            eps = 1e-6
            d2W(r) = (dW(r + eps) - dW(r - eps)) / (2 * eps)

            @test abs(d2W(xi * h)) < 1e-5 * abs(d2W(0.1 * h))
            @test sign(d2W((xi - 0.05) * h)) != sign(d2W((xi + 0.05) * h))
        end

        @test_throws "shifting with particle refinement is not supported" TrixiParticles.kernel_inflection_point(GaussianKernel{2}())
    end

    setups = [
        ("WCSPH with `ContinuityDensity`", wcsph, ContinuityDensity()),
        ("WCSPH with `SummationDensity`", wcsph, SummationDensity()),
        ("EDAC with `ContinuityDensity`", edac, ContinuityDensity()),
        ("EDAC with `SummationDensity`", edac, SummationDensity())
    ]

    @testset verbose=true "$name" for (name, create_fluid, density_calculator) in setups
        @testset "Uniform Lattice is Not Shifted" begin
            v_ode, u_ode,
            semi = semidiscretize_systems(create_fluid(tank.fluid; density_calculator))
            system = semi.systems[1]
            u = TrixiParticles.wrap_u(u_ode, system, semi)
            v = TrixiParticles.wrap_v(v_ode, system, semi)
            u_old = copy(u)
            v_old = copy(v)

            # The smoothing lengths are reset to the spacing of the masses (Eq. 35)
            TrixiParticles.smoothing_length(system) .= particle_spacing

            TrixiParticles.shift_particles!(semi, v_ode, u_ode)

            @test isapprox(u, u_old, atol=1e-14)
            @test isapprox(v, v_old, atol=1e-10)

            active = TrixiParticles.each_active_particle(system)
            @test all(≈(smoothing_length),
                      TrixiParticles.smoothing_length(system)[active])
        end

        @testset "Perturbed Particle is Shifted Back" begin
            offset = [0.2, -0.1] * particle_spacing
            v_ode, u_ode,
            semi = semidiscretize_systems(create_fluid(perturbed_fluid(offset);
                                                       density_calculator))
            system = semi.systems[1]
            u = TrixiParticles.wrap_u(u_ode, system, semi)
            u_inactive = copy(u[:, (end - 3):end])

            TrixiParticles.shift_particles!(semi, v_ode, u_ode)

            # The particle moves back towards its lattice position
            displacement = u[:, center] - tank.fluid.coordinates[:, center]
            @test norm(displacement) < 0.5 * norm(offset)

            # The total shift of all iterations is stored for the property corrections
            total_shift = reshape(system.cache.total_shift, 2, :)
            @test u[:, center] ≈
                  perturbed_fluid(offset).coordinates[:, center] +
                  total_shift[:, center]

            # Inactive particles are not shifted
            @test u[:, (end - 3):end] == u_inactive
        end

        @testset "Properties of Linear Fields are Corrected" begin
            offset = [0.2, -0.1] * particle_spacing
            v_ode, u_ode,
            semi = semidiscretize_systems(create_fluid(perturbed_fluid(offset);
                                                       density_calculator))
            system = semi.systems[1]
            u = TrixiParticles.wrap_u(u_ode, system, semi)
            v = TrixiParticles.wrap_v(v_ode, system, semi)

            grad_p = SVector(100.0, -50.0)
            grad_v = TrixiParticles.SMatrix{2, 2}(1.0, 0.5, -2.0, 3.0)
            grad_rho = SVector(2.0, 1.0)

            for particle in TrixiParticles.each_active_particle(system)
                x = TrixiParticles.current_coords(u, system, particle)
                TrixiParticles.set_particle_pressure!(v, system, particle,
                                                      1000.0 + dot(grad_p, x))
                TrixiParticles.set_particle_velocity!(v, system, particle, grad_v * x)
                TrixiParticles.set_particle_density!(v, system, particle,
                                                     reference_density + dot(grad_rho, x))
            end

            p_old = TrixiParticles.current_pressure(v, system, center)
            v_old = TrixiParticles.current_velocity(v, system, center)
            rho_old = TrixiParticles.current_density(v, system, center)

            TrixiParticles.shift_particles!(semi, v_ode, u_ode)

            shift = reshape(system.cache.total_shift, 2, :)[:, center]
            @test norm(shift) > 0.01 * particle_spacing

            # The gradients of linear fields are only approximated by SPH
            p_new = TrixiParticles.current_pressure(v, system, center)
            @test isapprox(p_new - p_old, dot(grad_p, shift), rtol=0.05)

            v_new = TrixiParticles.current_velocity(v, system, center)
            @test isapprox(v_new - v_old, grad_v * shift, rtol=0.05)

            rho_new = TrixiParticles.current_density(v, system, center)
            if density_calculator isa ContinuityDensity
                @test isapprox(rho_new - rho_old, dot(grad_rho, shift), rtol=0.05)
            else
                # The summation density is computed from the shifted positions
                # in the next evaluation of the right-hand side.
                @test rho_new == rho_old
            end
        end

        # A particle next to the bottom wall is moved towards the wall, so that shifting
        # moves it back. The fluid moves parallel to the resting wall.
        @testset "Velocity Correction at $wall_type Walls" for wall_type in ("Free-Slip",
                                                                "No-Slip")
            # The wall viscosity requires a fluid viscosity
            fluid_viscosity = ViscosityAdami(nu=1e-3)
            wall_viscosity = wall_type == "No-Slip" ? fluid_viscosity : nothing
            wall_model = BoundaryModelDummyParticles(tank.boundary.density,
                                                     tank.boundary.mass,
                                                     AdamiPressureExtrapolation(),
                                                     smoothing_kernel, smoothing_length;
                                                     state_equation,
                                                     viscosity=wall_viscosity)
            near_wall = nearest_particle(tank.fluid.coordinates, [0.475, 0.025])
            fluid = deepcopy(tank.fluid)
            fluid.coordinates[:, near_wall] .+= [0.0, -0.2 * particle_spacing]
            fluid.velocity .= [1.0, 0.0]

            v_ode, u_ode,
            semi = semidiscretize_systems(create_fluid(fluid; density_calculator,
                                                       viscosity=fluid_viscosity),
                                          boundary_model=wall_model)
            system = semi.systems[1]
            v = TrixiParticles.wrap_v(v_ode, system, semi)

            TrixiParticles.shift_particles!(semi, v_ode, u_ode)

            shift = reshape(system.cache.total_shift, 2, :)[:, near_wall]
            @test shift[2] > 0.01 * particle_spacing

            v_new = TrixiParticles.current_velocity(v, system, near_wall)
            if wall_type == "Free-Slip"
                # The velocity does not change in the wall-normal direction
                # at a free-slip wall, so the correction must not change it
                @test isapprox(v_new, [1.0, 0.0], atol=1e-12)
            else
                # The velocity increases away from a no-slip wall
                @test v_new[1] > 1.0 + 0.01
            end
        end
    end

    @testset verbose=true "Smoothing Length (Eq. 35)" begin
        v_ode, u_ode, semi = semidiscretize_systems(edac(tank.fluid))
        system = semi.systems[1]
        u = TrixiParticles.wrap_u(u_ode, system, semi)

        # Change the mass of one particle and use a different smoothing length for all.
        # The compact support must be inside the search radius of the neighborhood search.
        TrixiParticles.set_particle_mass!(system, center, 2 * system.mass[center])
        TrixiParticles.smoothing_length(system) .= particle_spacing

        TrixiParticles.update_smoothing_lengths!(system, u, semi)

        # Brute force: the neighbors within the compact support of the old smoothing length
        active = collect(TrixiParticles.each_active_particle(system))
        radius = TrixiParticles.compact_support(smoothing_kernel, particle_spacing)
        function expected_smoothing_length(particle)
            neighbors = filter(neighbor -> norm(u[:, neighbor] - u[:, particle]) <= radius,
                               active)
            mass_avg = sum(system.mass[neighbors]) / length(neighbors)

            return 1.2 * sqrt(mass_avg / reference_density)
        end

        h = TrixiParticles.smoothing_length(system)
        neighbor_of_center = nearest_particle(tank.fluid.coordinates, [0.525, 0.475])
        far_away = nearest_particle(tank.fluid.coordinates, [0.125, 0.875])

        @test h[center] > smoothing_length
        @test isapprox(h[center], expected_smoothing_length(center), rtol=1e-12)
        @test isapprox(h[neighbor_of_center], expected_smoothing_length(neighbor_of_center),
                       rtol=1e-12)
        @test isapprox(h[far_away], smoothing_length, rtol=1e-12)
    end

    @testset verbose=true "Shifting of the Refinement" begin
        offset = [0.2, -0.1] * particle_spacing

        # Shift the perturbed fluid and return the shifted position of `center`
        function shifted_center(refinement_shifting)
            particle_refinement = TrixiParticles.ParticleRefinement(; spacing_ratio=1.2,
                                                                    min_spacing=0.025,
                                                                    max_spacing=0.05,
                                                                    reference_density,
                                                                    refinement_shifting)
            fluid = perturbed_fluid(offset)
            v_ode, u_ode,
            semi = semidiscretize_systems(edac(fluid; particle_refinement))
            system = semi.systems[1]
            u = TrixiParticles.wrap_u(u_ode, system, semi)
            TrixiParticles.smoothing_length(system) .= particle_spacing

            TrixiParticles.shift_particles!(semi, v_ode, u_ode)

            # The smoothing lengths are updated with and without shifting
            active = TrixiParticles.each_active_particle(system)
            @test all(≈(smoothing_length),
                      TrixiParticles.smoothing_length(system)[active])

            return u[:, center] - fluid.coordinates[:, center]
        end

        @testset "Default" begin
            (; refinement_shifting) = refinement
            @test refinement_shifting isa TrixiParticles.ShiftingHaftu
            @test refinement_shifting.max_iterations == 100
            @test refinement_shifting.tolerance == 2e-3
            @test refinement_shifting.theta == 0.5
            @test refinement_shifting.max_shift_factor == 0.05
        end

        @testset "Without Shifting" begin
            @test iszero(shifted_center(nothing))
        end

        @testset "One Iteration" begin
            shift_default = shifted_center(TrixiParticles.ShiftingHaftu())
            shift_single = shifted_center(TrixiParticles.ShiftingHaftu(max_iterations=1))

            # One iteration shifts by `theta` times Eq. 15, but at most `0.05 h`
            @test 0 < norm(shift_single) <= (1 + 1e-12) * 0.05 * smoothing_length
            @test norm(shift_single) < norm(shift_default)
        end

        @testset "Maximum Number of Iterations" begin
            @test_throws ArgumentError TrixiParticles.ShiftingHaftu(max_iterations=0)
            @test_throws ArgumentError TrixiParticles.ShiftingHaftu(max_iterations=-1)
            @test TrixiParticles.ShiftingHaftu(max_iterations=1).max_iterations == 1
        end

        @testset "Cap of the Iterations" begin
            # Without a tolerance, all iterations are done. Each iteration shifts a particle
            # by at most `max_shift_factor * h`, so the total shift grows with the number
            # of iterations until the particle reaches its equilibrium.
            max_shift = 0.05 * smoothing_length
            shifts = map(1:3) do max_iterations
                shifted_center(TrixiParticles.ShiftingHaftu(; max_iterations,
                                                            tolerance=0.0))
            end

            for (max_iterations, shift) in enumerate(shifts)
                @test norm(shift) <= (1 + 1e-12) * max_iterations * max_shift
            end
            @test norm(shifts[1]) < norm(shifts[2]) < norm(shifts[3])
        end

        @testset "Early Exit" begin
            # With a huge tolerance, the first iteration is the last one
            shift_single = shifted_center(TrixiParticles.ShiftingHaftu(max_iterations=1))
            shift_early = shifted_center(TrixiParticles.ShiftingHaftu(max_iterations=100,
                                                                      tolerance=1e10))
            shift_all = shifted_center(TrixiParticles.ShiftingHaftu(max_iterations=100,
                                                                    tolerance=0.0))

            @test shift_early == shift_single
            @test !isapprox(shift_all, shift_early, rtol=1e-3)
        end

        @testset "No Shifting Into Open Boundary Zones" begin
            fluid_system = edac(tank.fluid)

            # The inflow zone is left of the face at `x = 0`
            boundary_zone = BoundaryZone(; boundary_face=([0.0, 0.0], [0.0, 1.0]),
                                         face_normal=[1.0, 0.0], boundary_type=InFlow(),
                                         open_boundary_layers=2, density=reference_density,
                                         particle_spacing)
            open_boundary = OpenBoundarySystem(boundary_zone; fluid_system, buffer_size=4,
                                               boundary_model=BoundaryModelDynamicalPressureZhang())
            semi = Semidiscretization(fluid_system,
                                      WallBoundarySystem(tank.boundary, boundary_model),
                                      open_boundary; neighborhood_search,
                                      parallelization_backend=SerialBackend())
            ode = semidiscretize(semi, (0.0, 0.1))
            v_ode, u_ode = ode.u0.x
            semi = ode.p.semi
            system = semi.systems[1]
            u = TrixiParticles.wrap_u(u_ode, system, semi)
            coordinates = copy(u)

            # The same shift moves a particle next to the face (`x = 0.025`)
            # into the zone, but keeps `center` in the fluid
            near_face = nearest_particle(tank.fluid.coordinates, [0.025, 0.475])
            shift_ = [-0.6 * particle_spacing, 0.0]
            shift = reshape(system.cache.shift, 2, :)
            shift .= 0
            shift[:, near_face] .= shift_
            shift[:, center] .= shift_
            system.cache.total_shift .= 0

            max_relative_shift = TrixiParticles.apply_shift!(system, u, semi, 1.0, 1.0)

            total_shift = reshape(system.cache.total_shift, 2, :)
            @test u[:, near_face] == coordinates[:, near_face]
            @test iszero(total_shift[:, near_face])
            @test u[:, center] ≈ coordinates[:, center] + shift_
            @test total_shift[:, center] ≈ shift_

            # The rejected particle is excluded from the convergence check
            @test system.cache.relative_shift[near_face] == 0
            @test max_relative_shift ≈ norm(shift_) / smoothing_length

            # Without the open boundary, the particle next to the face is shifted
            v_ode, u_ode, semi = semidiscretize_systems(edac(tank.fluid), compute_rhs=false)
            system = semi.systems[1]
            u = TrixiParticles.wrap_u(u_ode, system, semi)
            shift = reshape(system.cache.shift, 2, :)
            shift .= 0
            shift[:, near_face] .= shift_
            TrixiParticles.apply_shift!(system, u, semi, 1.0, 1.0)

            @test u[:, near_face] ≈ coordinates[:, near_face] + shift_
        end
    end

    @testset verbose=true "Transport Velocity Formulation Is Rejected" begin
        shifting_technique = TransportVelocityAdami(background_pressure=1.0)
        error_str = "`TransportVelocityAdami` is not supported with particle refinement"

        @testset "WCSPH" begin
            system = wcsph(tank.fluid; shifting_technique)
            @test_throws "$error_str" Semidiscretization(system)
        end

        @testset "EDAC" begin
            system = edac(tank.fluid; shifting_technique)
            @test_throws "$error_str" Semidiscretization(system)
        end

        @testset "Without Refinement Next to a Refined System" begin
            system = wcsph(tank.fluid)
            system_tvf = wcsph(tank.fluid; shifting_technique,
                               particle_refinement=nothing, buffer_size=nothing)
            @test_throws "$error_str" Semidiscretization(system, system_tvf)
        end
    end

    @testset verbose=true "Particle Shifting Technique" begin
        # A perturbed lattice, so that the shifting velocity is not zero
        fluid = deepcopy(tank.fluid)
        fluid.coordinates .+= 0.1 * particle_spacing *
                              [sin(i + 3 * j) for i in 1:2, j in 1:nparticles(fluid)]

        function shifting_velocity(particle_refinement)
            shifting = ParticleShiftingTechnique()
            fluid_system = edac(fluid; density_calculator=ContinuityDensity(),
                                buffer_size=nothing, particle_refinement,
                                shifting_technique=shifting)
            # The right-hand side requires the `UpdateCallback` with this shifting
            v_ode, u_ode, semi = semidiscretize_systems(fluid_system, compute_rhs=false)
            system = semi.systems[1]
            v = TrixiParticles.wrap_v(v_ode, system, semi)
            u = TrixiParticles.wrap_u(u_ode, system, semi)
            TrixiParticles.set_particle_velocity!(v, system, 1, [1.0, 0.0])

            TrixiParticles.update_shifting_inner!(system, shifting, v, u, v_ode, u_ode,
                                                  semi)

            return copy(system.cache.delta_v)
        end

        @testset "Uniform Smoothing Length Matches Constant Smoothing Length" begin
            delta_v_constant = shifting_velocity(nothing)
            delta_v_uniform = shifting_velocity(refinement)

            @test any(!iszero, delta_v_constant)
            @test isapprox(delta_v_uniform, delta_v_constant, rtol=1e-12)
        end
    end

    @testset verbose=true "Spacing From the Smoothing Length" begin
        # The particle spacing in the shifting velocity is `h_a / smoothing_length_factor`,
        # the same as in `Wdx`, and not computed from the mass.
        # The masses are not consistent with the smoothing lengths on purpose.
        coordinates = [0.0 0.07
                       0.0 0.02]
        mass = [2.5, 1.5]
        rho_a, rho_b = 1010.0, 990.0
        pair = InitialCondition(; coordinates, mass, density=[rho_a, rho_b],
                                particle_spacing)
        pos_diff = SVector(-0.07, -0.02)
        distance = norm(pos_diff)
        h_a, h_b = 0.05, 0.065
        shifting = ParticleShiftingTechnique(v_max_factor=0.5)
        factor = refinement.smoothing_length_factor

        system = WeaklyCompressibleSPHSystem(pair; smoothing_kernel, smoothing_length,
                                             state_equation,
                                             density_calculator=ContinuityDensity(),
                                             shifting_technique=shifting,
                                             particle_refinement=refinement)
        semi = Semidiscretization(system; neighborhood_search,
                                  parallelization_backend=SerialBackend())
        ode = semidiscretize(semi, (0.0, 0.1))
        v_ode, u_ode = ode.u0.x
        semi = ode.p.semi
        system = semi.systems[1]
        TrixiParticles.set_particle_smoothing_length!(system, 1, h_a)
        TrixiParticles.set_particle_smoothing_length!(system, 2, h_b)
        v = TrixiParticles.wrap_v(v_ode, system, semi)
        u = TrixiParticles.wrap_u(u_ode, system, semi)
        TrixiParticles.set_particle_velocity!(v, system, 1, [1.0, 0.0])

        TrixiParticles.update_shifting_inner!(system, shifting, v, u, v_ode, u_ode, semi)
        delta_v = TrixiParticles.extract_svector_flat(system.cache.delta_v, Val(2), 1)

        h_ab = (h_a + h_b) / 2
        W = TrixiParticles.kernel(smoothing_kernel, distance, h_ab)
        Wdx = TrixiParticles.kernel(smoothing_kernel, h_ab / factor, h_ab)
        grad_kernel = TrixiParticles.kernel_grad(smoothing_kernel, pos_diff, distance, h_ab)
        v_max = TrixiParticles.v_max(shifting, v, system)
        dx_a = h_a / factor
        expected = -v_max * (2 * h_a)^2 / (2 * dx_a) * (1 + (W / Wdx)^4 * 2 / 10) *
                   mass[2] / (rho_a + rho_b) * grad_kernel

        @test !iszero(expected)
        @test isapprox(delta_v, expected, rtol=1e-12)
    end

    @testset verbose=true "`Float32`" begin
        # The shifting stays in `Float32` and agrees with `Float64`
        fluid = perturbed_fluid([0.2, -0.1] * particle_spacing)
        fluid32 = InitialCondition(; coordinates=Float32.(fluid.coordinates),
                                   mass=Float32.(fluid.mass),
                                   density=Float32.(fluid.density),
                                   particle_spacing=Float32(particle_spacing))

        function shifted(fluid, ELTYPE)
            system = WeaklyCompressibleSPHSystem(fluid; smoothing_kernel,
                                                 smoothing_length=ELTYPE(smoothing_length),
                                                 state_equation,
                                                 density_calculator=ContinuityDensity(),
                                                 particle_refinement=refinement,
                                                 buffer_size=4)
            semi = Semidiscretization(system; neighborhood_search,
                                      parallelization_backend=SerialBackend())
            ode = semidiscretize(semi, (0.0, 0.1))
            v_ode, u_ode = ode.u0.x
            semi = ode.p.semi
            system = semi.systems[1]

            TrixiParticles.shift_particles!(semi, v_ode, u_ode)
            u = TrixiParticles.wrap_u(u_ode, system, semi)

            return system, copy(u[:, center])
        end

        system32, position32 = shifted(fluid32, Float32)
        _, position64 = shifted(fluid, Float64)

        @test eltype(position32) == Float32
        @test eltype(TrixiParticles.smoothing_length(system32)) == Float32
        @test eltype(system32.cache.total_shift) == Float32
        @test isapprox(position32, position64, rtol=1e-4)
    end

    @testset verbose=true "Momentum Equation Term (Eq. 12 and 13)" begin
        coordinates = [0.0 0.07
                       0.0 0.02]
        mass = [2.5, 1.5]
        rho_a, rho_b = 1010.0, 990.0
        pair = InitialCondition(; coordinates, mass, density=[rho_a, rho_b],
                                particle_spacing)
        pos_diff = SVector(-0.07, -0.02)
        distance = norm(pos_diff)
        v_a, v_b = SVector(1.0, -0.5), SVector(0.3, 0.8)
        delta_v_a, delta_v_b = SVector(0.02, 0.01), SVector(-0.03, 0.04)
        m_a, m_b = mass
        term = TrixiParticles.MomentumEquationTermSun2019()

        function shifting_dv(system, h_a, h_b)
            TrixiParticles.set_particle_smoothing_length!(system, 1, h_a)
            TrixiParticles.set_particle_smoothing_length!(system, 2, h_b)
            system.cache.delta_v .= [delta_v_a; delta_v_b]

            grad_kernel = TrixiParticles.symmetric_kernel_grad(system, system, pos_diff,
                                                               distance, 1, 2)

            return TrixiParticles.add_dv_shifting(zero(v_a), term, system, system,
                                                  nothing, nothing, 1, 2, m_a, m_b,
                                                  rho_a, rho_b, v_a, v_b, pos_diff,
                                                  distance, grad_kernel, nothing)
        end

        function expected(h_a, h_b, beta_a, beta_b)
            grad_a = TrixiParticles.kernel_grad(smoothing_kernel, pos_diff, distance, h_a)
            grad_b = TrixiParticles.kernel_grad(smoothing_kernel, pos_diff, distance, h_b)
            A_a = v_a * delta_v_a' / (rho_a * beta_a)
            A_b = v_b * delta_v_b' / (rho_b * beta_b)

            return m_b * (A_a * grad_a + A_b * grad_b) +
                   m_b / (rho_b * beta_a) * v_a * dot(delta_v_a - delta_v_b, grad_a)
        end

        shifting_technique = ParticleShiftingTechnique()

        @testset "WCSPH" begin
            system = WeaklyCompressibleSPHSystem(pair; smoothing_kernel, smoothing_length,
                                                 state_equation,
                                                 density_calculator=ContinuityDensity(),
                                                 shifting_technique,
                                                 particle_refinement=refinement)
            h_a, h_b = 0.05, 0.065
            dv = shifting_dv(system, h_a, h_b)

            @test !iszero(dv)
            @test isapprox(dv, expected(h_a, h_b, 1, 1), rtol=1e-12)
        end

        @testset "EDAC" begin
            system = EntropicallyDampedSPHSystem(pair; smoothing_kernel, smoothing_length,
                                                 sound_speed,
                                                 density_calculator=ContinuityDensity(),
                                                 shifting_technique,
                                                 particle_refinement=refinement)
            beta_a, beta_b = 1.1, 0.9
            system.cache.beta .= [beta_a, beta_b]
            h_a, h_b = 0.05, 0.065
            dv = shifting_dv(system, h_a, h_b)

            @test isapprox(dv, expected(h_a, h_b, beta_a, beta_b), rtol=1e-12)
        end

        @testset "Uniform Smoothing Length Matches Constant Smoothing Length" begin
            # Equal densities, so that both formulations agree
            pair_ = InitialCondition(; coordinates, mass, density=1000.0, particle_spacing)
            rho = 1000.0

            function dv(particle_refinement)
                system = WeaklyCompressibleSPHSystem(pair_; smoothing_kernel,
                                                     smoothing_length, state_equation,
                                                     density_calculator=ContinuityDensity(),
                                                     shifting_technique,
                                                     particle_refinement)
                system.cache.delta_v .= [delta_v_a; delta_v_b]
                grad_kernel = TrixiParticles.kernel_grad(smoothing_kernel, pos_diff,
                                                         distance, smoothing_length)

                return TrixiParticles.add_dv_shifting(zero(v_a), term, system, system,
                                                      nothing, nothing, 1, 2, m_a, m_b,
                                                      rho, rho, v_a, v_b, pos_diff,
                                                      distance, grad_kernel, nothing)
            end

            dv_constant = dv(nothing)

            @test !iszero(dv_constant)
            @test isapprox(dv(refinement), dv_constant, rtol=1e-12)
        end
    end
end
