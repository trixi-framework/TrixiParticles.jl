@testset verbose=true "EntropicallyDampedSPHSystem" begin
    @trixi_testset "Pressure derivative along a shifted trajectory" begin
        # Physical velocity is zero and affine pressure has no Laplacian. Along
        # x'=δv the exact derivative is δv⋅∇p, independent of the pressure gauge.
        for density in (SummationDensity(), ContinuityDensity()), offset in (0.0, 4.0)
            dx = 0.1
            sys = EntropicallyDampedSPHSystem(RectangularShape(dx, (2, 2), (0.0, 0.0);
                                                               density=1.0);
                                              density_calculator=density,
                                              smoothing_length=2dx,
                                              smoothing_kernel=WendlandC6Kernel{2}(),
                                              sound_speed=10.0,
                                              shifting_technique=ConsistentShiftingSun2019(),
                                              alpha=0.0)
            sys.cache.delta_v[:, 1] .= (0.3, -0.2)
            rhs = zeros(TrixiParticles.v_nvariables(sys), 4)
            # A centered two-neighbor stencil with weights ±1/(2dx) differentiates
            # this linear pressure profile exactly, independently of any SPH kernel.
            for (b, side) in ((2, -1), (3, 1))
                grad = SVector(side/(2dx), 0.0)
                TrixiParticles.pressure_evolution!(rhs, sys, sys, zero(grad), grad, 1, b,
                                                   SVector(-side*dx, 0.0), dx, 10.0, 1.0,
                                                   1.0, offset, offset + side*dx*0.5, 1.0,
                                                   1.0, sys.nu_edac)
            end
            @test rhs[3, 1] ≈ 0.3*0.5
        end
    end

    @trixi_testset "Affine fields transported by a spatially varying Sun shift" begin
        TP = TrixiParticles
        n = 16
        dx = 1 / n
        h = 2dx
        c = 10.0
        coordinates = RectangularShape(dx, (n, n), (0.0, 0.0); density=1.0).coordinates
        coordinates .+= 0.4dx .* (rand(Random.MersenneTwister(319), 2, n^2) .- 0.5)
        grad_rho = SVector(0.35, -0.27)
        grad_v = [0.6 0.2; -0.3 0.4]
        density = x -> 1 + dot(grad_rho, x)
        ic = InitialCondition(; coordinates, particle_spacing=dx, density,
                              velocity=x -> grad_v * x,
                              pressure=x -> 4 + c^2 * (density(x) - 1))
        system = EntropicallyDampedSPHSystem(ic; density_calculator=ContinuityDensity(),
                                             smoothing_kernel=WendlandC6Kernel{2}(),
                                             smoothing_length=h, sound_speed=c, alpha=0.0,
                                             shifting_technique=ConsistentShiftingSun2019(),
                                             correction=GradientCorrection(),
                                             pressure_acceleration=nothing)
        box = PeriodicBox(min_corner=[0.0, 0.0], max_corner=[1.0, 1.0])
        semi = Semidiscretization(system; parallelization_backend=SerialBackend(),
                                  neighborhood_search=GridNeighborhoodSearch{2}(periodic_box=box))
        ode = semidiscretize(semi, (0.0, 1.0); reset_threads=false)
        v, u = ode.u0.x
        dv = similar(v)
        TP.kick!(dv, v, u, ode.p, 0.0)

        # On stencils that don't cross a periodic seam, the corrected difference
        # gradient reproduces the prescribed affine fields exactly.
        interior = findall(x -> all(z -> 2h < z < 1 - 2h, x), eachcol(coordinates))
        shift = system.cache.delta_v[:, interior]
        @test maximum(shift[1, :]) - minimum(shift[1, :]) > 0.01
        GC.@preserve dv v begin
            rhs = TP.wrap_v(dv, system, semi)
            drho = TP.current_density(rhs, system)
            dp = TP.current_pressure(rhs, system)
            @test maximum(abs, dp / c^2 - drho) < 1e-12 # holds even across periodic seams
            # In addition to physical compression, each particle must advect the
            # linear density profile at its own δv⋅∇ρ, not at a neighbor's shift.
            expected = -ic.density[interior] * tr(grad_v) + shift' * grad_rho
            @test maximum(abs, drho[interior] - expected) < 1e-12

            # At constant zero pressure only the trajectory contribution to dv remains.
            fill!(TP.current_pressure(TP.wrap_v(v, system, semi), system), 0.0)
            TP.kick!(dv, v, u, ode.p, 0.0)
            acceleration = TP.current_velocity(rhs, system)[:, interior]
            @test maximum(abs, acceleration - grad_v * shift) < 1e-12
        end
    end

    @trixi_testset "Undamped pressure evolution" begin
        # For a linear EOS the undamped pressure derivative on a pair must equal
        # c² times its physical-velocity continuity contribution, even when p_a ≠ p_b.
        sys = EntropicallyDampedSPHSystem(RectangularShape(0.1, (2, 2), (0.0, 0.0);
                                                           density=1.0);
                                          smoothing_length=0.2,
                                          smoothing_kernel=WendlandC6Kernel{2}(),
                                          sound_speed=10.0, alpha=0.0)
        dv = zeros(3, 4)
        TrixiParticles.pressure_evolution!(dv, sys, sys, SVector(0.3, 0.0),
                                           SVector(-0.2, 0.0),
                                           1, 2, SVector(0.1, 0.0), 0.1, 10.0, 1.0, 2.0,
                                           3.0, 4.0, 1.5, 1.0, sys.nu_edac)
        @test dv[3, 1] ≈ 100*2*1.5*0.3*(-0.2)
    end

    @trixi_testset "Representable EDAC rates in reduced precision" begin
        for (T, density, spacing, alpha) in ((Float32, 1e20, 0.01, 0.8),
             (Float16, 1000, 0.1, 0.1))
            rho, dx, c = T(density), T(spacing), T(10)
            h = 2dx
            m = rho * dx^2
            ic = InitialCondition(; coordinates=T[0 dx; 0 0], particle_spacing=dx,
                                  density=rho, mass=m)
            system = EntropicallyDampedSPHSystem(ic; smoothing_kernel=WendlandC2Kernel{2}(),
                                                 smoothing_length=h, sound_speed=c,
                                                 alpha=T(alpha))
            g = SVector(one(T), zero(T))
            rate(v_diff, p_diff,
                 nu) = TrixiParticles.edac_pressure_rate(system, system,
                                                         v_diff, g, 1, 2,
                                                         -dx*g, dx, c, m, m,
                                                         p_diff, zero(T), rho,
                                                         rho, nu)
            @test iszero(rate(zero(g), zero(T), system.nu_edac))
            @test iszero(rate(zero(g), zero(T), zero(T)))
            # At equal density and mass the diffusion weight reduces to 2νV.
            V = Float64(m) / rho
            damping = -2 * Float64(system.nu_edac) * V * dx /
                      (Float64(dx)^2 + Float64(h)^2/100)
            @test isapprox(rate(zero(g), one(T), system.nu_edac), damping; rtol=8eps(T))
            @test rate(g, one(T), zero(T)) ≈ m * c^2
        end
    end

    @trixi_testset "EDAC pressure diffusion on a closed particle cloud" begin
        # All pairs are within support. Unequal masses distinguish mass-weighted
        # reciprocity from ordinary matrix symmetry. Zero velocity isolates diffusion.
        coords = [0.0 0.1 0.05 0.24; 0.0 0.03 0.2 0.07]
        ic = InitialCondition(; coordinates=coords, density=[1.0, 1.02, 0.98, 1.04],
                              mass=[0.009, 0.013, 0.010, 0.015])
        system = EntropicallyDampedSPHSystem(ic; smoothing_kernel=WendlandC2Kernel{2}(),
                                             smoothing_length=0.15, sound_speed=10.0,
                                             density_calculator=ContinuityDensity())
        v = vcat(ic.velocity, ic.pressure', ic.density')
        p = TrixiParticles.current_pressure(v, system)
        dv = zero(v)
        L = zeros(length(p), length(p))
        for b in eachindex(p)
            p[b] = 1
            fill!(dv, 0)
            TrixiParticles.interact!(dv, v, coords, v, coords, system, system,
                                     DummySemidiscretization())
            L[:, b] = TrixiParticles.current_pressure(dv, system)
            p[b] = 0
        end
        @test all(L[a, b] > 0 for a in axes(L, 1), b in axes(L, 2) if a != b)
        @test maximum(abs, sum(L; dims=2)) <= 16eps() * maximum(abs, L)
        M = Diagonal(ic.mass)
        @test isapprox(M * L, L' * M; rtol=16eps())
    end

    @trixi_testset "Accumulation of EDAC pressure and continuity rates" begin
        TP = TrixiParticles
        dx = 0.1
        h = 2dx
        kernel = WendlandC6Kernel{2}()
        ic = RectangularShape(dx, (4, 3), (0.0, 0.0); density=x -> 1 + x[1],
                              velocity=x -> SVector(x[2], x[1]), pressure=x -> 2sin(x[1]))
        for density in (SummationDensity(), ContinuityDensity())
            fluid = EntropicallyDampedSPHSystem(ic; smoothing_kernel=kernel,
                                                smoothing_length=h,
                                                sound_speed=10.0,
                                                density_calculator=density)
            ode = semidiscretize(Semidiscretization(fluid;
                                                    parallelization_backend=SerialBackend()),
                                 (0.0, 0.1); reset_threads=false)
            semi = ode.p.semi
            system = only(semi.systems)
            v_ode, u_ode = ode.u0.x
            TP.update_systems_and_nhs(v_ode, u_ode, semi, 0.0)
            GC.@preserve v_ode u_ode begin
                v = TP.wrap_v(v_ode, system, semi)
                u = TP.wrap_u(u_ode, system, semi)
                dv = fill(0.25, size(v)) # preserve terms already added by other interactions
                TP.interact!(dv, v, u, v, u, system, system, semi)
                for a in TP.eachparticle(system)
                    rho_a = TP.current_density(v, system, a)
                    V_a = system.mass[a] / rho_a
                    dp = drho = 0.0
                    acceleration = zero(SVector{2, Float64})
                    for b in TP.eachparticle(system)
                        d = TP.current_coords(u, system, a) -
                            TP.current_coords(u, system, b)
                        grad = TP.kernel_grad(kernel, d, norm(d), h)
                        rho_b = TP.current_density(v, system, b)
                        V_b = system.mass[b] / rho_b
                        p_pair = (rho_b * ic.pressure[a] + rho_a * ic.pressure[b]) /
                                 (rho_a + rho_b)
                        acceleration -= ((V_a^2 + V_b^2) / system.mass[a] * p_pair) * grad
                        vel = ic.velocity[:, a] - ic.velocity[:, b]
                        rate = V_b * rho_a * dot(vel, grad)
                        drho += rate
                        diffusivity = 2system.nu_edac / (inv(rho_a) + inv(rho_b))
                        dp += system.sound_speed^2 * rate +
                              (V_a^2 + V_b^2) / system.mass[a] *
                              diffusivity * (ic.pressure[a] - ic.pressure[b]) *
                              dot(grad, d) / (dot(d, d) + h^2/100)
                    end
                    @test dv[1:2, a] ≈ 0.25 .+ acceleration
                    @test dv[3, a] ≈ 0.25 + dp
                    if density isa ContinuityDensity
                        @test dv[4, a] ≈ 0.25 + drho
                    end
                end
            end
        end
    end

    # Use `@trixi_testset` to isolate the mock functions in a separate namespace
    @trixi_testset "Constructors" begin
        coordinates_ = [
            [1.0 2.0
             1.0 2.0],
            [1.0 2.0
             1.0 2.0
             1.0 2.0]
        ]

        @testset "$(i+1)D" for i in 1:2
            NDIMS = i + 1
            coordinates = coordinates_[i]
            mass = [1.25, 1.5]
            density = [990.0, 1000.0]
            smoothing_kernel = Val(:smoothing_kernel)
            TrixiParticles.ndims(::Val{:smoothing_kernel}) = i + 1
            smoothing_kernel2 = Val(:smoothing_kernel2)
            # The wrong dimension. 2 -> 3, 3 -> 2.
            TrixiParticles.ndims(::Val{:smoothing_kernel2}) = i % 2 + 2
            smoothing_length = 0.362
            sound_speed = 10.0

            initial_condition = InitialCondition(; coordinates, mass, density)

            system = EntropicallyDampedSPHSystem(initial_condition; smoothing_kernel,
                                                 smoothing_length, sound_speed)

            @test system isa EntropicallyDampedSPHSystem{NDIMS}
            @test system.initial_condition == initial_condition
            @test system.mass == mass
            @test system.smoothing_kernel == smoothing_kernel
            @test TrixiParticles.initial_smoothing_length(system) == smoothing_length
            @test system.shifting_technique isa Nothing
            @test system.viscosity === nothing
            @test system.nu_edac == (0.5 * smoothing_length * sound_speed) / 8
            @test system.acceleration == [0.0 for _ in 1:NDIMS]
            error_str1 = "`acceleration` must be of length $NDIMS for a $(NDIMS)D problem"
            @test_throws ArgumentError(error_str1) EntropicallyDampedSPHSystem(initial_condition;
                                                                               smoothing_kernel,
                                                                               smoothing_length,
                                                                               sound_speed,
                                                                               acceleration=(0.0))

            error_str2 = "smoothing kernel dimensionality must be $NDIMS for a $(NDIMS)D problem"
            @test_throws ArgumentError(error_str2) EntropicallyDampedSPHSystem(initial_condition;
                                                                               smoothing_kernel=smoothing_kernel2,
                                                                               smoothing_length,
                                                                               sound_speed)
        end
    end

    # Use `@trixi_testset` to isolate the mock functions in a separate namespace
    @trixi_testset "Constructors with Setups" begin
        setups = [
            RectangularShape(0.123, (2, 3), (-1.0, 0.1), density=1.0, pressure=1.0),
            RectangularShape(0.123, (2, 3, 2), (-1.0, 0.1, 2.1), density=1.0),
            RectangularTank(0.123, (0.369, 0.246), (0.369, 0.369), 1020.0).fluid,
            RectangularTank(0.123, (0.369, 0.246, 0.246), (0.369, 0.492, 0.492),
                            1020.0).fluid,
            SphereShape(0.52, 0.1, (-0.2, 0.123), 1.0)
        ]
        setup_names = [
            "RectangularShape 2D",
            "RectangularShape 3D",
            "RectangularTank 2D",
            "RectangularTank 3D",
            "SphereShape 2D"
        ]
        NDIMS_ = [2, 3, 2, 3, 2]

        @testset "$(setup_names[i])" for i in eachindex(setups)
            setup = setups[i]
            NDIMS = NDIMS_[i]
            smoothing_kernel = Val(:smoothing_kernel)
            TrixiParticles.ndims(::Val{:smoothing_kernel}) = NDIMS
            smoothing_length = 0.362
            sound_speed = 10.0

            system = EntropicallyDampedSPHSystem(setup; smoothing_kernel,
                                                 smoothing_length, sound_speed)

            @test system isa EntropicallyDampedSPHSystem{NDIMS}
            @test system.initial_condition == setup
            @test system.mass == setup.mass
            @test system.smoothing_kernel == smoothing_kernel
            @test TrixiParticles.initial_smoothing_length(system) == smoothing_length
            @test system.shifting_technique isa Nothing
            @test system.viscosity === nothing
            @test system.nu_edac == (0.5 * smoothing_length * sound_speed) / 8
            @test system.acceleration == [0.0 for _ in 1:NDIMS]
            @test length(system.mass) == size(setup.coordinates, 2)
        end

        # wrong dimension of acceleration
        NDIMS_ = [2, 3]
        @testset "Wrong acceleration dimension" for i in eachindex(NDIMS_)
            setup = setups[i]
            NDIMS = NDIMS_[i]
            smoothing_kernel = Val(:smoothing_kernel)
            TrixiParticles.ndims(::Val{:smoothing_kernel}) = NDIMS
            smoothing_length = 0.362
            sound_speed = 10.0

            error_str = "`acceleration` must be of length $NDIMS for a $(NDIMS)D problem"
            @test_throws ArgumentError(error_str) EntropicallyDampedSPHSystem(setup;
                                                                              smoothing_kernel,
                                                                              smoothing_length,
                                                                              sound_speed,
                                                                              acceleration=(0.0))
        end
    end

    # Use `@trixi_testset` to isolate the mock functions in a separate namespace
    @trixi_testset "show" begin
        coordinates = [1.0 2.0
                       1.0 2.0]
        mass = [1.25, 1.5]
        density = [990.0, 1000.0]
        smoothing_kernel = Val(:smoothing_kernel)
        TrixiParticles.ndims(::Val{:smoothing_kernel}) = 2
        smoothing_length = 0.362
        sound_speed = 10.0

        initial_condition = InitialCondition(; coordinates, mass, density)
        system = EntropicallyDampedSPHSystem(initial_condition; smoothing_kernel,
                                             smoothing_length, sound_speed)

        show_compact = "EntropicallyDampedSPHSystem{2}(SummationDensity(), nothing, nothing, Val{:smoothing_kernel}(), [0.0, 0.0], nothing, nothing) with 2 particles"
        @test repr(system) == show_compact
        show_box = """
        ┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
        │ EntropicallyDampedSPHSystem{2}                                                                   │
        │ ══════════════════════════════                                                                   │
        │ #particles: ………………………………………………… 2                                                                │
        │ density calculator: …………………………… SummationDensity                                                 │
        │ correction method: ……………………………… Nothing                                                          │
        │ viscosity: …………………………………………………… Nothing                                                          │
        │ ν₍EDAC₎: ………………………………………………………… ≈ 0.226                                                          │
        │ smoothing kernel: ………………………………… Val                                                              │
        │ shifting technique: …………………………… nothing                                                          │
        │ average pressure reduction: ……… no                                                               │
        │ acceleration: …………………………………………… [0.0, 0.0]                                                       │
        │ surface tension: …………………………………… nothing                                                          │
        │ surface normal method: …………………… nothing                                                          │
        └──────────────────────────────────────────────────────────────────────────────────────────────────┘"""
        @test repr("text/plain", system) == show_box
    end

    # Use `@trixi_testset` to isolate the mock functions in a separate namespace
    @trixi_testset "write_u0!" begin
        coordinates = [1.0 2.0
                       1.0 2.0]
        mass = [1.25, 1.5]
        density = [990.0, 1000.0]
        pressure = [5.0, 7.8]
        smoothing_kernel = Val(:smoothing_kernel)
        smoothing_length = 0.362
        sound_speed = 10.0

        initial_condition = InitialCondition(; coordinates, mass, density, pressure)
        system = EntropicallyDampedSPHSystem(initial_condition; smoothing_kernel,
                                             smoothing_length, sound_speed)

        u0 = zeros(TrixiParticles.u_nvariables(system),
                   TrixiParticles.n_integrated_particles(system))
        TrixiParticles.write_u0!(u0, system)

        @test u0 == coordinates
    end

    # Use `@trixi_testset` to isolate the mock functions in a separate namespace
    @trixi_testset "write_v0!" begin
        coordinates = [0.5 2.0
                       1.0 2.0]
        velocity = 2 * coordinates
        mass = [1.25, 1.5]
        density = [990.0, 1000.0]
        pressure = [5.0, 7.8]
        pressure_function(x) = 1.0 - 0.2 * ℯ^-((first(x) - 0.5)^2 / 0.001)
        smoothing_kernel = Val(:smoothing_kernel)
        smoothing_length = 0.362
        sound_speed = 10.0

        initial_condition = InitialCondition(; coordinates, velocity, mass, density,
                                             pressure)

        system = EntropicallyDampedSPHSystem(initial_condition; smoothing_kernel,
                                             smoothing_length, sound_speed)

        v0 = zeros(TrixiParticles.v_nvariables(system),
                   TrixiParticles.n_integrated_particles(system))
        TrixiParticles.write_v0!(v0, system)

        system.cache.density .= density

        @test v0 == vcat(velocity, pressure')
        @test TrixiParticles.current_velocity(v0, system) == velocity
        @test TrixiParticles.current_density(v0, system) == system.cache.density
        @test TrixiParticles.current_pressure(v0, system) == pressure

        initial_condition = InitialCondition(; coordinates, velocity, mass, density,
                                             pressure=pressure_function)

        system = EntropicallyDampedSPHSystem(initial_condition; smoothing_kernel,
                                             smoothing_length, sound_speed)

        v0 = zeros(TrixiParticles.v_nvariables(system),
                   TrixiParticles.n_integrated_particles(system))
        TrixiParticles.write_v0!(v0, system)

        @test v0 == vcat(velocity, [0.8, 1.0]')
    end

    @trixi_testset "Correction cache updates" begin
        coordinates = [0.0 0.1 0.0
                       0.0 0.0 0.1]
        velocity = zeros(2, 3)
        mass = ones(3)
        density = fill(1000.0, 3)
        pressure = zeros(3)
        initial_condition = InitialCondition(; coordinates, velocity, mass, density,
                                             pressure, particle_spacing=0.1)
        smoothing_kernel = SchoenbergCubicSplineKernel{2}()
        smoothing_length = 0.5

        corrections = (ShepardKernelCorrection(), KernelCorrection(), GradientCorrection(),
                       MixedKernelGradientCorrection())

        @testset "$(typeof(correction))" for correction in corrections
            buffer_size = correction isa ShepardKernelCorrection ? 1 : nothing
            system = EntropicallyDampedSPHSystem(initial_condition; smoothing_kernel,
                                                 smoothing_length, sound_speed=10.0,
                                                 correction, buffer_size,
                                                 pressure_acceleration=nothing)
            semi = Semidiscretization(system; neighborhood_search=nothing)

            TrixiParticles.initialize_neighborhood_searches!(semi)

            u_ode = vec(system.initial_condition.coordinates)
            v0 = zeros(TrixiParticles.v_nvariables(system),
                       TrixiParticles.n_integrated_particles(system))
            TrixiParticles.write_v0!(v0, system)
            v_ode = vec(v0)

            for cache_key in (:kernel_correction_coefficient, :dw_gamma,
                              :correction_matrix)
                hasproperty(system.cache, cache_key) || continue

                fill!(getproperty(system.cache, cache_key), NaN)
            end

            TrixiParticles.update_systems_and_nhs(v_ode, u_ode, semi, 0.0)

            if correction isa ShepardKernelCorrection
                @test iszero(system.cache.density[end])
            end

            for cache_key in (:kernel_correction_coefficient, :dw_gamma,
                              :correction_matrix)
                hasproperty(system.cache, cache_key) || continue

                @test all(isfinite, getproperty(system.cache, cache_key))
            end
        end
    end

    @trixi_testset "Average Pressure" begin
        particle_spacing = 0.1
        smoothing_kernel = SchoenbergCubicSplineKernel{2}()
        smoothing_length = 1.6particle_spacing

        fluid = rectangular_patch(particle_spacing, (3, 3), seed=1)
        wall = InitialCondition(; coordinates=zeros(2, 1), density=1000.0, particle_spacing)
        model = BoundaryModelDummyParticles(wall.density, wall.mass, PressureMirroring(),
                                            smoothing_kernel, smoothing_length)
        wall_system = WallBoundarySystem(wall, model)

        transport_velocity = [nothing, TransportVelocityAdami(background_pressure=10000.0)]
        names = ["No TVF", "TransportVelocityAdami"]
        @testset "$(names[i]), mirrored wall=$mirrored_wall" for i in
                                                                 eachindex(transport_velocity),
                                                                 mirrored_wall in
                                                                 (false, true)

            system = EntropicallyDampedSPHSystem(fluid; smoothing_kernel,
                                                 smoothing_length, sound_speed=0.0,
                                                 shifting_technique=transport_velocity[i],
                                                 average_pressure_reduction=true)
            semi = mirrored_wall ? Semidiscretization(system, wall_system) :
                   Semidiscretization(system)

            TrixiParticles.initialize_neighborhood_searches!(semi)

            u_ode = vec(fluid.coordinates)
            v_ode = vec(vcat(fluid.velocity, fluid.pressure'))

            TrixiParticles.update_average_pressure!(system,
                                                    system.average_pressure_reduction,
                                                    v_ode, u_ode, semi)

            # Each fluid particle counts all fluid particles, including itself.
            # The mirrored wall contributes one extra neighbor when present.
            n_neighbors = nparticles(system) + mirrored_wall
            @test all(==(n_neighbors), system.cache.neighbor_counter)
            # The wall contributes each fluid particle's own pressure, not its zero cache.
            expected = mirrored_wall ?
                       (sum(fluid.pressure) .+ fluid.pressure) / n_neighbors :
                       fill(-50.968532955185964, nparticles(system))
            @test system.cache.pressure_average ≈ expected
        end
    end

    @trixi_testset "restart_with! with ContinuityDensity" begin
        coordinates = [0.5 2.0
                       1.0 2.0]
        velocity = 2 * coordinates
        mass = [1.25, 1.5]
        density = [990.0, 1000.0]
        pressure = [5.0, 7.8]
        smoothing_kernel = SchoenbergCubicSplineKernel{2}()
        smoothing_length = 0.362
        sound_speed = 10.0

        initial_condition = InitialCondition(; coordinates, velocity, mass, density,
                                             pressure)
        system = EntropicallyDampedSPHSystem(initial_condition; smoothing_kernel,
                                             smoothing_length, sound_speed,
                                             density_calculator=ContinuityDensity())

        u_new = coordinates .+ 1
        velocity_new = velocity .+ 2
        pressure_new = [11.0, 13.0]
        density_new = [980.0, 970.0]
        v_new = vcat(velocity_new, pressure_new', density_new')

        TrixiParticles.restart_with!(system, v_new, u_new)

        @test system.initial_condition.coordinates == u_new
        @test system.initial_condition.velocity == velocity_new
        @test system.initial_condition.pressure == pressure_new
    end
end
