@trixi_testset "Manufactured SPH operators" begin
    using OrdinaryDiffEqLowStorageRK: RDPK3SpFSAL49

    TP = TrixiParticles

    # Uniform density and zero pressure isolate viscosity in the momentum rows.
    # With no shifting or diffusion the last row is the physical density rate.
    function periodic_problem(n, solver; gradient_correction=GradientCorrection(),
                              perturb=false, h_over_dx=1.6, nu=0.01)
        dx = 1 / n
        patch = RectangularShape(dx, (n, n), (0.0, 0.0); density=1.0)
        if perturb
            rng = Random.Xoshiro(1234)
            patch.coordinates .+= (rand(rng, 2, n^2) .- 0.5) .* (0.2dx)
        end
        common = (; smoothing_kernel=WendlandC6Kernel{2}(), smoothing_length=h_over_dx * dx,
                  density_calculator=ContinuityDensity(), gradient_correction,
                  viscosity=ViscosityAdami(; nu))
        if solver === :edac
            fluid = EntropicallyDampedSPHSystem(patch; sound_speed=10.0, alpha=0.0,
                                                common...)
        else
            eos = StateEquationCole(; sound_speed=10.0, reference_density=1.0, exponent=1)
            fluid = WeaklyCompressibleSPHSystem(patch; state_equation=eos, common...)
        end
        box = PeriodicBox(min_corner=(0.0, 0.0), max_corner=(1.0, 1.0))
        search = GridNeighborhoodSearch{2}(periodic_box=box)
        semi = Semidiscretization(fluid; neighborhood_search=search,
                                  parallelization_backend=SerialBackend())
        return semidiscretize(semi, (0.0, 0.1); reset_threads=false)
    end

    function rates(ode, velocity)
        semi = ode.p.semi
        fluid = only(s for s in semi.systems if s isa TP.AbstractFluidSystem)
        v, u = ode.u0.x
        dv = zero(v)
        GC.@preserve v dv begin
            vf = TP.wrap_v(v, fluid, semi)
            for (i, x) in enumerate(eachcol(fluid.initial_condition.coordinates))
                vf[1:ndims(fluid), i] .= velocity(x)
            end
            TP.kick!(dv, v, u, ode.p, 0.0)
            df = TP.wrap_v(dv, fluid, semi)
            return Array(df)
        end
    end

    compression(x) = SVector(sinpi(2x[1]), 0.5sinpi(2x[2]))
    density_rate(x) = -2pi * (cospi(2x[1]) + 0.5cospi(2x[2]))
    vortex(x) = SVector(sinpi(2x[1]) * cospi(2x[2]), -cospi(2x[1]) * sinpi(2x[2]))

    @testset "Periodic refinement ($solver)" for solver in (:wcsph, :edac)
        errors = map((16, 32, 64)) do n
            ode = periodic_problem(n, solver)
            x = eachcol(only(ode.p.semi.systems).initial_condition.coordinates)
            dv = rates(ode, compression)
            exact = density_rate.(x)
            if solver === :edac
                # The acoustic pressure rate is c² times the density rate.
                @test dv[3, :] ≈ 100 .* dv[end, :]
            end
            flow = rates(ode, vortex)
            @test maximum(abs, flow[end, :]) < 1e-12
            viscous = (-8pi^2 * 0.01) .* reduce(hcat, vortex.(x))
            return (norm(dv[end, :] - exact) / norm(exact),
                    norm(flow[1:2, :] - viscous) / norm(viscous))
        end
        for i in 1:2, j in 1:2
            @test 1.9 < log2(errors[j][i] / errors[j + 1][i]) < 2.1
        end
    end

    @testset "Affine reproduction on perturbed particles" begin
        affine(x) = SVector(x[1] + 0.3x[2], 0.2x[1] + 0.5x[2])
        for correction in (GradientCorrection(), MixedKernelGradientCorrection())
            ode = periodic_problem(16, :edac; gradient_correction=correction, perturb=true)
            fluid = only(ode.p.semi.systems)
            # An affine field is not periodic. Exclude stencils crossing the seam.
            radius = TP.compact_support(fluid, fluid)
            interior = [all(z -> radius < z < 1 - radius, x)
                        for x in eachcol(fluid.initial_condition.coordinates)]
            @test any(interior)
            @test all(iszero, rates(ode, _ -> SVector(1.0, 0.0)))
            @test maximum(abs, rates(ode, affine)[end, interior] .+ 1.5) < 1e-12
        end
    end

    function channel_problem(fluid, slip; wall_viscosity=nothing, extra_layers=0,
                             reverse_order=false)
        dx = fluid.initial_condition.particle_spacing
        radius = TP.compact_support(fluid, fluid)
        layers = ceil(Int, radius / dx) + extra_layers
        tank = RectangularTank(dx, (1.0, 1.0), (1.0, 1.0), 1.0;
                               faces=(false, false, true, true), n_layers=layers)
        model = BoundaryModelDummyParticles(tank.boundary; fluid_system=fluid,
                                            gradient_correction=nothing,
                                            viscosity=wall_viscosity)
        wall = WallBoundarySystem(tank.boundary, model; free_slip=slip)
        pad = layers * dx + radius
        box = PeriodicBox(min_corner=(0.0, -pad), max_corner=(1.0, 1 + pad))
        search = GridNeighborhoodSearch{2}(periodic_box=box)
        systems = reverse_order ? (wall, fluid) : (fluid, wall)
        semi = Semidiscretization(systems...; neighborhood_search=search,
                                  parallelization_backend=SerialBackend())
        return semidiscretize(semi, (0.0, 0.1); reset_threads=false)
    end

    @testset "Planar free-slip viscosity" begin
        slip = PlanarFreeSlip(axis=2, lower=0, upper=1)
        shear(x) = SVector(cospi(2x[2]), 0.0)
        for solver in (:wcsph, :edac), n in (16, 32)
            periodic = periodic_problem(n, solver)
            fluid = only(periodic.p.semi.systems)
            channel = channel_problem(fluid, slip)
            baseline = channel_problem(fluid, nothing)
            for field in (vortex, shear)
                # Both fields have an even tangential and odd normal extension.
                # Check both walls, including targets within range of their own image.
                reference = rates(periodic, field)
                wall = rates(channel, field)
                @test wall[1:2, :] ≈ reference[1:2, :] atol=1e-11
                @test wall[3:end, :] == rates(baseline, field)[3:end, :]
            end
            @test all(iszero, rates(channel, _ -> SVector(1.0, 0.0))[1:2, :])
            if n == 16
                @test count_rhs_allocations((; t=(0.0,), u=(channel.u0,), prob=channel)) ==
                      0
            end
        end
        fluid = only(periodic_problem(16, :edac).p.semi.systems)
        @test_throws ArgumentError PlanarFreeSlip(axis=0, lower=0.0, upper=1.0)
        @test_throws ArgumentError PlanarFreeSlip(axis=2, lower=1.0, upper=1.0)
        @test_throws ArgumentError channel_problem(fluid,
                                                   PlanarFreeSlip(axis=1, lower=0, upper=1))
        @test_throws ArgumentError channel_problem(fluid, slip;
                                                   wall_viscosity=ViscosityAdami(nu=0.01))
    end

    @testset "Stage-local dummy masses for summation density" begin
        slip = PlanarFreeSlip(axis=2, lower=0, upper=1, dynamic_mass=true,
                              reflect_viscosity=false)
        for solver in (:wcsph, :edac)
            @test_throws ArgumentError channel_problem(only(periodic_problem(16, solver).p.semi.systems),
                                                       slip)
        end

        # A smooth density wave parallel to the channel must not generate a
        # normal pressure force. Fixed rest-density dummies break this symmetry.
        dx = 1 / 32
        ic = RectangularShape(dx, (32, 32), (0.0, 0.0);
                              density=x -> 1 + 0.005cospi(2x[1]))
        eos = StateEquationCole(; sound_speed=10.0, reference_density=1.0, exponent=1)
        fluid = WeaklyCompressibleSPHSystem(ic; state_equation=eos,
                                            smoothing_kernel=WendlandC6Kernel{2}(),
                                            smoothing_length=2.5dx,
                                            density_calculator=SummationDensity(),
                                            density_correction=ShepardKernelCorrection())
        rest(x) = SVector(0.0, 0.0)
        fixed = rates(channel_problem(fluid, nothing), rest)
        ode = channel_problem(fluid, slip; extra_layers=1)
        wall = last(ode.p.semi.systems)
        mass = wall.boundary_model.hydrodynamic_mass
        initial = copy(wall.initial_condition.mass)
        reference = rates(ode, rest)
        @test norm(reference[2, :]) < norm(fixed[2, :]) / 5
        @test mass !== wall.initial_condition.mass
        @test mass != initial
        outside = [min(abs(y), abs(1 - y)) > 5dx for y in wall.coordinates[2, :]]
        @test any(outside)
        @test mass[outside] == initial[outside]

        # Reject a displaced trial state, then poison the previous predictor values.
        u = ode.u0.x[2]
        original_u = copy(u)
        original_mass = copy(mass)
        GC.@preserve u begin
            coords = TP.wrap_u(u, fluid, ode.p.semi)
            coords[2, :] .+= 0.05dx
        end
        rates(ode, rest)
        @test mass != original_mass
        copyto!(u, original_u)
        fill!(mass, NaN)
        @test rates(ode, rest) == reference
        @test mass == original_mass
        @test wall.initial_condition.mass == initial
        @test count_rhs_allocations((; t=(0.0,), u=(ode.u0,), prob=ode)) == 0
    end

    planes(; kwargs...) = PlanarFreeSlip(; axis=2, lower=0, upper=1, kwargs...)

    @testset "Reflected compression follows the periodic reference" begin
        for solver in (:wcsph, :edac)
            errors = map((16, 32, 64)) do n
                periodic = periodic_problem(n, solver)
                fluid = only(periodic.p.semi.systems)
                slip = planes(reflect_continuity=true, reflect_edac=solver === :edac)
                ode = channel_problem(fluid, slip)
                ref = rates(periodic, compression)
                rhs = rates(ode, compression)
                @test rhs[end, :] ≈ ref[end, :] atol=1e-11
                @test maximum(abs, rates(ode, vortex)[end, :]) < 1e-12
                if solver === :edac
                    @test rhs[3, :] ≈ 100 .* rhs[end, :]
                end
                if n == 16
                    reversed = channel_problem(fluid, slip; reverse_order=true)
                    @test rates(reversed, compression) ≈ rhs atol=1e-11
                    @test count_rhs_allocations((; t=(0.0,), u=(ode.u0,), prob=ode)) == 0
                end
                x = eachcol(fluid.initial_condition.coordinates)
                radius = TP.compact_support(fluid, fluid)
                wall = [min(z[2], 1 - z[2]) < radius for z in x]
                exact = density_rate.(x)[wall]
                return norm(rhs[end, wall] - exact) / norm(exact)
            end
            @test all(1.9 .< log2.(errors[1:2] ./ errors[2:3]) .< 2.1)
        end
    end

    @testset "Continuity and EDAC pressure are independent switches" begin
        fluid = only(periodic_problem(16, :edac).p.semi.systems)
        original = rates(channel_problem(fluid, planes()), compression)
        density = rates(channel_problem(fluid, planes(reflect_continuity=true)),
                        compression)
        pressure = rates(channel_problem(fluid, planes(reflect_edac=true)), compression)
        both = rates(channel_problem(fluid,
                                     planes(reflect_continuity=true, reflect_edac=true)),
                     compression)
        @test norm(both[end, :] - original[end, :]) > 1
        @test density[1:3, :] ≈ original[1:3, :]
        @test pressure[1:2, :] ≈ original[1:2, :]
        @test pressure[end, :] ≈ original[end, :]
        @test both[3, :] ≈ pressure[3, :]
        @test both[end, :] ≈ density[end, :]
        @test both[1:2, :] ≈ original[1:2, :]
        wc = only(periodic_problem(16, :wcsph).p.semi.systems)
        @test_throws ArgumentError channel_problem(wc, planes(reflect_edac=true))
    end

    @testset "Reflected moments use current geometry and volume" begin
        for correction in (GradientCorrection(), MixedKernelGradientCorrection())
            fluid = only(periodic_problem(16, :edac; gradient_correction=correction,
                                          perturb=true).p.semi.systems)
            ode = channel_problem(fluid, planes(reflect_continuity=true, reflect_edac=true))
            v, u = ode.u0.x
            GC.@preserve v begin
                density = TP.current_density(TP.wrap_v(v, fluid, ode.p.semi), fluid)
                density .+= 0.1 .* sin.(eachindex(density))
            end
            @test iszero(rates(ode, _ -> SVector(1.0, 0.0))[3:end, :])
            # Use an affine test compatible with one plane at a time, away from
            # the non-periodic tangential seam.
            for plane in (0.0, 1.0)
                radius = TP.compact_support(fluid, fluid)
                band = [radius < x[1] < 1 - radius && abs(x[2] - plane) < radius
                        for x in eachcol(fluid.initial_condition.coordinates)]
                rhs = rates(ode, x -> SVector(1 + x[1], 0.5 * (x[2] - plane)))
                GC.@preserve v begin
                    density = TP.current_density(TP.wrap_v(v, fluid, ode.p.semi), fluid)
                    @test any(band)
                    @test maximum(abs, rhs[end, band] ./ density[band] .+ 1.5) < 1e-12
                end
                @test rhs[3, :] ≈ 100 .* rhs[end, :]
            end
            reference = rates(ode, compression)
            saved = copy(u)
            GC.@preserve u begin
                TP.wrap_u(u, fluid, ode.p.semi)[2, :] .+= 0.001
            end
            @test !isapprox(rates(ode, compression), reference)
            copyto!(u, saved)
            @test rates(ode, compression) == reference
            @test count_rhs_allocations((; t=(0.0,), u=(ode.u0,), prob=ode)) == 0
        end
    end

    @testset "EDAC retains pressure diffusion with reflected compression" begin
        dx = 1 / 16
        ic = RectangularShape(dx, (16, 16), (0.0, 0.0); density=1.0,
                              pressure=x -> 0.25cospi(x[2]))
        for density_calculator in (ContinuityDensity(), SummationDensity())
            fluid = EntropicallyDampedSPHSystem(ic; sound_speed=10.0, alpha=0.5,
                                                smoothing_kernel=WendlandC6Kernel{2}(),
                                                smoothing_length=2dx, density_calculator,
                                                gradient_correction=GradientCorrection())
            slip = planes(reflect_continuity=density_calculator isa ContinuityDensity,
                          reflect_edac=true)
            if density_calculator isa SummationDensity
                @test_throws ArgumentError channel_problem(fluid,
                                                           planes(reflect_continuity=true))
            end
            original = channel_problem(fluid, planes())
            reflected = channel_problem(fluid, slip)
            rest(x) = SVector(0.0, 0.0)
            baseline = rates(original, rest)
            @test norm(baseline[3, :]) > 1e-3
            @test rates(reflected, rest) ≈ baseline atol=1e-12
            changed = rates(reflected, compression)
            before = rates(original, compression)
            @test changed[1:2, :] ≈ before[1:2, :] atol=1e-12
            @test !isapprox(changed[3, :], before[3, :])
        end
    end

    @testset "Reflected compression retains Sun pressure transport" begin
        dx = 1 / 16
        ic = RectangularShape(dx, (16, 16), (0.0, 0.0); density=1.0,
                              pressure=x -> cospi(2x[2]))
        ic.coordinates .+= 0.2dx .* (rand(Random.Xoshiro(5678), 2, 16^2) .- 0.5)
        fluid = EntropicallyDampedSPHSystem(ic; sound_speed=10.0, alpha=0.0,
                                            smoothing_kernel=WendlandC6Kernel{2}(),
                                            smoothing_length=2dx,
                                            density_calculator=ContinuityDensity(),
                                            gradient_correction=GradientCorrection(),
                                            shifting_technique=ConsistentShiftingSun2019())
        function shift_case(reflect)
            slip = planes(reflect_continuity=reflect, reflect_edac=reflect)
            ode = channel_problem(fluid, slip)
            ode.p.semi.update_callback_used[] = true
            dv = rates(ode, _ -> SVector(0.0, 0.0))
            return dv, copy(fluid.cache.delta_v)
        end
        # A nonuniform pressure field has transport along shifted trajectories
        # even when physical velocity, compression, and diffusion vanish.
        original, shift = shift_case(false)
        reflected, reflected_shift = shift_case(true)
        @test norm(original[3, :]) > 1e-4
        @test original ≈ reflected atol=1e-11
        @test shift ≈ reflected_shift
    end

    function oriented_channel(n, dim, solver, kind)
        dx = 1 / n
        ratio = dim == 2 ? 2.5 : 1.6
        h = ratio * dx
        period = dim == 2 ? 3.0 : 4.0
        size = dim == 2 ? (period, 1.0) : (1.0, 1.0, period)
        faces = dim == 2 ? (false, false, true, true) :
                (false, false, true, true, false, false)
        layers = ceil(Int, 2ratio)
        tank = RectangularTank(dx, size, size, 1.0; faces, n_layers=layers)
        c = inv(sqrt(2.0))
        Q = if kind === :rotated
            dim == 2 ? TP.SMatrix{2, 2}(c, c, -c, c) :
            TP.SMatrix{3, 3}(1.0, 0.0, 0.0, 0.0, c, c, 0.0, -c, c)
        else
            one(TP.SMatrix{dim, dim, Float64})
        end
        p(x) = sum(cospi(4z) for z in (Q' * x)[1:2]) / 4
        ic = InitialCondition(; coordinates=Q * tank.fluid.coordinates, pressure=p,
                              density=x -> solver === :edac ? 1.0 : 1 + p(x)/100,
                              particle_spacing=dx)
        common = (; smoothing_kernel=WendlandC6Kernel{dim}(), smoothing_length=h,
                  density_calculator=ContinuityDensity(),
                  gradient_correction=GradientCorrection(),
                  viscosity=ViscosityAdami(nu=0.01))
        f = if solver === :edac
            EntropicallyDampedSPHSystem(ic; sound_speed=10.0, alpha=0.0, common...)
        else
            eos = StateEquationCole(; sound_speed=10.0, reference_density=1.0, exponent=1)
            WeaklyCompressibleSPHSystem(ic; state_equation=eos, common...)
        end
        boundary = InitialCondition(; coordinates=Q * tank.boundary.coordinates,
                                    density=1.0,
                                    particle_spacing=dx)
        model = BoundaryModelDummyParticles(boundary; fluid_system=f,
                                            gradient_correction=nothing)
        opts = (; reflect_continuity=true, reflect_edac=solver === :edac)
        slip = kind === :planar ? PlanarFreeSlip(; axis=2, lower=0, upper=1, opts...) :
               FreeSlip(ParallelPlanes(Q[:, 2], 0, 1); opts...)
        wall = WallBoundarySystem(boundary, model; free_slip=slip)
        pad = layers * dx + 2h
        if kind === :rotated
            # The combined Cartesian translation is tangent to the channel.
            # The other periodic copies are separated by a normal gap > pad.
            @assert period / 2 > 1 + pad
            side = period * c
            box = PeriodicBox(min_corner=ntuple(_ -> 0.0, dim),
                              max_corner=dim == 2 ? (side, side) : (1.0, side, side))
        else
            box = PeriodicBox(min_corner=dim == 2 ? (0.0, -pad) : (0.0, -pad, 0.0),
                              max_corner=dim == 2 ? (period, 1 + pad) :
                                         (1.0, 1 + pad, period))
        end
        semi = Semidiscretization(f, wall;
                                  neighborhood_search=GridNeighborhoodSearch{dim}(periodic_box=box),
                                  parallelization_backend=SerialBackend())
        ode = semidiscretize(semi, (0.0, 0.1); reset_threads=false)
        function field(x)
            y = Q' * x
            flow = vortex(y) + 0.2compression(y)
            return Q * (dim == 2 ? flow : SVector(flow[1], flow[2], 0.0))
        end
        return Q, rates(ode, field)
    end

    @testset "Rotating a stationary channel rotates its RHS" begin
        @test_throws ArgumentError ParallelPlanes((0.0, 0.0), 0, 1)
        @test_throws ArgumentError ParallelPlanes((1.0, 0.0), 1, 0)
        for (solver, dim, n) in ((:edac, 2, 32), (:wcsph, 2, 32), (:edac, 3, 12))
            _, reference = oriented_channel(n, dim, solver, :planar)
            _, aligned = oriented_channel(n, dim, solver, :aligned)
            Q, rotated = oriented_channel(n, dim, solver, :rotated)
            @test aligned ≈ reference atol=1e-10
            @test Q' * rotated[1:dim, :] ≈ reference[1:dim, :] atol=1e-10
            @test rotated[(dim + 1):end, :] ≈ reference[(dim + 1):end, :] atol=1e-10
        end
    end

    @testset "Planar no-slip drag and decay" begin
        g = ParallelPlanes((0.0, 1.0), 0, 1)
        profile(x) = SVector(sinpi(x[2]), 0.0)
        nu, c, t_end = 0.1, 10.0, 0.25
        for solver in (:edac, :wcsph)
            errors = map((16, 32, 64)) do n
                fluid = only(periodic_problem(n, solver; h_over_dx=2.5, nu).p.semi.systems)
                slip = NoSlip(g; reflect_continuity=true, reflect_edac=solver === :edac)
                setup = channel_problem(fluid, slip)
                rhs = rates(setup, profile)
                initial_drag = -sum(fluid.mass .* rhs[1, :]) / (2nu * pi)
                @test 0.98 < initial_drag < 1.01
                @test maximum(abs, rhs[2, :]) < 1e-12
                # Extend the channel's already initialized particle state to
                # the common analytical comparison time.
                ode = remake(setup; tspan=(0.0, t_end))
                h = TP.initial_smoothing_length(fluid)
                cap = min(h / (4(c + 1)), h^2 / (8nu))
                sol = solve(ode, RDPK3SpFSAL49(); dtmax=cap, abstol=1e-9, reltol=1e-6,
                            save_everystep=false, callback=UpdateCallback())
                @test TP.SciMLBase.successful_retcode(sol)
                @test last(sol.t) ≈ t_end
                v, u = last(sol.u).x
                return GC.@preserve v u begin
                    vf = TP.wrap_v(v, fluid, ode.p.semi)
                    y = TP.wrap_u(u, fluid, ode.p.semi)[2, :]
                    ref = exp(-nu * pi^2 * t_end) .* sinpi.(y)
                    norm(vf[1, :] - ref) / norm(ref)
                end
            end
            @test all(1.7 .< log2.(errors[1:2] ./ errors[2:3]) .< 2.3)
        end
        fluid = only(periodic_problem(16, :edac).p.semi.systems)
        no_drag = rates(channel_problem(fluid, nothing), profile)
        @test abs(sum(fluid.mass .* no_drag[1, :])) < 1e-12
    end

    @testset "Prescribed sliding wall uses velocity at the surface" begin
        # A linear Couette field has zero viscous acceleration, but only if
        # different wall velocities are evaluated on the correct two planes.
        g = ParallelPlanes((0.0, 1.0), 0, 1)
        fluid = only(periodic_problem(16, :edac).p.semi.systems)
        slip = NoSlip(g; wall_velocity=x -> SVector(x[2], 0.0),
                      reflect_continuity=true, reflect_edac=true)
        field(x) = SVector(x[2], 0.0)
        wall_rhs = rates(channel_problem(fluid, slip), field)
        @test maximum(abs, wall_rhs) < 1e-12
    end
end
