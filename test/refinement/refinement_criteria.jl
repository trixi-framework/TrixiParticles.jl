# Splitting is not implemented in 3D, and the setup checks the splitting pattern
# (see `check_splitting_pattern`). The 3D vorticity test does not split particles,
# so this stub only needs to pass the check.
struct TestSplittingStub3D <: TrixiParticles.AbstractSplittingPattern end
TrixiParticles.split_directions(::TestSplittingStub3D, ::Val{3}) = (SVector(1.0, 0.0, 0.0),)

@testset verbose=true "Refinement Criteria" begin
    particle_spacing = 0.1
    n_particles = 10
    width = particle_spacing * n_particles
    height = particle_spacing * n_particles
    density = 257.0

    smoothing_kernel = SchoenbergCubicSplineKernel{2}()
    smoothing_length = 1.5 * particle_spacing
    state_equation = StateEquationCole(sound_speed=10, reference_density=density,
                                       exponent=7)

    # The wall spacing is `particle_spacing / 2 = 0.05`
    tank = RectangularTank(particle_spacing, (width, height), (width, height),
                           density, n_layers=2, faces=(true, true, true, false),
                           spacing_ratio=2)
    wall_spacing = tank.boundary.particle_spacing

    boundary_model = BoundaryModelDummyParticles(tank.boundary.density,
                                                 tank.boundary.mass,
                                                 state_equation=state_equation,
                                                 AdamiPressureExtrapolation(),
                                                 smoothing_kernel, smoothing_length)
    boundary_system = WallBoundarySystem(tank.boundary, boundary_model)

    # The default update strategy does not support inactive particles
    neighborhood_search = GridNeighborhoodSearch{2}(update_strategy=SerialUpdate())

    function setup(refinement_criteria; kwargs...)
        refinement = TrixiParticles.ParticleRefinement(; spacing_ratio=1.05,
                                                       min_spacing=wall_spacing,
                                                       max_spacing=particle_spacing,
                                                       reference_density=density,
                                                       smoothing_length_factor=1.5,
                                                       refinement_criteria)

        fluid_system = WeaklyCompressibleSPHSystem(tank.fluid; smoothing_kernel,
                                                   smoothing_length, state_equation,
                                                   density_calculator=SummationDensity(),
                                                   particle_refinement=refinement,
                                                   kwargs...)

        semi = Semidiscretization(fluid_system, boundary_system; neighborhood_search)
        ode = semidiscretize(semi, (0, 0))
        v_ode, u_ode = ode.u0.x

        return fluid_system, ode.p.semi, v_ode, u_ode
    end

    # Fluid particles closer to the wall than the kernel support
    y = tank.fluid.coordinates[2, :]
    x = tank.fluid.coordinates[1, :]
    distance_to_wall = min.(x, width .- x, y)
    near_wall = distance_to_wall .< 0.5 * particle_spacing
    far_from_wall = distance_to_wall .> 3 * smoothing_length

    solution_criterion(target) = TrixiParticles.SolutionRefinementCriterion((system,
                                                                             particle,
                                                                             v,
                                                                             u) -> target)

    @testset "Default Criterion" begin
        refinement = TrixiParticles.ParticleRefinement(; spacing_ratio=1.05,
                                                       min_spacing=wall_spacing,
                                                       max_spacing=particle_spacing,
                                                       reference_density=density)

        @test refinement.refinement_criteria ==
              (TrixiParticles.SpatialRefinementCriterion(),)
    end

    @testset "Invalid Criteria" begin
        kwargs = (; spacing_ratio=1.05, min_spacing=wall_spacing,
                  max_spacing=particle_spacing, reference_density=density)

        @test_throws ArgumentError TrixiParticles.ParticleRefinement(; kwargs...,
                                                                     refinement_criteria=())
        @test_throws ArgumentError TrixiParticles.ParticleRefinement(; kwargs...,
                                                                     refinement_criteria=(1.0,))
    end

    @testset "Boundary Without Particle Spacing" begin
        # An initial condition without a spacing stores `-1`
        no_spacing = InitialCondition(; coordinates=tank.boundary.coordinates,
                                      density=density, mass=tank.boundary.mass)
        @test no_spacing.particle_spacing == -1

        bad_boundary = WallBoundarySystem(no_spacing, boundary_model)
        refinement = TrixiParticles.ParticleRefinement(; spacing_ratio=1.05,
                                                       min_spacing=wall_spacing,
                                                       max_spacing=particle_spacing,
                                                       reference_density=density,
                                                       smoothing_length_factor=1.5)
        fluid_system = WeaklyCompressibleSPHSystem(tank.fluid; smoothing_kernel,
                                                   smoothing_length, state_equation,
                                                   density_calculator=SummationDensity(),
                                                   particle_refinement=refinement)

        @test_throws ArgumentError Semidiscretization(fluid_system, bad_boundary;
                                                      neighborhood_search)
    end

    @testset "Spatial Boundary Spacing Range" begin
        # Reject wall and rigid-body spacings outside the refinement range when the
        # spatial criterion is active, and accept spacings at both range limits.
        function make_fluid(criteria)
            refinement = TrixiParticles.ParticleRefinement(; spacing_ratio=1.05,
                                                           min_spacing=wall_spacing,
                                                           max_spacing=particle_spacing,
                                                           reference_density=density,
                                                           smoothing_length_factor=1.5,
                                                           refinement_criteria=criteria)
            return WeaklyCompressibleSPHSystem(tank.fluid; smoothing_kernel,
                                                smoothing_length, state_equation,
                                                density_calculator=SummationDensity(),
                                                particle_refinement=refinement)
        end

        spatial = TrixiParticles.SpatialRefinementCriterion()
        for spacing in (wall_spacing / 2, particle_spacing * 2)
            wall_ic = InitialCondition(; coordinates=tank.boundary.coordinates,
                                       density=density, mass=tank.boundary.mass,
                                       particle_spacing=spacing)
            wall = WallBoundarySystem(wall_ic, boundary_model)
            rigid = RigidBodySystem(wall_ic; boundary_model, particle_spacing=spacing)
            @test_throws ArgumentError Semidiscretization(make_fluid(spatial), wall;
                                                          neighborhood_search)
            @test_throws ArgumentError Semidiscretization(make_fluid(spatial), rigid;
                                                          neighborhood_search)
            # The spatial rule is the reason for the range restriction.
            @test Semidiscretization(make_fluid(solution_criterion(wall_spacing)), wall;
                                     neighborhood_search) isa Semidiscretization
        end

        for spacing in (wall_spacing, particle_spacing)
            wall_ic = InitialCondition(; coordinates=tank.boundary.coordinates,
                                       density=density, mass=tank.boundary.mass,
                                       particle_spacing=spacing)
            wall = WallBoundarySystem(wall_ic, boundary_model)
            @test Semidiscretization(make_fluid(spatial), wall;
                                     neighborhood_search) isa Semidiscretization
        end
    end

    @testset "Two Walls With Different Spacings" begin
        coarse_wall = InitialCondition(; coordinates=tank.boundary.coordinates,
                                       density=density, mass=tank.boundary.mass,
                                       particle_spacing=0.07)
        coarse_system = WallBoundarySystem(coarse_wall, boundary_model)

        # The result must not depend on the order of the systems
        results = map(((coarse_system, boundary_system), (boundary_system, coarse_system))) do walls
            refinement = TrixiParticles.ParticleRefinement(; spacing_ratio=1.05,
                                                           min_spacing=wall_spacing,
                                                           max_spacing=particle_spacing,
                                                           reference_density=density,
                                                           smoothing_length_factor=1.5)
            fluid_system = WeaklyCompressibleSPHSystem(tank.fluid; smoothing_kernel,
                                                       smoothing_length, state_equation,
                                                       density_calculator=SummationDensity(),
                                                       particle_refinement=refinement)
            semi = Semidiscretization(fluid_system, walls...; neighborhood_search)
            ode = semidiscretize(semi, (0, 0))
            v_ode, u_ode = ode.u0.x
            TrixiParticles.apply_refinement_criteria!(fluid_system, v_ode, u_ode,
                                                      ode.p.semi)
            return copy(fluid_system.cache.target_spacing)
        end

        @test results[1] == results[2]
        @test all(results[1][near_wall] .== wall_spacing)
    end

    @testset "Rigid Body Boundary" begin
        # The spacing of a rigid body comes from its keyword, not from the initial
        # condition, which stores `-1` here.
        no_spacing = InitialCondition(; coordinates=tank.boundary.coordinates,
                                      density=density, mass=tank.boundary.mass)
        rigid_system = RigidBodySystem(no_spacing; boundary_model,
                                       particle_spacing=wall_spacing)

        refinement = TrixiParticles.ParticleRefinement(; spacing_ratio=1.05,
                                                       min_spacing=wall_spacing,
                                                       max_spacing=particle_spacing,
                                                       reference_density=density,
                                                       smoothing_length_factor=1.5)
        fluid_system = WeaklyCompressibleSPHSystem(tank.fluid; smoothing_kernel,
                                                   smoothing_length, state_equation,
                                                   density_calculator=SummationDensity(),
                                                   particle_refinement=refinement)
        semi = Semidiscretization(fluid_system, rigid_system; neighborhood_search)
        ode = semidiscretize(semi, (0, 0))
        v_ode, u_ode = ode.u0.x
        (; target_spacing, is_fixed) = fluid_system.cache

        TrixiParticles.apply_refinement_criteria!(fluid_system, v_ode, u_ode, ode.p.semi)

        @test all(is_fixed[near_wall])
        @test all(target_spacing[near_wall] .== wall_spacing)
        @test !any(is_fixed[far_from_wall])
    end

    @testset "Spatial Criterion" begin
        fluid_system, semi, v_ode,
        u_ode = setup(TrixiParticles.SpatialRefinementCriterion())
        (; target_spacing, is_fixed) = fluid_system.cache

        TrixiParticles.apply_refinement_criteria!(fluid_system, v_ode, u_ode, semi)

        @test all(is_fixed[near_wall])
        @test all(target_spacing[near_wall] .== wall_spacing)

        @test !any(is_fixed[far_from_wall])
        @test all(target_spacing[far_from_wall] .== particle_spacing)

        # The spacing of the previous call is overwritten near boundaries
        # and kept everywhere else.
        target_spacing .= 0.02
        TrixiParticles.apply_refinement_criteria!(fluid_system, v_ode, u_ode, semi)

        @test all(target_spacing[near_wall] .== wall_spacing)
        @test all(target_spacing[far_from_wall] .== 0.02)
    end

    @testset "Solution Criterion Finer Than Boundary" begin
        target = 0.03

        # The solution criterion is listed first, but the spatial criterion is applied first
        fluid_system, semi, v_ode,
        u_ode = setup((solution_criterion(target),
                       TrixiParticles.SpatialRefinementCriterion()))
        (; target_spacing, is_fixed) = fluid_system.cache

        TrixiParticles.apply_refinement_criteria!(fluid_system, v_ode, u_ode, semi)

        # As in the code of Haftu et al., the solution criterion does not apply to
        # particles near boundaries, so they keep the boundary spacing.
        @test all(target_spacing[near_wall] .== wall_spacing)

        # All other particles take the target spacing without being marked fixed
        @test all(is_fixed[near_wall])
        @test !any(is_fixed[far_from_wall])
        @test all(target_spacing[far_from_wall] .== target)

        # A finer spacing of the previous call is kept away from boundaries,
        # but overwritten by the boundary spacing near boundaries.
        target_spacing .= 0.02
        TrixiParticles.apply_refinement_criteria!(fluid_system, v_ode, u_ode, semi)
        @test all(target_spacing[far_from_wall] .== 0.02)
        @test all(target_spacing[near_wall] .== wall_spacing)
    end

    @testset "Solution Criterion Coarser Than Boundary" begin
        # Coarser than the wall spacing, but finer than `max_spacing`
        target = 0.08

        fluid_system, semi, v_ode,
        u_ode = setup((TrixiParticles.SpatialRefinementCriterion(),
                       solution_criterion(target)))
        (; target_spacing, is_fixed) = fluid_system.cache

        TrixiParticles.apply_refinement_criteria!(fluid_system, v_ode, u_ode, semi)

        @test all(target_spacing[near_wall] .== wall_spacing)
        @test all(target_spacing[far_from_wall] .== target)
        @test all(is_fixed[near_wall])
        @test !any(is_fixed[far_from_wall])
    end

    @testset "Solution Criterion Allows Coarsening Up To Requested Spacing" begin
        target = 0.08
        fluid_system, semi, v_ode, u_ode = setup(solution_criterion(target))
        (; target_spacing) = fluid_system.cache

        # Finer particles coarsen by `spacing_ratio` per call
        target_spacing .= 0.03
        TrixiParticles.apply_spatial_criteria!(fluid_system, v_ode, u_ode, semi)
        TrixiParticles.update_target_spacing!(fluid_system, v_ode, u_ode, semi)
        TrixiParticles.apply_solution_criteria!(fluid_system, v_ode, u_ode, semi)
        @test all(target_spacing .≈ 1.05 * 0.03)

        # Coarsening is capped at the requested upper bound (`0.08 < max_spacing`)
        target_spacing .= 0.078
        TrixiParticles.apply_spatial_criteria!(fluid_system, v_ode, u_ode, semi)
        TrixiParticles.update_target_spacing!(fluid_system, v_ode, u_ode, semi)
        TrixiParticles.apply_solution_criteria!(fluid_system, v_ode, u_ode, semi)
        @test all(target_spacing .== target)
    end

    @testset "Solution Criterion Without Spatial Criterion" begin
        target = 0.03
        fluid_system, semi, v_ode, u_ode = setup(solution_criterion(target))
        (; target_spacing, is_fixed) = fluid_system.cache

        TrixiParticles.apply_refinement_criteria!(fluid_system, v_ode, u_ode, semi)

        # Without a spatial criterion, the boundary spacing is not used
        @test !any(is_fixed)
        @test all(target_spacing .== target)
    end

    @testset "Multiple Solution Criteria" begin
        # The criterion for the particles with `x < 0.5` requests `max_spacing`,
        # so it is only active for the particles with `x >= 0.5`.
        region_criterion = TrixiParticles.SolutionRefinementCriterion((system, particle,
                                                                       v,
                                                                       u) -> u[1,
                                                                               particle] <
                                                                             0.5 ?
                                                                             particle_spacing :
                                                                             0.03)

        fluid_system, semi, v_ode,
        u_ode = setup((solution_criterion(0.08), region_criterion))
        (; target_spacing, is_fixed) = fluid_system.cache

        TrixiParticles.apply_refinement_criteria!(fluid_system, v_ode, u_ode, semi)

        # The smallest requested spacing is used
        @test !any(is_fixed)
        @test all(target_spacing[x .< 0.5] .== 0.08)
        @test all(target_spacing[x .>= 0.5] .== 0.03)
    end

    @testset "Inactive Solution Criterion" begin
        fluid_system, semi, v_ode, u_ode = setup(solution_criterion(particle_spacing))
        (; target_spacing, is_fixed) = fluid_system.cache

        TrixiParticles.apply_refinement_criteria!(fluid_system, v_ode, u_ode, semi)

        # A target spacing of `max_spacing` does not fix any particle
        @test !any(is_fixed)
        @test all(target_spacing .== particle_spacing)
    end

    @testset "Inactive Particles Are Skipped" begin
        fluid_system, semi, v_ode,
        u_ode = setup((TrixiParticles.SpatialRefinementCriterion(),
                       solution_criterion(0.03)); buffer_size=2)
        (; target_spacing, is_fixed) = fluid_system.cache
        n_fluid = nparticles(tank.fluid)
        inactive = (n_fluid + 1):(n_fluid + 2)

        TrixiParticles.apply_refinement_criteria!(fluid_system, v_ode, u_ode, semi)

        @test all(is_fixed[1:n_fluid][near_wall])
        @test !any(is_fixed[1:n_fluid][far_from_wall])
        @test !any(is_fixed[inactive])
        @test all(target_spacing[1:n_fluid][far_from_wall] .== 0.03)
        @test all(target_spacing[inactive] .== particle_spacing)
    end

    @testset verbose=true "Vorticity Criterion" begin
        n_fluid = nparticles(tank.fluid)

        # Particles whose compact support is inside of the fluid
        inner = min.(distance_to_wall, height .- y) .> 2 * smoothing_length

        # Set the velocity of the fluid particles to `velocity_function(x)`.
        # The summation density is only computed in the right-hand side, so set it here.
        function set_velocity!(fluid_system, semi, v_ode, u_ode, velocity_function)
            v = TrixiParticles.wrap_v(v_ode, fluid_system, semi)
            u = TrixiParticles.wrap_u(u_ode, fluid_system, semi)
            if hasproperty(fluid_system.cache, :density)
                fluid_system.cache.density .= density
            end

            for particle in 1:n_fluid
                x_ = TrixiParticles.current_coords(u, fluid_system, particle)
                v[1:2, particle] .= velocity_function(x_)
            end

            return fluid_system
        end

        function setup_vorticity(velocity_function, refinement_criteria; kwargs...)
            fluid_system, semi, v_ode, u_ode = setup(refinement_criteria; kwargs...)
            set_velocity!(fluid_system, semi, v_ode, u_ode, velocity_function)

            return fluid_system, semi, v_ode, u_ode
        end

        shear_rate = 2.0
        shear_flow(x) = SVector(shear_rate * x[2], 0.0)

        angular_velocity = 3.0
        rotation(x) = angular_velocity * SVector(-(x[2] - 0.5), x[1] - 0.5)

        # The z-component of the curl is `-shear_rate` for the shear flow
        # and `2 * angular_velocity` for the rotation
        @testset "Vorticity $name" for (name, velocity_function,
                                        expected) in (("Shear Flow", shear_flow,
                                         -shear_rate),
                                        ("Rotation", rotation,
                                         2 * angular_velocity))
            fluid_system, semi,
            v_ode,
            u_ode = setup_vorticity(velocity_function,
                                    VorticityRefinementCriterion(); buffer_size=2)
            (; vorticity) = fluid_system.cache

            TrixiParticles.compute_vorticity!(fluid_system, v_ode, u_ode, semi)

            @test all(isapprox.(vorticity[1:n_fluid][inner], expected, rtol=0.01))

            # Inactive particles have no vorticity
            @test iszero(vorticity[(n_fluid + 1):end])
        end

        @testset "Walls Do Not Contribute" begin
            fluid_system, semi,
            v_ode,
            u_ode = setup_vorticity(rotation, VorticityRefinementCriterion();
                                    density_calculator=ContinuityDensity())
            TrixiParticles.compute_vorticity!(fluid_system, v_ode, u_ode, semi)

            # The same fluid without the wall
            refinement = TrixiParticles.ParticleRefinement(; spacing_ratio=1.05,
                                                           min_spacing=wall_spacing,
                                                           max_spacing=particle_spacing,
                                                           reference_density=density,
                                                           smoothing_length_factor=1.5,
                                                           refinement_criteria=VorticityRefinementCriterion())
            fluid_only = WeaklyCompressibleSPHSystem(tank.fluid; smoothing_kernel,
                                                     smoothing_length, state_equation,
                                                     density_calculator=ContinuityDensity(),
                                                     particle_refinement=refinement)
            ode_fluid_only = semidiscretize(Semidiscretization(fluid_only;
                                                               neighborhood_search),
                                            (0, 0))
            semi_fluid_only = ode_fluid_only.p.semi
            fluid_only = semi_fluid_only.systems[1]
            v_ode_fluid_only, u_ode_fluid_only = ode_fluid_only.u0.x
            set_velocity!(fluid_only, semi_fluid_only, v_ode_fluid_only, u_ode_fluid_only,
                          rotation)

            TrixiParticles.compute_vorticity!(fluid_only, v_ode_fluid_only,
                                              u_ode_fluid_only, semi_fluid_only)

            @test fluid_system.cache.vorticity ≈ fluid_only.cache.vorticity
        end

        @testset "Vorticity 3D" begin
            spacing_3d = 0.1
            fluid = RectangularShape(spacing_3d, (8, 8, 8), (0.0, 0.0, 0.0); density)
            refinement_3d = TrixiParticles.ParticleRefinement(; spacing_ratio=1.05,
                                                              min_spacing=spacing_3d / 2,
                                                              max_spacing=spacing_3d,
                                                              reference_density=density,
                                                              smoothing_length_factor=1.5,
                                                              refinement_criteria=VorticityRefinementCriterion(),
                                                              splitting_pattern=TestSplittingStub3D())
            fluid_system = WeaklyCompressibleSPHSystem(fluid;
                                                       smoothing_kernel=SchoenbergCubicSplineKernel{3}(),
                                                       smoothing_length=1.5 * spacing_3d,
                                                       state_equation,
                                                       density_calculator=SummationDensity(),
                                                       particle_refinement=refinement_3d)
            ode = semidiscretize(Semidiscretization(fluid_system), (0, 0))
            semi = ode.p.semi
            fluid_system = semi.systems[1]
            v_ode, u_ode = ode.u0.x
            fluid_system.cache.density .= density

            # Rigid rotation with the angular velocity `angular_velocity_3d`,
            # whose vorticity is `2 * angular_velocity_3d`
            angular_velocity_3d = SVector(1.0, -2.0, 3.0)
            v = TrixiParticles.wrap_v(v_ode, fluid_system, semi)
            for particle in TrixiParticles.eachparticle(fluid_system)
                x_ = SVector{3}(fluid.coordinates[:, particle])
                v[:, particle] .= cross(angular_velocity_3d, x_ .- 0.4)
            end

            TrixiParticles.compute_vorticity!(fluid_system, v_ode, u_ode, semi)
            vorticity = reshape(fluid_system.cache.vorticity, 3, :)

            # Particles whose compact support is inside of the fluid
            inner_3d = vec(all(0.3 .< fluid.coordinates .< 0.5, dims=1))
            @test count(inner_3d) == 8

            # The discretization error is about 1 % in 3D
            for particle in findall(inner_3d)
                @test isapprox(vorticity[:, particle], 2 * angular_velocity_3d,
                               rtol=0.02)
            end
        end

        @testset "Smoothed Vorticity" begin
            fluid_system, semi,
            v_ode, u_ode = setup_vorticity(shear_flow, VorticityRefinementCriterion())
            (; vorticity, smoothed_vorticity) = fluid_system.cache

            # Only one particle has a (negative) vorticity
            vortex_particle = findfirst(inner)
            vorticity .= 0
            vorticity[vortex_particle] = -3.0

            TrixiParticles.smooth_vorticity!(fluid_system, u_ode, semi)

            # The particles in the compact support of the vortex particle,
            # including itself, have the vorticity magnitude of the vortex particle.
            # Skip the particles at the edge of the compact support.
            compact_support = 2 * smoothing_length
            distance = vec(sqrt.(sum(abs2,
                                     tank.fluid.coordinates .-
                                     tank.fluid.coordinates[:, vortex_particle],
                                     dims=1)))

            @test count(distance .< compact_support - 0.01) > 1
            @test all(smoothed_vorticity[distance .< compact_support - 0.01] .== 3)
            @test iszero(smoothed_vorticity[distance .> compact_support + 0.01])
        end

        @testset "Refines to Minimum Spacing" begin
            criterion = VorticityRefinementCriterion(outlet_cutoff=nothing)
            fluid_system, semi, v_ode, u_ode = setup_vorticity(shear_flow, criterion)
            (; target_spacing, is_fixed) = fluid_system.cache

            TrixiParticles.apply_refinement_criteria!(fluid_system, v_ode, u_ode, semi)

            # The minimum spacing of the refinement is the wall spacing
            @test !any(is_fixed)
            @test all(target_spacing .== wall_spacing)
        end

        @testset "Target Spacing and Spatial Criterion" begin
            criterion = VorticityRefinementCriterion(target_spacing=0.03,
                                                     outlet_cutoff=nothing)
            fluid_system, semi,
            v_ode,
            u_ode = setup_vorticity(shear_flow,
                                    (criterion,
                                     TrixiParticles.SpatialRefinementCriterion()))
            (; target_spacing, is_fixed) = fluid_system.cache

            TrixiParticles.apply_refinement_criteria!(fluid_system, v_ode, u_ode, semi)

            # Particles near walls keep the wall spacing
            @test all(is_fixed[near_wall])
            @test !any(is_fixed[far_from_wall])
            @test all(target_spacing[near_wall] .== wall_spacing)
            @test all(target_spacing[far_from_wall] .== 0.03)
        end

        @testset verbose=true "Outlet Cutoff" begin
            # The initial fluid particles are at `0.05, 0.15, ..., 0.95` in both directions,
            # so the cutoff is at 90 % of this extent along the flow direction
            cutoff = 0.05 + 0.9 * (0.95 - 0.05)

            # The flow direction does not need to be normalized
            @testset "$name" for (name, flow_direction,
                                  outlet_region) in (("Default", nothing, x .> cutoff),
                                  ("Positive x", (1.0, 0.0),
                                   x .> cutoff),
                                  ("Negative x", [-2.0, 0.0],
                                   x .< 1 - cutoff),
                                  ("Positive y", (0.0, 3.0),
                                   y .> cutoff))
                criterion = VorticityRefinementCriterion(; flow_direction)

                # The buffer particles must not affect the cutoff
                fluid_system, semi,
                v_ode, u_ode = setup_vorticity(shear_flow, criterion; buffer_size=2)
                (; target_spacing, is_fixed) = fluid_system.cache

                TrixiParticles.apply_refinement_criteria!(fluid_system, v_ode, u_ode,
                                                          semi)

                @test count(outlet_region) == 10
                @test !any(is_fixed)
                @test all(target_spacing[1:n_fluid][.!outlet_region] .== wall_spacing)
                @test all(target_spacing[1:n_fluid][outlet_region] .== particle_spacing)
            end

            @test_throws "`flow_direction` must not be zero" VorticityRefinementCriterion(flow_direction=(0.0,
                                                                                                          0.0))
        end

        @testset "Absolute Threshold" begin
            # The vorticity of 1e-3 is below the default absolute threshold of 0.01
            weak_shear_flow(x) = SVector(1e-3 * x[2], 0.0)

            @testset "$name" for (name, velocity_function, absolute_threshold,
                                  refined) in (("Default", weak_shear_flow, 0.01, false),
                                  ("Lower Threshold", weak_shear_flow, 1e-4,
                                   true),
                                  ("Fluid at Rest", x -> SVector(0.0, 0.0),
                                   0.01, false))
                criterion = VorticityRefinementCriterion(; absolute_threshold,
                                                         outlet_cutoff=nothing)
                fluid_system, semi,
                v_ode, u_ode = setup_vorticity(velocity_function, criterion)

                TrixiParticles.apply_refinement_criteria!(fluid_system, v_ode, u_ode,
                                                          semi)

                expected_spacing = refined ? wall_spacing : particle_spacing
                @test all(==(expected_spacing), fluid_system.cache.target_spacing)
            end
        end

        @testset "Relative Threshold" begin
            # The vorticity `-2y` grows with the height
            parabolic_flow(x) = SVector(x[2]^2, 0.0)
            relative_threshold = 0.5
            criterion = VorticityRefinementCriterion(; relative_threshold,
                                                     outlet_cutoff=nothing)
            fluid_system, semi, v_ode, u_ode = setup_vorticity(parabolic_flow, criterion)
            (; smoothed_vorticity, is_fixed) = fluid_system.cache

            TrixiParticles.apply_refinement_criteria!(fluid_system, v_ode, u_ode, semi)

            # Only particles above the relative threshold are refined
            threshold = relative_threshold * maximum(smoothed_vorticity)
            above = smoothed_vorticity .> threshold
            @test all(fluid_system.cache.target_spacing[above] .== wall_spacing)
            @test all(fluid_system.cache.target_spacing[.!above] .== particle_spacing)

            # The bottom of the fluid has a small vorticity, the top a large one
            @test all(fluid_system.cache.target_spacing[y .< 0.1] .== particle_spacing)
            @test all(fluid_system.cache.target_spacing[y .> 0.5] .== wall_spacing)

            # Analytical boundary lies near `y = relative_threshold * y_max`
            y_max = maximum(y)
            y_boundary = relative_threshold * y_max
            @test all(fluid_system.cache.target_spacing[y .< y_boundary - 2.5 * smoothing_length] .==
                      particle_spacing)
            @test all(fluid_system.cache.target_spacing[y .> y_boundary + 2 * smoothing_length] .==
                      wall_spacing)
        end

        @testset "Constructor Validation" begin
            @test_throws ArgumentError("`relative_threshold` must be non-negative") VorticityRefinementCriterion(relative_threshold=-0.1)
            @test_throws ArgumentError("`absolute_threshold` must be non-negative") VorticityRefinementCriterion(absolute_threshold=-0.1)
            @test_throws ArgumentError("`target_spacing` must be positive") VorticityRefinementCriterion(target_spacing=0.0)
            @test_throws ArgumentError("`outlet_cutoff` must be in `(0, 1]`") VorticityRefinementCriterion(outlet_cutoff=0.0)
            @test_throws ArgumentError("`outlet_cutoff` must be in `(0, 1]`") VorticityRefinementCriterion(outlet_cutoff=1.1)

            bad_dir_refinement = TrixiParticles.ParticleRefinement(; spacing_ratio=1.05,
                                                                   min_spacing=wall_spacing,
                                                                   max_spacing=particle_spacing,
                                                                   reference_density=density,
                                                                   smoothing_length_factor=1.5,
                                                                   refinement_criteria=VorticityRefinementCriterion(flow_direction=(1.0,
                                                                                                                                    0.0,
                                                                                                                                    0.0)))
            bad_system = WeaklyCompressibleSPHSystem(tank.fluid; smoothing_kernel,
                                                     smoothing_length, state_equation,
                                                     density_calculator=SummationDensity(),
                                                     particle_refinement=bad_dir_refinement)
            @test_throws ArgumentError Semidiscretization(bad_system; neighborhood_search)
        end

        @testset "Fluid at Rest With `absolute_threshold=0`" begin
            criterion = VorticityRefinementCriterion(absolute_threshold=0.0,
                                                     outlet_cutoff=nothing)
            fluid_system, semi, v_ode,
            u_ode = setup_vorticity(x -> SVector(0.0, 0.0), criterion)
            TrixiParticles.apply_refinement_criteria!(fluid_system, v_ode, u_ode, semi)
            @test iszero(fluid_system.cache.vorticity)
            @test all(fluid_system.cache.target_spacing .== particle_spacing)
        end

        @testset "Open Boundary and Second Fluid Contribute" begin
            criterion = VorticityRefinementCriterion(outlet_cutoff=nothing)
            fluid_system, semi_1, v_ode_1,
            u_ode_1 = setup_vorticity(shear_flow, criterion)

            # Second fluid system with matching velocity
            fluid_2_ic = RectangularShape(particle_spacing, (4, 4),
                                          (width, 0.0); density)
            fluid_2 = WeaklyCompressibleSPHSystem(fluid_2_ic; smoothing_kernel,
                                                  smoothing_length, state_equation,
                                                  density_calculator=SummationDensity())
            ref_1 = TrixiParticles.ParticleRefinement(; spacing_ratio=1.05,
                                                      min_spacing=wall_spacing,
                                                      max_spacing=particle_spacing,
                                                      reference_density=density,
                                                      smoothing_length_factor=1.5,
                                                      refinement_criteria=criterion)
            fluid_1 = WeaklyCompressibleSPHSystem(tank.fluid; smoothing_kernel,
                                                  smoothing_length, state_equation,
                                                  density_calculator=SummationDensity(),
                                                  particle_refinement=ref_1)
            ode_2 = semidiscretize(Semidiscretization(fluid_1, fluid_2;
                                                      neighborhood_search), (0, 0))
            semi_2 = ode_2.p.semi
            f1, f2 = semi_2.systems
            v_ode_2, u_ode_2 = ode_2.u0.x
            set_velocity!(f1, semi_2, v_ode_2, u_ode_2, shear_flow)
            f2.cache.density .= density
            v2 = TrixiParticles.wrap_v(v_ode_2, f2, semi_2)
            u2 = TrixiParticles.wrap_u(u_ode_2, f2, semi_2)
            for p_ in TrixiParticles.eachparticle(f2)
                v2[1:2, p_] .= shear_flow(TrixiParticles.current_coords(u2, f2, p_))
            end
            TrixiParticles.compute_vorticity!(f1, v_ode_2, u_ode_2, semi_2)

            # Right-edge particles of `fluid_1` now see `fluid_2` neighbors
            right_edge = x .> width - 1.5 * particle_spacing
            TrixiParticles.compute_vorticity!(fluid_system, v_ode_1, u_ode_1, semi_1)
            @test !isapprox(f1.cache.vorticity[1:n_fluid][right_edge],
                            fluid_system.cache.vorticity[1:n_fluid][right_edge])

            # Open boundary system contribution
            bz = BoundaryZone(; boundary_face=([0.0, 0.0], [0.0, height]),
                              face_normal=[1.0, 0.0], boundary_type=InFlow(),
                              open_boundary_layers=3, density, particle_spacing)
            ob = OpenBoundarySystem(bz; fluid_system=fluid_1, buffer_size=4,
                                    boundary_model=BoundaryModelDynamicalPressureZhang())
            ode_ob = semidiscretize(Semidiscretization(fluid_1, ob; neighborhood_search),
                                    (0, 0))
            semi_ob = ode_ob.p.semi
            f1_ob, ob_sys = semi_ob.systems
            v_ode_ob, u_ode_ob = ode_ob.u0.x
            set_velocity!(f1_ob, semi_ob, v_ode_ob, u_ode_ob, shear_flow)
            v_ob = TrixiParticles.wrap_v(v_ode_ob, ob_sys, semi_ob)
            u_ob = TrixiParticles.wrap_u(u_ode_ob, ob_sys, semi_ob)
            for p_ in TrixiParticles.each_active_particle(ob_sys)
                v_ob[1:2, p_] .= shear_flow(TrixiParticles.current_coords(u_ob, ob_sys, p_))
            end
            TrixiParticles.compute_vorticity!(f1_ob, v_ode_ob, u_ode_ob, semi_ob)
            left_edge = x .< 1.5 * particle_spacing
            @test !isapprox(f1_ob.cache.vorticity[1:n_fluid][left_edge],
                            fluid_system.cache.vorticity[1:n_fluid][left_edge])
        end

        @testset "Variable Smoothing Lengths" begin
            fluid_system, semi, v_ode,
            u_ode = setup_vorticity(shear_flow, VorticityRefinementCriterion())
            # Halve smoothing lengths on the left half
            for p_ in 1:n_fluid
                if x[p_] < width / 2
                    TrixiParticles.set_particle_smoothing_length!(fluid_system, p_,
                                                                  smoothing_length / 2)
                end
            end
            TrixiParticles.compute_vorticity!(fluid_system, v_ode, u_ode, semi)
            @test all(isfinite, fluid_system.cache.vorticity)
            @test any(!iszero, fluid_system.cache.vorticity[1:n_fluid][inner])
        end

        @testset "`refinement!` Updates All Neighborhood Searches" begin
            fluid_system, semi, v_ode,
            u_ode = setup_vorticity(shear_flow,
                                    (TrixiParticles.SpatialRefinementCriterion(),
                                     VorticityRefinementCriterion()); buffer_size=400)
            u_wall = TrixiParticles.wrap_u(u_ode, semi.systems[2], semi)
            # Move wall particles far away after NHS init, then run `refinement!`
            u_wall .+= 100.0
            TrixiParticles.refinement!(semi, v_ode, u_ode)
            # No particles should be fixed near the old wall positions
            @test all(isfinite, fluid_system.cache.vorticity)
        end

        @testset "End-to-End Callback `SummationDensity` `Float32` `KernelAbstractions.CPU()`" begin
            tank32 = RectangularTank(0.1f0, (0.6f0, 0.6f0), (0.6f0, 0.8f0), 1000.0f0;
                                     n_layers=4, spacing_ratio=2,
                                     coordinates_eltype=Float32)
            wall_spacing32 = tank32.boundary.particle_spacing
            se32 = StateEquationCole(; sound_speed=10.0f0, reference_density=1000.0f0,
                                     exponent=7)
            bm32 = BoundaryModelDummyParticles(tank32.boundary.density,
                                               tank32.boundary.mass,
                                               AdamiPressureExtrapolation(),
                                               WendlandC2Kernel{2}(),
                                               1.2f0 * wall_spacing32;
                                               state_equation=se32)
            crit32 = (TrixiParticles.SpatialRefinementCriterion(),
                      VorticityRefinementCriterion(relative_threshold=0.5,
                                                   absolute_threshold=0.01,
                                                   outlet_cutoff=0.9,
                                                   flow_direction=(1.0, 0.0)))
            ref32 = TrixiParticles.ParticleRefinement(; spacing_ratio=1.2f0,
                                                      min_spacing=wall_spacing32,
                                                      max_spacing=0.1f0,
                                                      reference_density=1000.0f0,
                                                      refinement_criteria=crit32)
            fs32 = EntropicallyDampedSPHSystem(tank32.fluid;
                                               smoothing_kernel=WendlandC2Kernel{2}(),
                                               smoothing_length=0.12f0,
                                               sound_speed=10.0f0,
                                               density_calculator=SummationDensity(),
                                               particle_refinement=ref32, buffer_size=50)
            nhs32 = GridNeighborhoodSearch{2}(;
                                              cell_list=FullGridCellList(;
                                                                         min_corner=[-0.3f0,
                                                                             -0.3f0],
                                                                         max_corner=[1.0f0,
                                                                             1.2f0],
                                                                         max_points_per_cell=100),
                                              update_strategy=ParallelUpdate())
            semi32 = Semidiscretization(fs32, WallBoundarySystem(tank32.boundary, bm32);
                                        neighborhood_search=nhs32,
                                        parallelization_backend=TrixiParticles.KernelAbstractions.CPU())
            ode32 = semidiscretize(semi32, (0.0f0, 0.001f0))
            integrator32 = init(ode32, SymplecticPositionVerlet(), dt=1.0f-4,
                                save_everystep=false,
                                callback=TrixiParticles.ParticleRefinementCallback(n_startup_rounds=2))
            fs32_run = integrator32.p.semi.systems[1]
            @test all(isfinite, fs32_run.cache.vorticity)
            @test all(isfinite, fs32_run.cache.smoothed_vorticity)
            @test all(isfinite, fs32_run.cache.density)
            @test eltype(fs32_run.cache.vorticity) == Float32
        end
    end
end
