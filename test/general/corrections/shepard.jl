@testset "Shepard correction" begin
    # Recompute the correction after a full update pass.
    setup = update_correction!(correction_setup(ShepardKernelCorrection();
                                                density_calculator=SummationDensity()))
    v = TrixiParticles.wrap_v(setup.v_ode, setup.system, setup.semi)
    density = TrixiParticles.current_density(v, setup.system)

    # The corrected coefficients must be finite, and the pressure must be computed
    # from the Shepard-corrected density.
    @test all(isfinite, setup.system.cache.kernel_correction_coefficient)
    @test setup.system.pressure ≈ setup.system.state_equation.(density)

    setup_edac = update_correction!(correction_setup(ShepardKernelCorrection();
                                                     density_calculator=SummationDensity(),
                                                     edac=true))
    @test all(isfinite, setup_edac.system.cache.kernel_correction_coefficient)
    @test all(isfinite, setup_edac.system.cache.density)

    # Only nonfinite and nonpositive coefficients are invalid. In particular,
    # Float32 values below `sqrt(eps(Float32))` remain valid Shepard normalizers.
    coefficients = Float32[0, -1, NaN, Inf, 1.0f-4]
    TrixiParticles.sanitize_kernel_correction_coefficient!(coefficients, setup.system,
                                                           setup.semi)
    @test coefficients == Float32[1, 1, 1, 1, 1.0f-4]

    # Correction caches include inactive open-boundary buffer entries. Sanitizing
    # every coefficient prevents the full-array density division from producing NaNs.
    buffered = update_correction!(correction_setup(ShepardKernelCorrection();
                                                   density_calculator=SummationDensity(),
                                                   buffer_size=2,
                                                   neighborhood_search=nothing))
    @test all(isfinite, buffered.system.cache.kernel_correction_coefficient)
    @test all(isfinite, buffered.system.cache.density)
end

@testset "One-pass Shepard retains the summation bias on a stretched lattice" begin
    n = 12
    dx = 1 / n
    stretch = 1.5
    ic = RectangularShape(dx, (n, n), (0.0, 0.0); density=1.0)
    ic.coordinates[2, :] .*= stretch
    ic.mass .*= stretch # true density is still one
    box = PeriodicBox(min_corner=[0.0, 0.0], max_corner=[1.0, stretch])
    eos = StateEquationCole(sound_speed=10.0, reference_density=1.0, exponent=1)

    function density_on_lattice(correction)
        fluid = WeaklyCompressibleSPHSystem(ic; state_equation=eos,
                                            density_calculator=SummationDensity(),
                                            density_correction=correction,
                                            smoothing_kernel=WendlandC6Kernel{2}(),
                                            smoothing_length=1.25dx)
        semi = Semidiscretization(fluid; parallelization_backend=SerialBackend(),
                                  neighborhood_search=GridNeighborhoodSearch{2}(;
                                                                                periodic_box=box))
        problem = semidiscretize(semi, (0.0, 0.1); reset_threads=false)
        v, u = problem.u0.x
        TrixiParticles.kick!(similar(v), v, u, problem.p, 0.0)
        return only(problem.p.semi.systems).cache.density
    end

    raw = density_on_lattice(nothing)
    @test abs(first(raw) - 1) > 1e-3
    @test density_on_lattice(ShepardKernelCorrection()) ≈ raw atol=1e-13
end

@testset "Shepard partition of unity" begin
    # Verify that the Shepard coefficient reproduces a constant density field exactly:
    # the uncorrected kernel sum (numerator) divided by the Shepard coefficient
    # (denominator) must be the reference density everywhere.
    setup = correction_setup(nothing)
    (; system, semi, v_ode, u_ode) = setup
    v = TrixiParticles.wrap_v(v_ode, system, semi)
    u = TrixiParticles.wrap_u(u_ode, system, semi)
    coefficient = zeros(TrixiParticles.nparticles(system))
    numerator = zero(coefficient)

    TrixiParticles.compute_shepard_coeff!(system,
                                          TrixiParticles.current_coordinates(u, system),
                                          v_ode, u_ode, semi, coefficient)
    # Recompute the uncorrected kernel sum by hand for comparison.
    coordinates = TrixiParticles.current_coordinates(u, system)
    TrixiParticles.foreach_point_neighbor(system, system, coordinates, coordinates,
                                          semi) do particle, neighbor, pos_diff, distance
        numerator[particle] += TrixiParticles.hydrodynamic_mass(system, neighbor) *
                               TrixiParticles.smoothing_kernel(system, distance, particle)
    end

    @test numerator ./ coefficient ≈ fill(1000.0, length(numerator)) atol = 2e-12
    @test TrixiParticles.current_density(v, system) == fill(1000.0, length(numerator))
end

@testset "Continuity density reinitialization" begin
    # Reinitializing a continuity density with the Shepard operator must reproduce
    # a constant density field exactly.
    setup = correction_setup()
    v = TrixiParticles.wrap_v(setup.v_ode, setup.system, setup.semi)
    u = TrixiParticles.wrap_u(setup.u_ode, setup.system, setup.semi)
    TrixiParticles.reinit_density!(setup.system, v, u, setup.v_ode, setup.u_ode,
                                   setup.semi)

    @test TrixiParticles.current_density(v, setup.system) ≈ fill(1000.0, 81) atol = 2e-12
    # The pressure must be recomputed from the reinitialized density.
    @test maximum(abs, setup.system.pressure) < 2e-10
end
