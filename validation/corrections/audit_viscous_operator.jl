# Static audit of the viscous operator used in the Taylor–Green benchmark.
# On a frozen particle cloud, impose the exact velocity and compare the viscous
# acceleration with ν∇²v = -8π²ν v. The acceleration is the difference of two RHS
# evaluations on the same state, with and without viscosity; pressure and all
# other terms cancel exactly. `effective_viscosity_bias` is the mass-weighted
# projection onto v: a negative value means too little dissipation.
using TrixiParticles
using LinearAlgebra: dot
using CSV: CSV

include("tgv_protocol.jl")

function viscous_audit(n, distribution; seed=1234, nu=0.01, epsilon=0.001,
                       gradient_correction=GradientCorrection())
    h = 2.5 / n
    ic = tgv_initial_condition(n, distribution, seed, 10.0)
    velocity(x) = SVector(-cospi(2x[1]) * sinpi(2x[2]), sinpi(2x[1]) * cospi(2x[2]))
    eos = StateEquationCole(sound_speed=10.0, reference_density=1.0, exponent=1)
    box = PeriodicBox(min_corner=[0.0, 0.0], max_corner=[1.0, 1.0])
    function acceleration(viscosity)
        fluid = WeaklyCompressibleSPHSystem(ic; state_equation=eos,
                                            smoothing_kernel=WendlandC6Kernel{2}(),
                                            smoothing_length=h,
                                            density_calculator=SummationDensity(),
                                            density_correction=ShepardKernelCorrection(),
                                            gradient_correction, viscosity,
                                            pressure_acceleration=TrixiParticles.inter_particle_averaged_pressure)
        semi = Semidiscretization(fluid;
                                  neighborhood_search=GridNeighborhoodSearch{2}(;
                                                                                periodic_box=box))
        problem = semidiscretize(semi, (0.0, 1.0))
        v_ode, u_ode = problem.u0.x
        dv_ode = similar(v_ode)
        TrixiParticles.kick!(dv_ode, v_ode, u_ode, problem.p, 0.0)
        system = only(problem.p.semi.systems)
        return copy(TrixiParticles.wrap_v(dv_ode, system, problem.p.semi))
    end
    a = acceleration(ViscosityAdami(; nu, epsilon)) .- acceleration(nothing)
    mass = ic.mass
    num = den = err2 = 0.0
    for i in eachindex(mass)
        x = SVector(ic.coordinates[1, i], ic.coordinates[2, i])
        exact = -8pi^2 * nu * velocity(x)
        ai = SVector(a[1, i], a[2, i])
        num += mass[i] * dot(ai, velocity(x))
        den += mass[i] * dot(exact, velocity(x))
        err2 += mass[i] * sum(abs2, ai - exact)
    end
    ref2 = sum(i -> mass[i] * (8pi^2 * nu)^2 *
                    sum(abs2, velocity(SVector(ic.coordinates[1, i], ic.coordinates[2, i]))),
               eachindex(mass))
    return (; n, distribution, epsilon,
            gradient_correction=nameof(typeof(gradient_correction)),
            effective_viscosity_bias=num / den - 1, relative_l2_error=sqrt(err2 / ref2))
end

resolutions = (32, 64, 128, 192)
distributions = (:lattice, :relaxed)
epsilons = (0.001,) # the benchmark value; the denominator is max(r², ε h²)
gradient_corrections = (GradientCorrection(), nothing)
output_directory = joinpath("out", "corrections_periodic", "tgv_2d", "viscous_audit")
viscous_results = [viscous_audit(n, d; epsilon, gradient_correction=gc)
                   for n in resolutions for d in distributions
                   for epsilon in epsilons for gc in gradient_corrections]
if !isempty(viscous_results)
    mkpath(output_directory)
    CSV.write(joinpath(output_directory, "viscous_audit.csv"), viscous_results)
    foreach(println, viscous_results)
end
