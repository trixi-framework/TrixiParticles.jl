using TrixiParticles
using LinearAlgebra: eigvals, norm
using SparseArrays: sparse

include("tgv_protocol.jl")
include("tgv_reference_volumes.jl")

# Linear inviscid pressure response about zero velocity and pressure. The density
# update is normalized summation with reference volumes; the pressure force is
# the Taylor–Green Hu–Adams operator with gradient correction. Finite-difference
# the two maps separately, then form the smaller product Dρ/Dx * Da/Dρ. Its
# nonzero eigenvalues also belong to the position acceleration Jacobian.
function reference_stiffness(n, layout, order; relative_step=1e-5)
    c = 10.0
    dx = 1 / n
    h = 2.5dx
    kernel = WendlandC6Kernel{2}()
    start = layout === :sheared ? :relaxed : layout
    coords = tgv_initial_condition(n, start, 1234, c).coordinates
    if layout === :sheared
        coords[2, :] .+= 0.22 .* sinpi.(2 .* view(coords, 1, :))
        coords[1, :] .+= 0.22 .* sinpi.(2 .* view(coords, 2, :))
    end
    ic = InitialCondition(; coordinates=coords, density=1.0, particle_spacing=dx)
    cache = reference_volume_cache(coords, order)
    eos = StateEquationCole(sound_speed=c, reference_density=1.0, exponent=1)
    system = WeaklyCompressibleSPHSystem(ic; state_equation=eos, smoothing_kernel=kernel,
                                         smoothing_length=h,
                                         density_calculator=SummationDensity(),
                                         gradient_correction=GradientCorrection(),
                                         pressure_acceleration=TrixiParticles.inter_particle_averaged_pressure)
    box = PeriodicBox(min_corner=[0.0, 0.0], max_corner=[1.0, 1.0])
    semi = Semidiscretization(system; parallelization_backend=SerialBackend(),
                              neighborhood_search=GridNeighborhoodSearch{2}(;
                                                                            periodic_box=box))
    problem = semidiscretize(semi, (0.0, 1.0))
    semi = problem.p.semi
    system = only(semi.systems)
    v, u = problem.u0.x
    tgv_reference_update!(cache, v, u, semi, 0.0)
    @assert all(rho -> abs(rho - 1) < 1e-14, system.cache.density)
    @assert norm(system.pressure, Inf) < 1e-12

    # Pressure and reference density have compact stencils, so store their
    # Jacobians sparsely, dropping roundoff in density finite differences.
    function difference_matrix(f, q, m, step, tolerance)
        rows = Int[]
        columns = Int[]
        values = Float64[]
        for j in eachindex(q)
            qj = q[j]
            q[j] = qj + step
            plus = f()
            q[j] = qj - step
            minus = f()
            q[j] = qj
            for i in eachindex(plus)
                derivative = (plus[i] - minus[i]) / (2step)
                abs(derivative) <= tolerance && continue
                push!(rows, i)
                push!(columns, j)
                push!(values, derivative)
            end
        end
        return sparse(rows, columns, values, m, length(q))
    end
    density() = (tgv_reference_update!(cache, v, u, semi, 0.0); copy(system.cache.density))
    density_jacobian = difference_matrix(density, u, n^2, relative_step * dx, 1e-7)
    tgv_reference_update!(cache, v, u, semi, 0.0)
    dv = similar(v)
    function acceleration()
        fill!(dv, 0)
        TrixiParticles.system_interaction!(dv, v, u, semi)
        return copy(dv)
    end
    acceleration_jacobian = difference_matrix(acceleration, system.pressure,
                                              length(dv), 1.0, 1e-12)
    λ = eigvals(Matrix(density_jacobian * acceleration_jacobian) .* dx^2)
    # λ is scaled by dx²/c², because acceleration_jacobian differentiates with
    # respect to pressure and dp/dρ = c². Growth rates below are in units c/dx.
    growth = real.(sqrt.(complex.(λ)))
    return (; n, layout, order, max_growth=maximum(growth),
            max_stiffness_real=maximum(real, λ),
            max_stiffness_imag=maximum(x -> abs(imag(x)), λ))
end

n = 16
orders = (2, 3)
for layout in (:lattice, :relaxed, :sheared), order in orders
    coarse = reference_stiffness(n, layout, order)
    fine = reference_stiffness(n, layout, order; relative_step=5e-6)
    @assert isapprox(coarse.max_growth, fine.max_growth; atol=1e-4)
    println(fine)
end
