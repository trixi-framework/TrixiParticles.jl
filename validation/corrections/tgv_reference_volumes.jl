using LinearAlgebra: Symmetric, cholesky, issuccess
using TrixiParticles: SMatrix, SVector

@inline reference_basis(d, ::Val{1}) = d
@inline reference_basis(d, ::Val{2}) = SVector(d[1], d[2], d[1]^2, d[1] * d[2], d[2]^2)
@inline function reference_basis(d, ::Val{3})
    x, y = d
    return SVector(x, y, x^2, x * y, y^2, x^3, x^2 * y, x * y^2, y^3)
end

struct InvalidReferenceFit <: Exception
    particle::Int
    determinant::Float64
end

function Base.showerror(io::IO, e::InvalidReferenceFit)
    print(io, "invalid deformation fit at particle $(e.particle): det = $(e.determinant)")
end

function reference_volume_cache(reference, order; direction=:inverse, adaptive=false)
    order in (1, 2, 3) || throw(ArgumentError("reference fit order must be 1, 2 or 3"))
    direction in (:inverse, :forward) ||
        throw(ArgumentError("unknown reference fit direction"))
    n = size(reference, 2)
    k = (1 + order) * (2 + order) ÷ 2 - 1
    return (; reference=copy(reference), order=Val(order), direction=Val(direction),
            adaptive,
            volume=zeros(n), fit_degree=zeros(Int, n),
            moments=fill(zero(SMatrix{k, k, Float64, k^2}), n),
            rhs=fill(zero(SMatrix{k, 2, Float64, 2k}), n), coefficient=zeros(n),
            raw=zeros(n))
end

@inline fit_coordinates(d, s, ::Val{:inverse}) = (d, s)
@inline fit_coordinates(d, s, ::Val{:forward}) = (d + s, -s)
@inline volume_factor(J, ::Val{:inverse}) = inv(J)
@inline volume_factor(J, ::Val{:forward}) = J

@inline function deformation_determinant(moment, rhs, guarded)
    factor = cholesky(Symmetric(moment); check=false)
    issuccess(factor) || return NaN
    if guarded
        # Relative Cholesky pivot test on a diagonally scaled moment matrix.
        # This catches unsupported polynomial directions before the solve.
        for i in axes(moment, 1)
            factor.U[i, i]^2 > 1e-6 * moment[i, i] || return NaN
        end
    end
    coeffs = factor \ rhs
    a, b = 1 + coeffs[1, 1], coeffs[1, 2]
    c, d = coeffs[2, 1], 1 + coeffs[2, 2]
    J = a * d - b * c
    # A positive determinant alone can still give a numerically singular map.
    # In two dimensions J / ‖F‖²_F is σ₁σ₂ / (σ₁² + σ₂²).
    if guarded && J <= sqrt(eps(typeof(J))) * (a^2 + b^2 + c^2 + d^2)
        return NaN
    end
    return J
end

@inline fit_order(::Val{O}) where {O} = O

@inline function try_reference_fit(moment, rhs, order::Val{O}, adaptive) where {O}
    k = (1 + O) * (2 + O) ÷ 2 - 1
    ids = SVector{k}(ntuple(identity, Val(k)))
    J = deformation_determinant(moment[ids, ids], rhs[ids, SVector(1, 2)], adaptive)
    isfinite(J) && J > 0 && return (J, O)
    if O > 1 && adaptive
        return try_reference_fit(moment, rhs, Val(O - 1), adaptive)
    end
    return (J, 0)
end

function reconstruct_reference_volumes!(cache, coords, search, backend, kernel, h, dx)
    (; reference, order, direction, adaptive, volume, fit_degree, moments, rhs) = cache
    fill!(moments, zero(eltype(moments)))
    fill!(rhs, zero(eltype(rhs)))
    TrixiParticles.foreach_point_neighbor(coords, coords, search;
                                          parallelization_backend=backend) do a, b, d, r
        # d points from b to a, in the current minimum image. Fit the difference
        # of the inverse displacements, X - x, on that stencil. This reproduces
        # the identity map exactly, even on an irregular reference cloud.
        s = SVector(ntuple(i -> (reference[i, b] - coords[i, b]) -
                                (reference[i, a] - coords[i, a]), Val(2)))
        abscissa, displacement = fit_coordinates(-d, s, direction)
        basis = reference_basis(abscissa / h, order)
        weight = dx^2 * TrixiParticles.kernel(kernel, r, h)
        moments[a] += (weight * basis) * basis'
        rhs[a] += (weight * basis) * (displacement / h)'
    end
    for a in eachindex(volume)
        J, degree = try_reference_fit(moments[a], rhs[a], order, adaptive)
        value = degree == 0 ? NaN : dx^2 * volume_factor(J, direction)
        if !(isfinite(value) && value > 0)
            adaptive || throw(InvalidReferenceFit(a, J))
            degree = 0
            value = NaN
        end
        fit_degree[a] = degree
        # Degree zero is a flag; the volume will be filled from the mass sum.
        volume[a] = value
    end
    return volume
end

function reference_volume_density!(cache, coords, search, backend, mass, kernel, h, dx)
    volume = reconstruct_reference_volumes!(cache, coords, search, backend, kernel, h, dx)
    (; raw, coefficient) = cache
    fill!(raw, 0)
    fill!(coefficient, 0)
    if cache.adaptive && any(iszero, cache.fit_degree)
        TrixiParticles.foreach_point_neighbor(coords, coords, search;
                                              parallelization_backend=backend) do a, b, _, r
            cache.fit_degree[a] == 0 || return
            raw[a] += mass[b] * TrixiParticles.kernel(kernel, r, h)
        end
        for a in eachindex(volume)
            cache.fit_degree[a] == 0 && (volume[a] = mass[a] / raw[a])
        end
        fill!(raw, 0)
    end
    TrixiParticles.foreach_point_neighbor(coords, coords, search;
                                          parallelization_backend=backend) do a, b, _, r
        W = TrixiParticles.kernel(kernel, r, h)
        raw[a] += mass[b] * W
        coefficient[a] += volume[b] * W
    end
    raw ./= coefficient
    return raw
end

# Experimental update for a single periodic WCSPH fluid with no density diffusion
# or boundaries. Only the volumes in the Shepard denominator are substituted.
function tgv_reference_update!(cache, v_ode, u_ode, semi, t)
    system = only(semi.systems)
    TrixiParticles.update_nhs!(semi, u_ode)
    GC.@preserve v_ode u_ode begin
        v = TrixiParticles.wrap_v(v_ode, system, semi)
        u = TrixiParticles.wrap_u(u_ode, system, semi)
        coords = TrixiParticles.current_coordinates(u, system)
        search = TrixiParticles.get_neighborhood_search(system, system, semi)
        h = TrixiParticles.initial_smoothing_length(system)
        kernel = TrixiParticles.system_smoothing_kernel(system)
        dx = TrixiParticles.particle_spacing(system, 1)
        try
            system.cache.density .= reference_volume_density!(cache, coords, search,
                                                              semi.parallelization_backend,
                                                              system.mass, kernel, h, dx)
        catch err
            err isa InvalidReferenceFit || rethrow()
            @info "Reference fit failed" time=t
            rethrow()
        end
        TrixiParticles.update_pressure!(system, v, u, v_ode, u_ode, semi, t)
        TrixiParticles.update_gradient_correction!(system, v, u, v_ode, u_ode, semi, t)
        TrixiParticles.update_final!(system, v, u, v_ode, u_ode, semi, t)
    end
    return nothing
end

function tgv_reference_problem(problem, cache)
    function kick!(dv, v, u, p, t)
        TrixiParticles.check_update_callback(p.semi)
        TrixiParticles.set_zero!(dv)
        tgv_reference_update!(cache, v, u, p.semi, t)
        TrixiParticles.system_interaction!(dv, v, u, p.semi)
        return dv
    end
    return TrixiParticles.DynamicalODEProblem(kick!, TrixiParticles.drift!, problem.u0.x...,
                                              problem.tspan, problem.p)
end
