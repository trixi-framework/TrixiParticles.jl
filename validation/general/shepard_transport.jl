using LinearAlgebra: dot

# Differentiate the one-pass Shepard map in direction s, on the same periodic
# stencil as the density operator. The caller supplies the current search.
function shepard_transport(coords, mass, s, kernel, h, search, backend)
    n = length(mass)
    raw, raw_rate, coefficient, coefficient_rate = ntuple(_ -> zeros(n), 4)
    nearest = fill(Inf, n)
    moment = fill(zero(SVector{3, Float64}), n)
    TrixiParticles.foreach_point_neighbor(coords, coords, search;
                                          parallelization_backend=backend) do a, b, d, r
        w = TrixiParticles.kernel(kernel, r, h)
        raw[a] += mass[b] * w
        a != b && (nearest[a] = min(nearest[a], r))
        if r > 0
            raw_rate[a] += mass[b] *
                           dot(s[a] - s[b], TrixiParticles.kernel_grad(kernel, d, r, h))
            moment[a] += w * SVector(d[1]^2, d[1] * d[2], d[2]^2)
        end
    end
    V = mass ./ raw
    Vdot = -V .* raw_rate ./ raw
    TrixiParticles.foreach_point_neighbor(coords, coords, search;
                                          parallelization_backend=backend) do a, b, d, r
        w = TrixiParticles.kernel(kernel, r, h)
        coefficient[a] += V[b] * w
        coefficient_rate[a] += Vdot[b] * w
        if r > 0
            coefficient_rate[a] += V[b] * dot(s[a] - s[b],
                                       TrixiParticles.kernel_grad(kernel, d, r, h))
        end
    end
    rho = raw ./ coefficient
    rate = (raw_rate .- rho .* coefficient_rate) ./ coefficient
    shape = map(moment) do M
        xx, xy, yy = M
        iszero(xx + yy) ? 0.0 : 4 * max(0, xx * yy - xy^2) / (xx + yy)^2
    end
    return (; rho, rate, raw, raw_rate, nearest, shape)
end
