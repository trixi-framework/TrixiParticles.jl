# Summed density on an area-preserving stretched lattice with basis (sΔx, 0), (0, Δx/s).
# With equal masses on a Bravais lattice, one-pass Shepard leaves this value unchanged,
# so S - 1 is also the Shepard density error. By Poisson summation,
# S - 1 = Σ_{k ≠ 0} Ŵ(k) over the reciprocal lattice; its leading term is 2Ŵ(2π/(sΔx)).
using TrixiParticles

kernel = WendlandC6Kernel{2}()
smoothing_length_factor = 2.5

function lattice_sum(s, dx; ratio=smoothing_length_factor)
    h = ratio * dx
    support = TrixiParticles.compact_support(kernel, h)
    nx = ceil(Int, support / (s * dx)) + 1
    ny = ceil(Int, support * s / dx) + 1
    total = 0.0
    for i in (-nx):nx, j in (-ny):ny
        r = hypot(i * s * dx, j * dx / s)
        r < support && (total += dx^2 * TrixiParticles.kernel(kernel, r, h))
    end
    return total
end

# Ŵ(k) = ∫ W(|y|) cos(k y₁) dy by a midpoint rule over the support (Ŵ(0) ≈ 1).
function kernel_hat(k, h; n=1200)
    support = TrixiParticles.compact_support(kernel, h)
    step = 2support / n
    total = 0.0
    for i in 1:n, j in 1:n
        y1 = -support + (i - 0.5) * step
        r = hypot(y1, -support + (j - 0.5) * step)
        r < support && (total += TrixiParticles.kernel(kernel, r, h) * cos(k * y1))
    end
    return total * step^2
end

# Linearized stretch at the hyperbolic stagnation points of the Taylor–Green vortex.
tgv_stretch(t; nu=0.01) = exp(-expm1(-8pi^2 * nu * t) / (4pi * nu))

stretches = (1.0, 1.25, 1.5, 2.0, tgv_stretch(0.15), 3.0)
stretched_results = [(; stretch=s, error_64=lattice_sum(s, 1 / 64) - 1,
                      error_128=lattice_sum(s, 1 / 128) - 1,
                      leading_term=2 * kernel_hat(2pi / s, smoothing_length_factor))
                     for s in stretches]
foreach(println, stretched_results)
