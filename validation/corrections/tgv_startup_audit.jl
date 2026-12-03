using SparseArrays: sparse
using Statistics: mean

# q is mass in units of Δx², and K contains Δx² W_ab. This is the density
# obtained by one pass of the production Shepard correction on a fixed cloud.
function tgv_shepard_density(K, q)
    raw = K * q
    weights = q ./ raw
    coefficient = K * weights
    return raw ./ coefficient, raw, weights, coefficient
end

function tgv_startup_gradient(K, q, nominal_mass, density, regularization)
    rho, raw, weights, coefficient = tgv_shepard_density(K, q)
    error = rho .- density
    # Apply the transpose of the linearized Shepard map, including the dependence
    # of the inferred volumes on the raw density.
    b = K' * (error .* rho ./ coefficient)
    gradient = K' * (error ./ coefficient .+ weights .* b ./ raw) .- b ./ raw
    gradient .+= regularization .* (q .- nominal_mass)
    return gradient .- mean(gradient)
end

# Dimensionless mass-to-density operator on this fixed, periodic unit box.
function tgv_startup_kernel_matrix(ic, kernel, h)
    coordinates = ic.coordinates
    n = size(coordinates, 2)
    dx2 = ic.particle_spacing^2
    box = PeriodicBox(min_corner=[0.0, 0.0], max_corner=[1.0, 1.0])
    search = GridNeighborhoodSearch{2}(;
                                       search_radius=TrixiParticles.compact_support(kernel,
                                                                                    h),
                                       periodic_box=box, n_points=n)
    TrixiParticles.PointNeighbors.initialize!(search, coordinates, coordinates)
    ii = Int[]
    jj = Int[]
    values = Float64[]
    TrixiParticles.foreach_point_neighbor(coordinates, coordinates, search;
                                          parallelization_backend=SerialBackend()) do a, b,
                                                                                      _, r
        push!(ii, a)
        push!(jj, b)
        push!(values, dx2 * TrixiParticles.kernel(kernel, r, h))
    end
    return sparse(ii, jj, values, n, n)
end

# TGV startup control: fit the initial masses to the prescribed EOS density,
# using the same raw or one-pass Shepard map as the subsequent evolution.
function tgv_fit_startup_mass!(ic, kernel, h; iterations=600, regularization=1e-5,
                               shepard=true)
    K = tgv_startup_kernel_matrix(ic, kernel, h)
    dx2 = ic.particle_spacing^2
    nominal_mass = ic.mass ./ dx2
    q = copy(nominal_mass)
    y = copy(q)
    # Accelerated projected gradient. Each step is in the zero-total-mass subspace.
    for k in 1:iterations
        gradient = if shepard
            tgv_startup_gradient(K, y, nominal_mass, ic.density, regularization)
        else
            g = K' * (K * y .- ic.density) .+ regularization .* (y .- nominal_mass)
            g .- mean(g)
        end
        next = y .- 0.75 .* gradient
        y = next .+ ((k - 1) / (k + 2)) .* (next .- q)
        q = next
    end
    q .+= mean(nominal_mass) - mean(q)
    all(>(0), q) || error("Startup fit produced a nonpositive mass")
    ic.mass .= q .* dx2
    return maximum(abs, q ./ nominal_mass .- 1)
end

# Two pressure-force errors on the *same* WCSPH state. The counterfactual force
# changes only the pressure values, keeping densities, correction matrices and
# all non-pressure terms fixed. It is not a second time evolution.
function tgv_pressure_force_errors(system, v, u, semi, pressure, t, nu, c)
    coords = TrixiParticles.current_coordinates(u, system)
    mass = system.mass
    particles = eachindex(mass)
    positions = [TrixiParticles.current_coords(u, system, a) for a in particles]
    target_p = [pressure(x, t) for x in positions]
    numeric_p = [TrixiParticles.current_pressure(v, system, a) for a in particles]
    rho = [TrixiParticles.current_density(v, system, a) for a in particles]
    exact_force = [-pi * exp(-16pi^2 * nu * t) * SVector(sinpi(4x[1]), sinpi(4x[2])) /
                   (1 + target_p[a] / c^2) for (a, x) in enumerate(positions)]
    pressure_value_error = zero(exact_force)
    exact_p_force = zero(exact_force)
    correction = TrixiParticles.system_correction(system)
    threshold = TrixiParticles.almostzero(TrixiParticles.initial_smoothing_length(system))
    mode = TrixiParticles.zero_distance_gradient_mode(system, system)
    TrixiParticles.foreach_point_neighbor(system, system, coords, coords,
                                          semi) do a, b, d, r
        TrixiParticles.skip_zero_distance(mode, r, threshold) && return
        grad = TrixiParticles.local_smoothing_kernel_grad_unsafe(mode, system, d, r, a,
                                                                 threshold)
        pressure_value_error[a] += TrixiParticles.pressure_acceleration(system, system, a,
                                                                        b,
                                                                        mass[a], mass[b],
                                                                        numeric_p[a] -
                                                                        target_p[a],
                                                                        numeric_p[b] -
                                                                        target_p[b],
                                                                        rho[a], rho[b], d,
                                                                        r,
                                                                        grad, correction)
        exact_p_force[a] += TrixiParticles.pressure_acceleration(system, system, a, b,
                                                                 mass[a], mass[b],
                                                                 target_p[a],
                                                                 target_p[b], rho[a],
                                                                 rho[b],
                                                                 d, r, grad, correction)
    end
    operator_error = exact_p_force .- exact_force
    rms(f) = sqrt(sum(a -> mass[a] * sum(abs2, f[a]), particles) /
                  sum(a -> mass[a] * sum(abs2, exact_force[a]), particles))
    return (; force_pressure_value_error=rms(pressure_value_error),
            force_operator_error=rms(operator_error),
            force_total_error=rms(pressure_value_error .+ operator_error))
end

# Relate the velocity error e = v - v_exact to the shifting velocity s on one state.
# Particles are advected with v + s, so a summed density responds to the transport
# velocity, whereas the error metric uses v. All norms are mass weighted and relative
# to the exact velocity. Divergences use the system's corrected kernel gradient and
# are scaled by h / |v_exact|_rms, so a value of one is a particle-scale compression.
function tgv_shifting_audit(system, v, u, semi, velocity, t, modes)
    coords = TrixiParticles.current_coordinates(u, system)
    mass = system.mass
    particles = eachindex(mass)
    positions = [TrixiParticles.current_coords(u, system, a) for a in particles]
    e = [TrixiParticles.current_velocity(v, system, a) - velocity(positions[a], t)
         for a in particles]
    s = [TrixiParticles.delta_v(system, a) for a in particles]
    rho = [TrixiParticles.current_density(v, system, a) for a in particles]
    ref2 = sum(a -> mass[a] * sum(abs2, velocity(positions[a], t)), particles)
    inner(f, g) = sum(a -> mass[a] * dot(f[a], g[a]), particles)
    ee, ss, es = inner(e, e), inner(s, s), inner(e, s)
    w = e .+ s

    div_e = zeros(length(mass))
    div_s = zeros(length(mass))
    threshold = TrixiParticles.almostzero(TrixiParticles.initial_smoothing_length(system))
    mode = TrixiParticles.zero_distance_gradient_mode(system, system)
    TrixiParticles.foreach_point_neighbor(system, system, coords, coords,
                                          semi) do a, b, d, r
        TrixiParticles.skip_zero_distance(mode, r, threshold) && return
        grad = TrixiParticles.local_smoothing_kernel_grad_unsafe(mode, system, d, r, a,
                                                                 threshold)
        volume = mass[b] / rho[b]
        div_e[a] += volume * dot(e[b] - e[a], grad)
        div_s[a] += volume * dot(s[b] - s[a], grad)
    end
    total = sum(mass)
    scale = TrixiParticles.initial_smoothing_length(system) / sqrt(ref2 / total)
    weighted(f, g) = sum(a -> mass[a] * f[a] * g[a], particles) / total
    de, ds, des = weighted(div_e, div_e), weighted(div_s, div_s), weighted(div_e, div_s)

    low(f) = modes > 0 ? tgv_low_modes(positions, f, mass, ref2, modes) : (missing, missing)
    s_long, s_trans = low(s)
    w_long, w_trans = low(w)
    correlation(fg, ff, gg) = iszero(ff) || iszero(gg) ? missing : -fg / sqrt(ff * gg)
    return (; shift_l2=sqrt(ss / ref2), transport_l2=sqrt(inner(w, w) / ref2),
            shift_error_correlation=correlation(es, ee, ss),
            error_divergence=sqrt(de) * scale, shift_divergence=sqrt(ds) * scale,
            transport_divergence=sqrt(max(0.0, de + 2des + ds)) * scale,
            shift_divergence_correlation=correlation(des, de, ds),
            shift_low_longitudinal=s_long, shift_low_transverse=s_trans,
            transport_low_longitudinal=w_long, transport_low_transverse=w_trans)
end
