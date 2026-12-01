# Signed work by spatial scale. Project onto nested cellwise constants in
# the *particle mass norm*, at the instantaneous positions in the periodic box.
# No interpolation to a uniform velocity/pressure mesh is required.
const shear_scale_bands = (:mean, :large, :to_8dx, :to_4dx, :to_2dx, :to_dx, :within_dx)
const shear_scale_origins = ((0.0, 0.0), (0.093, 0.047), (0.168, 0.183), (0.217, 0.109))

function shear_scale_cache(n, np)
    n >= 32 && n % 32 == 0 ||
        throw(ArgumentError("use a multiple of 32 for the nested periodic stencil audit"))
    levels = (n, n ÷ 2, n ÷ 4, n ÷ 8, 4, 1)
    cells = map(k -> fill(zero(SVector{5, Float64}), k, k), levels)
    return (; levels, cells, fields=fill(zero(SVector{4, Float64}), np),
            ay=zeros(np), z=zeros(np), pressure=zeros(np), vy=zeros(np), rho=zeros(np))
end

# fields = (effective pressure, pressure sensitivity, v_y, pressure a_y).
# For each scale compute the two products of cell means times cell mass. Their
# differences are signed band powers because the subspaces are nested. The
# final residual is calculated independently as a within-cell covariance.
function shear_cell_budget!(cache, coords, mass, fields, origin)
    (; cells, levels) = cache
    finest = first(cells)
    n = first(levels)
    cell(x, offset) = 1 + floor(Int, n * mod(x - offset, 1)) % n
    fill!(finest, zero(eltype(finest)))
    @inbounds for i in eachindex(mass)
        ix, iy = cell(coords[1, i], origin[1]), cell(coords[2, i], origin[2])
        p, z, v, a = fields[i]
        finest[ix, iy] += mass[i] * SVector(1.0, p, z, v, a)
    end
    function product(grid)
        s = zero(SVector{2, Float64})
        for c in grid
            m, p, z, v, a = c
            m > 0 && (s += SVector(p*z, v*a) / m)
        end
        return s
    end
    for level in 2:length(levels)
        child, parent = cells[level-1], cells[level]
        ratio = levels[level-1] ÷ levels[level]
        for j in axes(parent, 2), i in axes(parent, 1)
            value = zero(eltype(parent))
            @inbounds for y in ((j - 1) * ratio + 1):(j * ratio),
                          x in ((i - 1) * ratio + 1):(i * ratio)
                value += child[x, y]
            end
            parent[i, j] = value
        end
    end
    # mean, then coarse → fine differences
    cumulative = reverse(map(product, cells))
    residual = zero(SVector{2, Float64})
    @inbounds for i in eachindex(mass)
        m, p, z, v, a = finest[cell(coords[1, i], origin[1]), cell(coords[2, i], origin[2])]
        pi, zi, vi, ai = fields[i]
        residual += mass[i] * SVector((pi-p/m)*(zi-z/m), (vi-v/m)*(ai-a/m))
    end
    bands = (first(cumulative), ntuple(i -> cumulative[i+1] - cumulative[i], 5)...,
             residual)
    return SVector(map(first, bands)), SVector(map(last, bands))
end

function shear_scale_fields!(cache, system, v, u, semi)
    TP = TrixiParticles
    (; pressure, rho, vy, ay, z, fields) = cache
    coords = TP.current_coordinates(u, system)
    mass = system.mass
    # The single-fluid EDAC reference used here is spatially constant. Remove
    # it once, before the mean band; WCSPH uses zero reference.
    offset = TP.pressure_reference(system, 1)
    for a in eachindex(mass)
        @assert TP.pressure_reference(system, a) == offset
        pressure[a] = TP.current_pressure(v, system, a) - offset
        rho[a] = TP.current_density(v, system, a)
        vy[a] = v[2, a]
    end
    fill!(ay, 0);
    fill!(z, 0)
    corr = TP.system_correction(system)
    mode = TP.zero_distance_gradient_mode(system, system)
    threshold = TP.almostzero(TP.initial_smoothing_length(system))
    @assert TP.pressure_acceleration_formulation(system) ===
            TP.inter_particle_averaged_pressure
    TP.foreach_point_neighbor(system, system, coords, coords, semi) do a, b, d, r
        TP.skip_zero_distance(mode, r, threshold) && return
        grad = TP.local_smoothing_kernel_grad_unsafe(mode, system, d, r, a, threshold)
        ra, rb = rho[a], rho[b]
        _, factor, _ = TP.interaction_force_correction(system, ra, rb)
        # Hu–Adams is linear in (ρ_b p_a + ρ_a p_b)/(ρ_a + ρ_b). A unit
        # interparticle pressure gives its force coefficient. Pair momentum
        # antisymmetry collects BOTH endpoints' work in the coefficient of p_a.
        g = factor * TP.pressure_acceleration(system, system, a, b, mass[a], mass[b],
                                     1.0, 1.0, ra, rb, d, r, grad, corr)[2] / (ra+rb)
        ay[a] += g * (rb*pressure[a] + ra*pressure[b])
        z[a] += g * rb * (vy[a] - vy[b])
    end
    for a in eachindex(mass)
        fields[a] = SVector(pressure[a], z[a], vy[a], ay[a])
    end
    return nothing
end

function shear_scale_state!(cache, state, semi, t, origins)
    v_ode, u_ode = state.x
    system = only(semi.systems)
    TrixiParticles.update_systems_and_nhs(v_ode, u_ode, semi, t)
    GC.@preserve u_ode v_ode begin
        v = TrixiParticles.wrap_v(v_ode, system, semi)
        u = TrixiParticles.wrap_u(u_ode, system, semi)
        shear_scale_fields!(cache, system, v, u, semi)
        total = sum(i -> system.mass[i] * cache.vy[i] * cache.ay[i], eachindex(system.mass))
        norm_power = sum(i -> system.mass[i] * (abs(cache.vy[i]*cache.ay[i]) +
                               abs(cache.pressure[i]*cache.z[i])), eachindex(system.mass))
        return map(origins) do origin
            src,
            recv = shear_cell_budget!(cache, TrixiParticles.current_coordinates(u, system),
                                      system.mass, cache.fields, origin)
            @assert max(abs(sum(src)-total), abs(sum(recv)-total)) <=
                    2e-11 * max(norm_power, 1e-14)
            (; time=t, origin_x=origin[1], origin_y=origin[2], total,
             NamedTuple{Tuple(Symbol(:p_, s) for s in shear_scale_bands)}(src)...,
             NamedTuple{Tuple(Symbol(:v_, s) for s in shear_scale_bands)}(recv)...)
        end
    end
end

function shear_scale_run(ic, method, nu, c, stop, intervals, step_factor, origins)
    prob = shear_wave_problem(ic, method, nu, c, stop)
    _,
    options = shear_wave_options(ic.particle_spacing, nu, c, stop, intervals, step_factor)
    integrator = init(prob, RDPK3SpFSAL49(); options..., save_start=false, save_end=true)
    semi = deepcopy(prob.p.semi)
    cache = shear_scale_cache(round(Int, 1/ic.particle_spacing), length(ic.mass))
    history = collect(shear_scale_state!(cache, integrator.u, semi, 0.0, origins))
    while integrator.t < stop
        step!(integrator)
        integrator.t > last(history).time || error("Shear-wave integrator did not advance")
        append!(history,
                shear_scale_state!(cache, integrator.u, semi, integrator.t, origins))
    end
    @assert last(history).time == stop &&
            length(history) == length(origins)*(integrator.stats.naccept+1)
    return history
end
