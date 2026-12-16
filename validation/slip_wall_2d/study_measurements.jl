# Included in SlipWallStudy. All probes operate on the serial production stencil.
function add_metric!(rows, stage, region, metric, statistic, value; peak_time=missing)
    isfinite(value) || error("nonfinite $stage/$region/$metric/$statistic")
    push!(rows, (; stage, region, metric, statistic, value, peak_time))
end

rms(x, w) = sqrt(dot(w, abs2.(x)) / sum(w))
function rel_error(x, ref, mass, mask)
    Vortex.relative_l2(sum.(abs2, x .- ref), sum.(abs2, ref),
                       mass, mask)
end

function accelerations(dv, fluid, semi)
    GC.@preserve dv begin
        df = TP.wrap_v(dv, fluid, semi)
        return [TP.current_velocity(df, fluid, a) for a in eachindex(fluid.mass)]
    end
end

# Freeze all volumes, correction matrices and neighbor lists at the post-kick state.
# Call the same pair interaction as kick!, bypassing only the pre-force reconstruction.
function replay_forces(v, u, semi, nu, production)
    fluid = first(semi.systems)
    ps = map(semi.systems) do system
        TP.current_pressure(TP.wrap_v(v, system, semi), system)
    end
    original = map(copy, ps)
    exact = map(semi.systems) do system
        coords = TP.current_coordinates(TP.wrap_u(u, system, semi), system)
        [Vortex.pressure(x, 0.0, nu) for x in eachcol(coords)]
    end
    dv = zero(v)
    restore_reference!() =
        if fluid isa EntropicallyDampedSPHSystem
            TP.update_average_pressure!(fluid, fluid.average_pressure_reduction, v, u, semi)
        end
    try
        modes = length(ps) == 1 ? (:native, :exact_fluid) :
                (:native, :exact_fluid, :exact_dummy, :exact_both)
        return map(modes) do mode
            for i in eachindex(ps)
                replace = mode === :exact_both ||
                          mode === (i == 1 ? :exact_fluid : :exact_dummy)
                copyto!(ps[i], replace ? exact[i] : original[i])
            end
            restore_reference!()
            fill!(dv, 0)
            TP.system_interaction!(dv, v, u, semi)
            a = accelerations(dv, fluid, semi)
            if mode === :native && !isapprox(a, production; atol=1e-12, rtol=1e-12)
                error("pressure replay does not reproduce the production momentum RHS")
            end
            mode => a
        end
    finally
        foreach(copyto!, ps, original)
        restore_reference!()
    end
end

function operator_probes(fluid, coords, v, u, semi, nu)
    N = length(fluid.mass)
    h = TP.initial_smoothing_length(fluid)
    radius = TP.compact_support(fluid.smoothing_kernel, h)
    neighbors, partition, raw = zeros(Int, N), zeros(N), zeros(N)
    G = fill(zero(SVector{2, Float64}), N)
    D = copy(G)
    M = fill(zero(TP.SMatrix{2, 2, Float64, 4}), N)
    raw_moment = copy(M)
    p = [Vortex.pressure(x, 0.0, nu) for x in eachcol(coords)]
    TP.foreach_system_wrapped(semi, v, u) do system, vs, us
        points = TP.current_coordinates(us, system)
        q = [Vortex.pressure(x, 0.0, nu) for x in eachcol(points)]
        TP.foreach_point_neighbor(fluid, system, coords, points, semi) do a, b, d, r
            r >= radius && return
            m = TP.hydrodynamic_mass(system, b)
            V = m / TP.current_density(vs, system, b)
            W = TP.smoothing_kernel(fluid, r, a)
            g = TP.smoothing_kernel_grad(fluid, d, r, a)
            g0 = TP.kernel_grad(fluid.smoothing_kernel, d, r, h)
            neighbors[a] += 1 # includes self; points at the cutoff contribute nothing
            raw[a] += m * W
            partition[a] += V * W
            G[a] += V * g
            M[a] -= V * d * transpose(g) # d is the minimum-image x_a - x_b
            raw_moment[a] -= V * d * transpose(g0)
            D[a] += V * (q[b] - p[a]) * g
        end
    end
    corrected = TP.system_correction(fluid) isa GradientCorrection
    # Same scale-free rejection criterion as correction_matrix_inversion_step!.
    fallback = map(raw_moment) do B
        scale = norm(B)
        corrected && !(isfinite(scale) && scale > 0 && abs(det(B / scale)) >= sqrt(eps()))
    end
    return (; raw, neighbors, fallback, partition=abs.(partition .- 1),
            constant_grad=norm.(G),
            affine=map(B -> norm(B - one(B)), M), difference_gradient=D)
end

function frozen_measurements(ode, constant_ode, k)
    semi = ode.p.semi
    fluid = first(semi.systems)
    v, u = ode.u0.x
    dv = zero(v)
    TP.kick!(dv, v, u, ode.p, 0.0)
    a = accelerations(dv, fluid, semi)
    vc, uc = constant_ode.u0.x
    dvc = zero(vc)
    TP.kick!(dvc, vc, uc, constant_ode.p, 0.0)
    sc = constant_ode.p.semi
    constant_force = norm.(accelerations(dvc, first(sc.systems), sc))

    metrics, layers = NamedTuple[], NamedTuple[]
    GC.@preserve v u begin
        coords = TP.current_coordinates(TP.wrap_u(u, fluid, semi), fluid)
        d = Vortex.distance_to_wall.(view(coords, 2, :))
        masks = Vortex.region_masks(d, fluid)
        layer = floor.(Int, k.n .* d) .+ 1
        ref = Vortex.pressure_force.(eachcol(coords))
        ref_eos = ref ./ fluid.initial_condition.density
        probes = operator_probes(fluid, coords, v, u, semi, k.nu)
        forces = replay_forces(v, u, semi, k.nu, a)
        for (region, mask) in pairs(masks)
            w = fluid.mass[mask]
            for (mode, force) in forces
                add_metric!(metrics, :frozen, region, Symbol(:force_, mode), :relative_l2,
                            rel_error(force, ref, fluid.mass, mask))
            end
            if k.solver === :wcsph
                add_metric!(metrics, :frozen, region, :force_eos_density, :relative_l2,
                            rel_error(a, ref_eos, fluid.mass, mask))
            end
            for (name, data) in pairs((; probes.partition, probes.constant_grad,
                       probes.affine, constant_force))
                add_metric!(metrics, :frozen, region, name, :rms, rms(data[mask], w))
                add_metric!(metrics, :frozen, region, name, :maximum, maximum(data[mask]))
            end
            add_metric!(metrics, :frozen, region, :pressure_gradient, :relative_l2,
                        rel_error(probes.difference_gradient, .-ref, fluid.mass, mask))
            add_metric!(metrics, :descriptive, region, :neighbors, :mean,
                        mean(probes.neighbors[mask]))
            add_metric!(metrics, :descriptive, region, :fallbacks, :count,
                        count(probes.fallback[mask]))
        end

        # Keep the distribution with wall distance, not just a mean over a thinning band.
        TP.foreach_system_wrapped(semi, v, u) do system, vs, us
            is_fluid = system === fluid
            xs = TP.current_coordinates(us, system)
            dist = abs.(Vortex.distance_to_wall.(view(xs, 2, :)))
            bins = is_fluid ? layer : floor.(Int, k.n .* dist) .+ 1
            p = TP.current_pressure(vs, system)
            q = [Vortex.pressure(x, 0.0, k.nu) for x in eachcol(xs)]
            rho = TP.current_density(vs, system)
            for i in sort(unique(bins))
                mask = bins .== i
                w = is_fluid ? fluid.mass[mask] : ones(count(mask))
                entry = (; system=is_fluid ? :fluid : :dummy, layer=i,
                         distance=mean(dist[mask]),
                         count=count(mask), pressure=mean(p[mask]),
                         exact_pressure=mean(q[mask]),
                         pressure_rms=rms(p[mask] - q[mask], w), density=mean(rho[mask]),
                         prescribed_density=is_fluid ?
                                            mean(fluid.initial_condition.density[mask]) :
                                            missing,
                         raw_density=is_fluid ? mean(probes.raw[mask]) : missing,
                         density_error_rms=is_fluid ?
                                           rms(rho[mask] -
                                               fluid.initial_condition.density[mask], w) :
                                           missing)
                # Absolute RMS remains defined where a reference force component vanishes.
                for (mode, force) in forces
                    push!(layers,
                          (; entry..., replay=mode,
                           force_rms=is_fluid ? rms(norm.(force[mask] - ref[mask]), w) :
                                     missing))
                    is_fluid || break
                end
            end
        end
    end
    return metrics, layers
end

function moving_measurements(sol, k)
    history, metrics = NamedTuple[], NamedTuple[]
    for (state, t) in zip(sol.u, sol.t)
        regions = Vortex.flow_regions(state.x..., sol.prob.p.semi, t, k.nu; extra=true,
                                      periodic=(k.geometry === :periodic),
                                      stokes=(k.geometry === :stokes))
        for (region, row) in pairs(regions)
            push!(history, (; region, row...))
        end
    end
    for region in unique(r.region for r in history)
        data = filter(r -> r.region === region, history)
        for metric in (:normal, :tangential, :velocity, :pressure)
            e = getproperty.(data, metric)
            t = sol.t
            avg2 = sum(diff(t) .* (e[2:end] .^ 2 + e[1:(end - 1)] .^ 2)) / (2 * last(t))
            mid = findfirst(x -> x ≈ last(t) / 2, t)
            isnothing(mid) || add_metric!(metrics, :moving, region, metric, :mid, e[mid])
            add_metric!(metrics, :moving, region, metric, :final, last(e))
            add_metric!(metrics, :moving, region, metric, :time_rms, sqrt(avg2))
            add_metric!(metrics, :moving, region, metric, :peak, maximum(e);
                        peak_time=t[argmax(e)])
        end
    end
    return metrics, history
end
