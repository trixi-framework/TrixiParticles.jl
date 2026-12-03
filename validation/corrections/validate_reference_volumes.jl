using TrixiParticles
using CSV: CSV

include("tgv_protocol.jl")
include("tgv_reference_volumes.jl")

function reference_shepard_density!(raw, coefficient, coords, search, backend, mass, kernel,
                                    h)
    fill!(raw, 0)
    fill!(coefficient, 0)
    TrixiParticles.foreach_point_neighbor(coords, coords, search;
                                          parallelization_backend=backend) do a, b, _, r
        raw[a] += mass[b] * TrixiParticles.kernel(kernel, r, h)
    end
    TrixiParticles.foreach_point_neighbor(coords, coords, search;
                                          parallelization_backend=backend) do a, b, _, r
        coefficient[a] += mass[b] / raw[b] * TrixiParticles.kernel(kernel, r, h)
    end
    return raw ./ coefficient
end

function reference_volume_check(n, layout)
    dx = 1 / n
    h = 2.5dx
    kernel = WendlandC6Kernel{2}()
    reference = tgv_initial_condition(n, layout, 1234, 10.0).coordinates
    coords = copy(reference)
    mass = fill(dx^2, n^2)
    target = ones(n^2)
    box = PeriodicBox(min_corner=[0.0, 0.0], max_corner=[1.0, 1.0])
    search = GridNeighborhoodSearch{2}(; search_radius=2h, periodic_box=box,
                                       n_points=n^2)
    TrixiParticles.PointNeighbors.initialize!(search, coords, coords)
    backend = SerialBackend()
    caches = (ntuple(order -> reference_volume_cache(reference, order), 3)...,
              reference_volume_cache(reference, 3; direction=:forward),
              reference_volume_cache(reference, 3; direction=:forward, adaptive=true))
    raw = zeros(n^2)
    coefficient = similar(raw)

    function advance(deformation, t)
        for a in eachindex(mass)
            X, Y = reference[1, a], reference[2, a]
            if deformation === :shear
                y = Y + 0.22sinpi(2X)
                x = X + 0.22sinpi(2y)
                coords[1, a] = x + t * sinpi(2y)
                coords[2, a] = y
                target[a] = 1
            else
                # This deformation has a nontrivial, known mass-density response.
                amplitude = 0.2
                coords[1, a] = X + amplitude * sinpi(2X) / (2pi)
                coords[2, a] = Y
                target[a] = inv(1 + amplitude * cospi(2X))
            end
        end
        TrixiParticles.PointNeighbors.update!(search, coords, coords)
        return (reference_shepard_density!(raw, coefficient, coords, search, backend, mass,
                                           kernel, h),
                (copy(reference_volume_density!(cache, coords, search, backend, mass,
                                                kernel, h, dx)) for cache in caches)...)
    end

    rms(data) = sqrt(sum(abs2, data) / length(data))
    shear = advance(:shear, 0.0)
    step = 1e-5
    plus = advance(:shear, step)
    minus = advance(:shear, -step)
    compression = advance(:compression, 0.0)
    return [(; n, layout, method, shear_density_rms=rms(shear[i] .- 1),
             shear_rate_rms=rms((plus[i] .- minus[i]) ./ (2step)),
             compression_density_rms=rms(compression[i] .- target))
            for (i, method) in
                enumerate((:shepard, :reference_affine, :reference_quadratic,
                           :reference_cubic, :forward_cubic, :forward_adaptive))]
end

# Replay the prescribed solenoidal TGV velocity field; pressure never enters the
# position integration. With unit initial density, the exact density stays one.
@inline function tgv_tracer_rhs(pos, t)
    x, y = pos
    amplitude = exp(-8pi^2 * 0.01 * t)
    return amplitude * SVector(-cospi(2x) * sinpi(2y), sinpi(2x) * cospi(2y))
end

function reference_volume_tracers(n, layout; dt=0.001)
    dx = 1 / n
    h = 2.5dx
    kernel = WendlandC6Kernel{2}()
    reference = tgv_initial_condition(n, layout, 1234, 10.0).coordinates
    coords = copy(reference)
    mass = fill(dx^2, n^2)
    box = PeriodicBox(min_corner=[0.0, 0.0], max_corner=[1.0, 1.0])
    search = GridNeighborhoodSearch{2}(; search_radius=2h, periodic_box=box,
                                       n_points=n^2)
    TrixiParticles.PointNeighbors.initialize!(search, coords, coords)
    methods = (:reference_cubic, :inverse_adaptive, :forward_cubic, :forward_adaptive)
    caches = (reference_volume_cache(reference, 3),
              reference_volume_cache(reference, 3; adaptive=true),
              reference_volume_cache(reference, 3; direction=:forward),
              reference_volume_cache(reference, 3; direction=:forward, adaptive=true))
    raw = zeros(n^2)
    coefficient = similar(raw)
    rows = NamedTuple[]
    time = 0.0
    for stop in (0.1, 0.2, 0.3, 0.4, 0.5)
        nsteps = round(Int, (stop - time) / dt)
        step = (stop - time) / nsteps
        for k in 1:nsteps
            t = time + (k - 1) * step
            for a in eachindex(mass)
                x = SVector(coords[1, a], coords[2, a])
                k1 = tgv_tracer_rhs(x, t)
                k2 = tgv_tracer_rhs(x + (step / 2) * k1, t + step / 2)
                k3 = tgv_tracer_rhs(x + (step / 2) * k2, t + step / 2)
                k4 = tgv_tracer_rhs(x + step * k3, t + step)
                result = x + (step / 6) * (k1 + 2k2 + 2k3 + k4)
                coords[1, a], coords[2, a] = result
            end
        end
        time = stop
        TrixiParticles.PointNeighbors.update!(search, coords, coords)
        rho = reference_shepard_density!(raw, coefficient, coords, search, SerialBackend(),
                                         mass, kernel, h)
        volume_ratio = inv.(raw)
        push!(rows,
              (; n, layout, time, method=:shepard,
               density_rms=sqrt(sum(r -> (r - 1)^2, rho) / length(rho)),
               min_volume_ratio=minimum(volume_ratio),
               max_volume_ratio=maximum(volume_ratio),
               invalid_fit=false, failed_x=missing, failed_y=missing,
               lower_order_fraction=missing, fallback_fraction=missing))
        for (method, cache) in zip(methods, caches)
            stats = try
                rho = reference_volume_density!(cache, coords, search, SerialBackend(),
                                                mass,
                                                kernel, h, dx)
                (; density_rms=sqrt(sum(r -> (r - 1)^2, rho) / length(rho)),
                 min_volume_ratio=minimum(cache.volume) / dx^2,
                 max_volume_ratio=maximum(cache.volume) / dx^2,
                 invalid_fit=false, failed_x=missing, failed_y=missing,
                 lower_order_fraction=count(d -> 0 < d < 3, cache.fit_degree) / length(rho),
                 fallback_fraction=count(iszero, cache.fit_degree) / length(rho))
            catch err
                err isa InvalidReferenceFit || rethrow()
                (; density_rms=missing, min_volume_ratio=missing, max_volume_ratio=missing,
                 invalid_fit=true, failed_x=mod(coords[1, err.particle], 1),
                 failed_y=mod(coords[2, err.particle], 1), lower_order_fraction=missing,
                 fallback_fraction=missing)
            end
            push!(rows, (; n, layout, time, method, stats...))
        end
    end
    return rows
end

resolutions = (32, 64, 128)
layouts = (:lattice, :relaxed)
replay_tracers = false
output_directory = joinpath("out", "corrections_periodic", "tgv_2d", "reference_volumes")
reference_results = reduce(vcat,
                           [reference_volume_check(n, layout)
                            for n in resolutions for layout in layouts])
mkpath(output_directory)
CSV.write(joinpath(output_directory, "manufactured.csv"), reference_results)
foreach(println, reference_results)
if replay_tracers
    tracer_results = reduce(vcat,
                            [reference_volume_tracers(n, layout)
                             for n in resolutions for layout in layouts])
    CSV.write(joinpath(output_directory, "tracers.csv"), tracer_results)
    foreach(println, tracer_results)
end
