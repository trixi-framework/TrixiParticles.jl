# Isolate the volume estimate in Shepard-corrected summation density. Two periodic
# shears have unit Jacobian, so the exact particle area is known after deformation.
using TrixiParticles
using CSV: CSV

include("tgv_startup_audit.jl")

# Apply a time-dependent periodic shear x → x + t sin(2π y) to this cloud.
# It has unit Jacobian for all t, so a constant field must have zero material
# density rate. No dynamics, pressure acceleration or shifting enters this test.
function shear_response(prob, coordinates; step=1e-5)
    v, u = prob.u0.x
    semi = prob.p.semi
    system = only(semi.systems)
    density_at(t) = GC.@preserve u begin
        coords = TrixiParticles.wrap_u(u, system, semi)
        coords[1, :] .= view(coordinates, 1, :) .+ t .* sinpi.(2 .* view(coordinates, 2, :))
        TrixiParticles.update_systems_and_nhs(v, u, semi, t)
        return copy(system.cache.density)
    end
    rho0 = density_at(0.0)
    rate = (density_at(step) .- density_at(-step)) ./ (2step)
    rms(values) = sqrt(sum(abs2, values) / length(values))
    return rms(rho0 .- 1), rms(rate)
end

function volume_check(n, constant_field, h_over_dx; shear_step=1e-5)
    dx = 1 / n
    h = h_over_dx * dx
    ic = RectangularShape(dx, (n, n), (0.0, 0.0); density=1.0)
    for a in eachindex(ic.mass)
        y_pos = ic.coordinates[2, a] + 0.22 * sinpi(2 * ic.coordinates[1, a])
        x_pos = ic.coordinates[1, a] + 0.22 * sinpi(2y_pos)
        ic.coordinates[:, a] .= (x_pos, y_pos)
        ic.density[a] = constant_field ? 1.0 : 1 - (cospi(4x_pos) + cospi(4y_pos)) / 400
        ic.mass[a] = ic.density[a] * dx^2
    end
    eos = StateEquationCole(sound_speed=10.0, reference_density=1.0, exponent=1)
    fluid = WeaklyCompressibleSPHSystem(ic; state_equation=eos, smoothing_length=h,
                                        smoothing_kernel=WendlandC6Kernel{2}(),
                                        density_calculator=SummationDensity(),
                                        density_correction=ShepardKernelCorrection(),
                                        gradient_correction=GradientCorrection())
    box = PeriodicBox(min_corner=[0.0, 0.0], max_corner=[1.0, 1.0])
    search = GridNeighborhoodSearch{2}(; periodic_box=box)
    prob = semidiscretize(Semidiscretization(fluid; neighborhood_search=search), (0.0, 1.0))
    v, u = prob.u0.x
    semi = prob.p.semi
    system = only(semi.systems)
    TrixiParticles.update_systems_and_nhs(v, u, semi, 0.0)
    measured = system.cache.density

    # Reference independent of the production coefficient, kernel and neighbor search:
    # enumerate all periodic minimum-image pairs and evaluate the Wendland C6 polynomial.
    coords = SVector{2}.(eachcol(ic.coordinates))
    function weight(a, b)
        d = coords[a] - coords[b]
        d -= round.(d)
        r2 = sum(abs2, d)
        r2 >= (2h)^2 && return 0.0
        q = sqrt(r2)/h
        return 39/(14pi*h^2) * (1-q/2)^8 * (1+4q+25q^2/4+4q^3)
    end
    raw = [sum(b -> ic.mass[b] * weight(a, b), eachindex(coords))
           for a in eachindex(coords)]
    inferred = ic.mass ./ raw
    errors2 = zeros(2)
    disagreement = 0.0
    for a in eachindex(coords)
        coeff_raw = coeff_exact = 0.0
        for b in eachindex(coords)
            w = weight(a, b)
            coeff_raw += inferred[b]*w
            coeff_exact += dx^2*w
        end
        onepass = raw[a]/coeff_raw
        disagreement = max(disagreement, abs(onepass-measured[a]))
        errors2[1] += (measured[a]-ic.density[a])^2
        errors2[2] += (raw[a]/coeff_exact-ic.density[a])^2
    end
    @assert disagreement < 1e-12 && system.pressure ≈ eos.(measured)
    onepass_rms, known_volume_rms = sqrt.(errors2 ./ length(coords))
    constant_field && @assert known_volume_rms < 1e-12
    shear_rate_rms, fitted_rms,
    fitted_shear_rate_rms = if constant_field
        _, nominal_rate = shear_response(prob, ic.coordinates; step=shear_step)
        # Refit on the same cloud without changing the total mass. This removes
        # most of the initial density error where possible; then freeze masses.
        fitted = deepcopy(ic)
        tgv_fit_startup_mass!(fitted, fluid.smoothing_kernel, h)
        system.mass .= fitted.mass
        fit_error, fit_rate = shear_response(prob, fitted.coordinates; step=shear_step)
        (nominal_rate, fit_error, fit_rate)
    else
        (missing, missing, missing)
    end
    return (; n, constant_field, h_over_dx, onepass_rms, known_volume_rms, disagreement,
            shear_rate_rms, fitted_rms, fitted_shear_rate_rms)
end

resolutions = (16, 32, 64, 128)
smoothing_length_factor = 2.5
output_directory = joinpath("out", "corrections_periodic", "tgv_2d",
                            "summation_volume_check")
volume_results = [volume_check(n, constant_field, smoothing_length_factor)
                  for n in resolutions
                  for constant_field in (true, false)]
mkpath(output_directory)
CSV.write(joinpath(output_directory, "particle_volumes.csv"), volume_results)
foreach(println, volume_results)
