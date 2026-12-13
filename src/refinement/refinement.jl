# Parameters of particle refinement after Haftu et al. (2022). A fluid system with
# `particle_refinement=ParticleRefinement(...)` stores one smoothing length per particle.
# This type is internal for now: later PRs add splitting, merging, shifting and the
# refinement callback, which add their own fields. Of the fields below, this PR uses
# `smoothing_length_factor` and `reference_density`. The spacing fields are used by the
# refinement criteria and the refinement callback.
struct ParticleRefinement{ELTYPE}
    # Largest ratio (> 1) between the target spacings of neighboring particles
    spacing_ratio           :: ELTYPE
    min_spacing             :: ELTYPE # Smallest target spacing
    max_spacing             :: ELTYPE # Largest target spacing
    smoothing_length_factor :: ELTYPE # Smoothing length divided by the particle spacing
    # Converts a particle mass into a particle spacing. Also the `ρ₀` of the EOS term of
    # the EDAC pressure evolution, so it must be the rest density of the fluid.
    reference_density::ELTYPE
end

function ParticleRefinement(; spacing_ratio, min_spacing, max_spacing,
                            smoothing_length_factor=6 // 5, reference_density)
    # Promote, so that e.g. an integer `reference_density` works with float spacings.
    # The default factor is a `Rational`, so it doesn't turn `Float32` values into `Float64`.
    # The fluid system converts all values to its element type
    # (see `convert_refinement_eltype`).
    values = promote(spacing_ratio, min_spacing, max_spacing, smoothing_length_factor,
                     reference_density)

    return ParticleRefinement(values...)
end

# Convert all values to the element type of the fluid system. Otherwise, a `Float64`
# refinement would turn the computations of a `Float32` system into `Float64` computations,
# which are slow or not supported on GPUs.
convert_refinement_eltype(::Nothing, ELTYPE) = nothing

function convert_refinement_eltype(refinement::ParticleRefinement, ELTYPE)
    (; spacing_ratio, min_spacing, max_spacing, smoothing_length_factor,
     reference_density) = refinement

    return ParticleRefinement(convert(ELTYPE, spacing_ratio), convert(ELTYPE, min_spacing),
                              convert(ELTYPE, max_spacing),
                              convert(ELTYPE, smoothing_length_factor),
                              convert(ELTYPE, reference_density))
end

# `x^(1 / NDIMS)`, e.g., to convert a particle volume into a particle spacing.
# With `Float32` arguments, `^` computes in `Float64` on the CPU, which some GPUs don't
# support.
@inline root_ndims(x, ::Val{1}) = x
@inline root_ndims(x, ::Val{2}) = sqrt(x)
@inline root_ndims(x, ::Val{3}) = cbrt(x)

# With refinement, the particle spacing follows from the mass of the particle
@propagate_inbounds function particle_spacing(system::AbstractFluidSystem,
                                              refinement::ParticleRefinement, particle)
    (; reference_density) = refinement
    volume = hydrodynamic_mass(system, particle) / reference_density

    return root_ndims(volume, Val(ndims(system)))
end

# The smoothing length that a fluid system stores: the passed value without refinement,
# and one value per particle with refinement
create_smoothing_length(h, ::Nothing, initial_condition, n_particles, ELTYPE) = h

function create_smoothing_length(h, refinement::ParticleRefinement, initial_condition,
                                 n_particles, ELTYPE)
    # The neighborhood search and `initial_smoothing_length` use the smoothing length that
    # follows from the particle spacing. If the passed value were larger, neighbors within
    # the compact support would be missing.
    h_refinement = spacing_to_smoothing_length(refinement,
                                               initial_condition.particle_spacing)
    if !isapprox(h, h_refinement)
        throw(ArgumentError("with particle refinement, `smoothing_length` ($h) must be " *
                            "`smoothing_length_factor * particle_spacing` ($h_refinement)"))
    end

    return fill(convert(ELTYPE, h), n_particles)
end

@inline function spacing_to_smoothing_length(refinement::ParticleRefinement,
                                             particle_spacing)
    return refinement.smoothing_length_factor * particle_spacing
end

include("resize.jl")
