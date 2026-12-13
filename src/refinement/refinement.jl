# Parameters of particle refinement after Haftu et al. (2022). A fluid system with
# `particle_refinement=ParticleRefinement(...)` stores one smoothing length per particle.
# This type is internal for now: later PRs add splitting, merging, shifting and the
# refinement callback, which add their own fields.
struct ParticleRefinement{ELTYPE, RC, SP, SC}
    # Largest ratio (> 1) between the target spacings of neighboring particles
    spacing_ratio::ELTYPE
    # Smallest target spacing. This is not enforced: only the default number of startup
    # rounds uses it, and the refinement criteria may request smaller spacings.
    min_spacing             :: ELTYPE
    max_spacing             :: ELTYPE # Largest target spacing
    smoothing_length_factor :: ELTYPE # Smoothing length divided by the particle spacing
    # Converts a particle mass into a particle spacing. Also the `ρ₀` of the EOS term of
    # the EDAC pressure evolution, so it must be the rest density of the fluid.
    reference_density   :: ELTYPE
    refinement_criteria :: RC     # Tuple of refinement criteria
    splitting_pattern   :: SP     # How a particle is split (e.g., `HexagonalSplitting`)
    # Particles heavier than `max_mass_factor * m_ref` are split, where `m_ref` is the mass
    # that corresponds to the target spacing of the particle (see `reference_mass`)
    max_mass_factor::ELTYPE
    min_mass_factor::ELTYPE # Merge limit after splitting, see `merge_particles!`
    refinement_shifting::SC # Shifting after splitting and merging, see `shift_particles!`
end

function ParticleRefinement(; spacing_ratio, min_spacing, max_spacing,
                            smoothing_length_factor=6 // 5, reference_density,
                            refinement_criteria=SpatialRefinementCriterion(),
                            splitting_pattern=HexagonalSplitting(),
                            max_mass_factor=21 // 20, min_mass_factor=1 // 2,
                            refinement_shifting=ShiftingHaftu())
    if !(refinement_criteria isa Tuple)
        refinement_criteria = (refinement_criteria,)
    end

    if !(max_mass_factor > 1)
        throw(ArgumentError("`max_mass_factor` must be larger than 1"))
    end

    # Merging after splitting only merges particles below `min_mass_factor * m_ref`
    if !(0 < min_mass_factor <= max_mass_factor)
        throw(ArgumentError("`min_mass_factor` must be positive and not larger than " *
                            "`max_mass_factor`"))
    end

    # An empty tuple or another type would fail inside the refinement kernel
    if isempty(refinement_criteria) ||
       !all(criterion -> criterion isa AbstractRefinementCriterion, refinement_criteria)
        throw(ArgumentError("`refinement_criteria` must be a refinement criterion or a " *
                            "non-empty tuple of refinement criteria"))
    end

    # Promote, so that e.g. an integer `reference_density` works with float spacings.
    # The default factors are `Rational`s, so they don't turn `Float32` values into `Float64`.
    # The fluid system converts all values to its element type
    # (see `convert_refinement_eltype`).
    (spacing_ratio, min_spacing, max_spacing, smoothing_length_factor, reference_density,
     max_mass_factor,
     min_mass_factor) = promote(spacing_ratio, min_spacing, max_spacing,
                                smoothing_length_factor, reference_density,
                                max_mass_factor, min_mass_factor)

    return ParticleRefinement(spacing_ratio, min_spacing, max_spacing,
                              smoothing_length_factor, reference_density,
                              refinement_criteria, splitting_pattern, max_mass_factor,
                              min_mass_factor, refinement_shifting)
end

# Convert all values to the element type of the fluid system. Otherwise, a `Float64`
# refinement would turn the computations of a `Float32` system into `Float64` computations,
# which are slow or not supported on GPUs.
convert_refinement_eltype(::Nothing, ELTYPE) = nothing

function convert_refinement_eltype(refinement::ParticleRefinement, ELTYPE)
    (; spacing_ratio, min_spacing, max_spacing, smoothing_length_factor,
     reference_density, refinement_criteria, splitting_pattern, max_mass_factor,
     min_mass_factor, refinement_shifting) = refinement

    return ParticleRefinement(convert(ELTYPE, spacing_ratio), convert(ELTYPE, min_spacing),
                              convert(ELTYPE, max_spacing),
                              convert(ELTYPE, smoothing_length_factor),
                              convert(ELTYPE, reference_density), refinement_criteria,
                              convert_splitting_eltype(splitting_pattern, ELTYPE),
                              convert(ELTYPE, max_mass_factor),
                              convert(ELTYPE, min_mass_factor), refinement_shifting)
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
# and one value per particle with refinement.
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

create_cache_refinement(initial_condition, ::Nothing) = (;)

function create_cache_refinement(initial_condition, refinement)
    (; reference_density) = refinement
    n_particles = nparticles(initial_condition)
    NDIMS = ndims(initial_condition)
    ELTYPE = eltype(initial_condition)

    # The target spacing persists between refinement calls (see `update_target_spacing!`).
    # Initialize it with the spacing that corresponds to the initial mass.
    # TODO: A buffer particle keeps the target spacing of its slot when it is activated.
    # Splitting sets the target spacing of its new particles (#1386). Open boundaries, which
    # also activate particles, are rejected with particle refinement until #1390, which
    # sets the target spacing of an entering particle from its mass.
    # The refinement has the element type of the fluid system, while the initial condition
    # can be `Float64`. `root_ndims` keeps the element type (`^` with `1 / ndims` would
    # give `Float64` on the CPU).
    volume = convert.(typeof(reference_density), initial_condition.mass) ./
             reference_density
    target_spacing = root_ndims.(volume, Val(NDIMS))
    target_spacing_tmp = similar(target_spacing)

    # Particles whose target spacing was set by a criterion in this refinement call.
    # Use `zeros(Bool, n)` instead of `falses(n)`, since writing to a `BitVector`
    # is not thread-safe.
    is_fixed = zeros(Bool, n_particles)

    # Particles that are split in this refinement call
    split_candidate = zeros(Bool, n_particles)

    # The merge partner of each particle in the current merge round, 0 without a partner
    merge_partner = zeros(Int, n_particles)

    # The particles that merge with their partner in this round (the one with the smaller
    # index of each pair)
    merge_pair = zeros(Bool, n_particles)

    # Shifting after splitting and merging (see `shift_particles!`).
    # Vectors are stored as flat vectors with `NDIMS` entries per particle.

    # The shift of the current iteration
    shift = zeros(ELTYPE, NDIMS * n_particles)
    # The sum of the shifts of all iterations
    total_shift = zeros(ELTYPE, NDIMS * n_particles)
    # The shift of the current iteration divided by the smoothing length
    relative_shift = zeros(ELTYPE, n_particles)

    # The corrections of the particle properties after shifting (Eq. 37)
    velocity_correction = zeros(ELTYPE, NDIMS * n_particles)
    pressure_correction = zeros(ELTYPE, n_particles)
    density_correction = zeros(ELTYPE, n_particles)

    return (; target_spacing, target_spacing_tmp, is_fixed, split_candidate, merge_partner,
            merge_pair, shift, total_shift, relative_shift, velocity_correction,
            pressure_correction, density_correction)
end

resize_cache_refinement!(cache, ::Nothing, system, n, spacing) = cache

# The new particles get the target spacing `spacing`
function resize_cache_refinement!(cache, refinement, system, n, spacing)
    (; target_spacing, target_spacing_tmp, is_fixed, split_candidate, merge_partner,
     merge_pair, shift, total_shift, relative_shift, velocity_correction,
     pressure_correction, density_correction) = cache
    ELTYPE = eltype(target_spacing)
    NDIMS = ndims(system)

    resize_and_fill!(target_spacing, n, spacing)
    resize_and_fill!(target_spacing_tmp, n, spacing)
    resize_and_fill!(is_fixed, n, false)
    resize_and_fill!(split_candidate, n, false)
    resize_and_fill!(merge_partner, n, 0)
    resize_and_fill!(merge_pair, n, false)

    resize_and_fill!(shift, NDIMS * n, zero(ELTYPE))
    resize_and_fill!(total_shift, NDIMS * n, zero(ELTYPE))
    resize_and_fill!(relative_shift, n, zero(ELTYPE))
    resize_and_fill!(velocity_correction, NDIMS * n, zero(ELTYPE))
    resize_and_fill!(pressure_correction, n, zero(ELTYPE))
    resize_and_fill!(density_correction, n, zero(ELTYPE))

    return cache
end

# The mass that corresponds to the target spacing of `particle`
@propagate_inbounds function reference_mass(system, particle)
    (; reference_density) = get_refinement(system)

    return reference_density * system.cache.target_spacing[particle]^ndims(system)
end

include("refinement_criteria.jl")
include("spacing.jl")
include("split_pattern.jl")
include("splitting.jl")
include("merging.jl")
include("shifting.jl")
include("resize.jl")
