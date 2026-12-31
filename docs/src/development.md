# [Development](@id development)

## Preview of the Documentation

To build the documentation, first instantiate the `docs` environment by running the
following command from the TrixiParticles.jl root directory:
```bash
julia --project=docs -e "using Pkg; Pkg.develop(PackageSpec(path=pwd())); Pkg.instantiate()"
```
You only need to run this command once. After that, maintain the `docs` environment
as described under [Installation](@ref installation-issues).

Once the `docs` environment is instantiated, build the documentation with the following
command (again from the TrixiParticles.jl root directory):
```bash
julia --project=docs --color=yes docs/make.jl
```
You can then open the generated files in `docs/build` in your web browser.
Alternatively, run
```bash
python3 -m http.server -d docs/build
```
and open `localhost:8000` in your web browser.

## Release Management

To create a new release for TrixiParticles.jl, perform the following steps:
1. Make sure that all PRs and changes that you want to go into the release are merged to
   `main` and that the latest commit on `main` has passed all CI tests.
2. Determine the currently released version of TrixiParticles.jl, e.g., on the
   [release page](https://github.com/trixi-framework/TrixiParticles.jl/releases). For this manual,
   we will assume that the latest release was `v0.2.3`.
3. Decide on the next version number. We follow [semantic versioning](https://semver.org/),
   thus each version is of the form `vX.Y.Z` where `X` is the major version, `Y` the minor
   version, and `Z` the patch version. In this manual, we assume that the major version is
   always `0`, thus the decision process on the new version is as follows:
   - If the new release contains *breaking changes* (i.e., user code might not work as
     before without modifications), increase the *minor* version by one and set the
     *patch* version to zero. In our example, the new version should thus be `v0.3.0`.
   - If the new release only contains minor modifications and/or bug fixes, the *minor*
     version is kept as-is and the *patch* version is increased by one. In our example, the
     new version should thus be `v0.2.4`.
4. Review and update the `NEWS.md` file to ensure all relevant changes, features, and bugfixes
   are documented for this release under the appropriate version header.
5. Edit the `version` string in the
   [`Project.toml`](https://github.com/trixi-framework/TrixiParticles.jl/blob/main/Project.toml)
   and set it to the new version. Push/merge this change to `main`.
6. Go to GitHub and add a comment to the commit that you would like to become the new
   release (typically this will be the commit where you just updated the version). You can
   comment on a commit by going to the
   [commit overview](https://github.com/trixi-framework/TrixiParticles.jl/commits/main/) and clicking
   on the title of the commit. The comment should contain the following text:
   ```
   @JuliaRegistrator register
   ```
7. Wait for the magic to happen! Specifically, JuliaRegistrator will create a new PR to the
   Julia registry with the new release information. After a grace period of ~15 minutes,
   this PR will be merged automatically. A short while after,
   [TagBot](https://github.com/trixi-framework/TrixiParticles.jl/blob/main/.github/workflows/TagBot.yml)
   will create a new release of TrixiParticles.jl in our GitHub repository.
8. Once the new release has been created, the new version can be obtained through the Julia
   package manager as usual.
9. To make sure people do not mistake the latest state of `main` as the latest release, we
   set the version in the `Project.toml` to a *development* version. The development version
   should be the latest released version, with the patch version incremented by one, and the
   `-dev` suffix added. For example, if you just released `v0.3.0`, the new development
   version should be `v0.3.1-dev`. If you just released `v0.2.4`, the new development
   version should be `v0.2.5-dev`.

## Coding conventions

TrixiParticles.jl mostly follows the
[SciMLStyle](https://github.com/SciML/SciMLStyle). In addition, follow these
project-specific conventions:

- Apply `JuliaFormatter@2.1.1` before opening a PR.
- Stay within the 92 character limit, also for comments and markdown (where practical).
- Use descriptive variable and function names, and avoid unclear abbreviations.
  For example, use `boundary_pressure` instead of `bnd_press`, and
  `kernel_gradient` instead of `ker_grad`.
  Standard SPH and time-integration notation is fine for local formula
  variables, e.g., `m_a`, `rho_b`, `v_ode`, and `u_ode`.
- Comments start uppercase and when they span multiple lines, they must end with a period.
- Error messages start lowercase and do not have a period unless they contain
  multiple sentences.
- Keep package-code imports centralized in `src/TrixiParticles.jl`.
  Use explicit import lists, and import the package module itself only when
  qualified calls like `Package.function` are needed.
- Add docstrings to public API functions and types. Start with a signature
  block, use `# Arguments`, `# Keywords`, and `# Examples` sections where
  applicable, and use `@doc raw"""..."""` for docstrings containing LaTeX or
  doctests. Very short docstrings don't require these sections.
- Do not add docstrings to non-exported internal functions and types. Use
  regular comments to explain their purpose and usage.
- When validating user input, use `throw(ArgumentError(...))`.
  Reserve `@assert` for internal invariants and states that should be impossible.
- Use `@inbounds` only on individual lines whose bounds are guaranteed.
  Do not mark full loops, blocks, or functions as `@inbounds`. See
  [Writing fast GPU code](@ref writing_fast_gpu_code) for more details.
- Use `NDIMS` for spatial-dimension type parameters and `ELTYPE` for numeric
  element-type parameters. Prefer accessors like `ndims(system)` and
  `eltype(system)` over dispatching with `where` clauses.
- For new user-facing types that will be shown in the summary output of the
  `InfoCallback`, implement compact `Base.show` output and rich `MIME"text/plain"`
  output with `summary_header`, `summary_line`, and `summary_footer`.

## [Writing GPU-compatible code](@id writing_gpu_code)

When implementing new functionality that should run on both CPUs and GPUs,
follow these rules:

1. Data structures must be generic and parametric.
   Do not hardcode concrete CPU array types like `Vector` or `Matrix` in fields.
   Use type parameters, so the same structure can store CPU arrays and GPU arrays.
2. Add an Adapt.jl rule in `src/general/gpu.jl`.
   Register the new type with `Adapt.@adapt_structure ...`, so `adapt` can recursively
   convert all arrays inside the structure to GPU arrays.
   This conversion is then applied automatically inside `semidiscretize`.
3. Use `@threaded` for all loops.
   Accessing GPU arrays inside regular loops is not allowed.
   With a GPU backend, `@threaded` loops are compiled to GPU kernels.
   For particle loops that reduce over the neighbors of each particle, use `foreach_point`
   with `mapreduce_neighbor` instead, which also runs on both CPUs and GPUs.
4. Write type-stable code and do not allocate inside `@threaded` loops.
   This is required for GPU kernels and is also essential for fast multithreaded CPU code.

## [Writing fast GPU code](@id writing_fast_gpu_code)

The following rules improve kernel performance and avoid common GPU pitfalls:

1. Avoid exceptions and bounds errors inside kernels.
   Perform all required checks before entering `@threaded` loops (that is, before GPU kernels).
   Then use `@inbounds` on individual lines inside the loop where bounds are guaranteed.
   In TrixiParticles.jl, we do not place `@inbounds` inside inner helper functions.
   Instead, mark helper functions with `@propagate_inbounds` so the line-level
   `@inbounds` is propagated.
2. Avoid implicit `Float64` literals in arithmetic.
   For example, prefer `x / 2` over `0.5 * x` so `Float32` simulations stay in `Float32`.
   Verify this with `@device_code`, or by confirming the kernel runs on an Apple GPU
   (most Apple GPUs do not support `Float64`).
3. Use `div_fast` in performance-critical divisions, but only after benchmarking (!).
   It can significantly speed up kernels, but should not be applied indiscriminately.
   When introducing `div_fast` in code, add a reference to [this section](@ref writing_fast_gpu_code)
   to document the rationale and benchmarking context, e.g., like so:
   ```julia
   # Since this is one of the most performance critical functions, using fast divisions
   # here gives a significant speedup on GPUs.
   # See the docs page "Development" for more details on `div_fast`.
   result = div_fast(dividend, divisor)
   ```
