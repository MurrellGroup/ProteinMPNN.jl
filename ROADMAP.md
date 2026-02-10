# ProteinMPNN.jl Roadmap

## Goal

Maintain a clean, modular Julia implementation of ProteinMPNN with strong
numerical parity against the ColabDesign/JAX reference and no runtime Python
dependencies for testing.

## Current testing contract

- Reference fixtures are stored under `reference/baselines`.
- Julia-only parity and regression tests are authoritative (`Pkg.test()`).
- Backward checks (Zygote vs JAX-derived fixture gradients) are included in the
  Julia test suite.

## Near-term priorities

1. Keep API surface clean and Julia-native while preserving Python-style control
   compatibility where useful.
2. Continue expanding regression coverage for sampling behavior (guided
   selection, tied decoding, scoring consistency).
3. Preserve type stability and CPU performance in fast sampling path while
   keeping AD/GPU-friendly paths correct.
4. Keep docs synchronized with behavior and provide user-level design recipes
   (biasing, constraints, external-guided sampling).

## Ongoing quality gates

- `julia --project -e 'using Pkg; Pkg.test()'` passes.
- Docs build succeeds with `julia docs/make.jl`.
- New behavior additions include deterministic regression checks.
