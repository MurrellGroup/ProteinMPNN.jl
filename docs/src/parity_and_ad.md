# Parity, AD, and GPU Notes

## Parity strategy

The package validates parity against ColabDesign/JAX via saved fixtures in
`reference/baselines` and unit tests covering:

- feature construction,
- encoder/decoder intermediates,
- end-to-end score logits,
- controlled sampling with fixed noise,
- gradient checks against JAX references.

## Backward passes

AD-friendly forward implementations are provided for encoder/decoder operations
and validated against reference gradients.

Key tests include:

- forward parity between fast path and Zygote-friendly path,
- backward parity for selected parameter blocks against JAX baseline gradients.

## GPU friendliness

AD-oriented kernels are written to be CUDA-compatible:

- no required scalar indexing paths in CUDA execution mode,
- CUDA smoke tests run when `CUDA.jl` is available and functional.

The fast CPU sampling path remains separate and optimized for host performance.

## Practical guidance

- Use default fast API for CPU sequence generation.
- Use AD-friendly entrypoints when computing gradients.
- Run test suite after numerical/refactor changes:

```julia
using Pkg
Pkg.test()
```

## Known tolerance pattern

Parity tests use tight float tolerances (not bitwise equality) due to
cross-framework numeric differences in operation ordering and kernel details.
