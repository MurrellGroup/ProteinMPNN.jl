# ProteinMPNN.jl

`ProteinMPNN.jl` is a Julia port of ProteinMPNN with parity-driven behavior
against the ColabDesign JAX reference and a clean Julia API for structure-based
sequence design.

## Quick Start

```julia
using ProteinMPNN

model = mk_mpnn_model()
prep_inputs(model; pdb_filename = "example.pdb", chain = "A")
out = sample_parallel(model; batch = 10, temperature = 0.1)
out.seq
```

## Documentation Map

- [Getting Started](getting_started.md)
  - install, initialize model, first sample.
- [Weights and Checkpoints](weights.md)
  - Hugging Face integration, families, local cache behavior.
- [PDB Parsing and `prep_inputs`](prep_inputs.md)
  - chain selection, missing residues, numbering and insertion codes.
- [Sampling and Scoring](sampling.md)
  - sampling modes, scoring modes, output fields, `rescore` behavior.
- [Design Controls](design_controls.md)
  - fixed/designable/tied controls, selectors, AA bias and exclusions.
- [Joint Multi-Target Design](joint_design.md)
  - tie residues across different structures.
- [Parity, AD, and GPU Notes](parity_and_ad.md)
  - parity strategy, backward checks, AD-safe and CUDA-safe paths.
- [Architecture](architecture.md)
  - module-level structure and data flow.
- [API Reference](api_reference.md)
  - signatures and expected argument types for user-facing functions.
- [Troubleshooting](troubleshooting.md)
  - common errors and how to fix them.

## Project Priorities

- Numerical parity against reference implementation.
- Reproducible design behavior across runs with controlled RNG.
- Julia-native ergonomics without sacrificing compatibility with Python-style
  selector specs.
- Lightweight graph codepath with no dependency on Julia GNN frameworks.
