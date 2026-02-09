# ProteinMPNN.jl Roadmap

## Goal

Create a clean, modular Julia implementation of ProteinMPNN with numerical
parity to ColabDesign JAX ProteinMPNN on CPU.

## Frozen reference

- Repository: ColabDesign (`e31a56fe1d9b4de25c8697f3a28b75892941cc72`)
- Weight file: `v_48_020.pkl`
- Weight SHA256: `993194d9cbe9334f6c2c81bddeb1404ea831711bca8e38b591b4116060484ac3`
- Runtime: CPU JAX (`JAX_PLATFORM_NAME=cpu`)

## Milestones

1. Reference harness and parity fixtures
   - Generate deterministic baselines (`reference/python/generate_colabdesign_baseline.py`).
   - Add multiple fixtures: monomer, multichain, tied decoding, fixed positions.
   - Store fixtures as `.npz` + metadata `.json`.

2. `FuxGNN.jl` lightweight graph core
   - Implement source/target edge-index based message passing primitives.
   - Implement dependency-free scatter/gather operations.
   - Add unit tests for shape, dtype, and determinism.

3. `ProteinMPNN.jl` data pipeline
   - PDB to tensors (`X`, `mask`, `residue_idx`, `chain_idx`, `lengths`, `bias`).
   - Amino-acid alphabet mapping parity (`_aa_convert` equivalent).
   - Input prep options parity (`chain`, `fix_pos`, `rm_aa`, `homooligomer`).

4. `ProteinMPNN.jl` model core
   - Port positional and edge feature construction.
   - Port encoder/decoder layers and update equations exactly.
   - Port autoregressive sampling and scoring code paths.

5. Parity and test matrix
   - Layerwise parity checks against saved JAX tensors.
   - End-to-end parity checks for `score`, `sample_parallel`, unconditional logits.
   - Tolerances: exact integer parity for argmax outputs and tight float tolerances for logits.

6. Package hardening
   - Public API mirroring core Python methods.
   - CI for deterministic CPU test suite.
   - Documentation and examples.

## Immediate next implementation slice

1. Initialize `FuxGNN.jl` with edge index, gather, and scatter primitives.
2. Set up `ProteinMPNN.jl` package skeleton with basic tensor and alphabet utilities.
3. Add a Julia test that loads the generated `.npz` baseline and validates preprocessing parity.
