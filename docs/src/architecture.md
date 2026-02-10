# Architecture and Module Layout

## Design principles

- Keep graph operations lightweight and explicit.
- Separate high-level UX APIs from low-level kernels.
- Maintain parity-first testability with deterministic fixtures.

## Module map

- `alphabet.jl`: AA alphabets, one-hot conversion, ordering conversion.
- `inputs.jl`: helper utilities for chain indices and baseline bias setup.
- `pdb_prep.jl`: PDB parsing, residue metadata, `prep_inputs`.
- `design_controls.jl`: selectors, numbering resolution, design-spec building.
- `weights_hf.jl`: Hugging Face file discovery/download.
- `safetensors_io.jl`: safetensors loading.
- `features.jl`: geometric feature construction.
- `graph_utils.jl`: edge indexing, AR masks, gather helpers.
- `nn_ops.jl`: linear, layernorm, and shared numerical ops.
- `model_blocks.jl`: parameter structs for layer blocks.
- `encoder.jl`: encoder layer and stack forward.
- `decoder.jl`: decoder layer and unconditional decode path.
- `model.jl`: top-level `ProteinMPNNParams`, conditional/unconditional logits.
- `model_api.jl`: model constructor + weight-to-params mapping.
- `sampling.jl`: sampling/score APIs and high-level workflow.
- `joint_design.jl`: multi-target concatenation and cross-target tying.
- `ad_zygote.jl`: AD-friendly variants for Zygote/CUDA workflows.

## High-level data flow

1. `prep_inputs` parses structure and produces packed tensors.
2. `raw_edge_features` builds neighborhood and RBF/positional features.
3. encoder computes structural context states.
4. decoder performs AR update conditioned on prior sequence states.
5. logits are converted back to AF alphabet ordering for user-facing outputs.

## Fast path vs AD path

- Fast path in sampling code uses preallocation/in-place updates for throughput.
- AD path prioritizes differentiability and GPU compatibility.
- Tests assert close parity between both paths.

## Extension points

- new checkpoint families via Hugging Face folder mapping,
- additional design constraints via `make_design_spec` composition,
- alternate scoring routines via `score_logits` wrappers.
