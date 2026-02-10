# ProteinMPNN.jl

`ProteinMPNN.jl` is a Julia port of ProteinMPNN with a strict numerical-parity
focus against the ColabDesign JAX implementation.

The package is designed around two goals:

- parity and reproducibility against Python/JAX,
- a Julia-native user API for clean, explicit control over protein design.

## Installation

```julia
using Pkg
Pkg.add(url = "https://github.com/MurrellLab/ProteinMPNN.jl")
```

## Quick Start

```julia
using ProteinMPNN

# Download/load default checkpoint (vanilla, v_48_020).
model = mk_mpnn_model()

# Parse structure and cache prepared inputs on the model.
prep_inputs(model; pdb_filename = "example.pdb", chain = "A")

# Sample 10 sequences.
out = sample_parallel(model; batch = 10, temperature = 0.1)
out.seq
```

## Core User API

### 1) Model + weights

```julia
model = mk_mpnn_model(
    family = :vanilla,     # :vanilla, :soluble, :ca
    model_name = "v_48_020",
)
```

Weights are fetched from Hugging Face through `HuggingFaceApi.jl` and cached
locally by that package.

### 2) Structure preparation

```julia
prepared = prep_inputs(
    model;
    pdb_filename = "example.pdb",
    chain = "A",
    ignore_missing = true,
)
```

### 3) Sampling and scoring

```julia
samples = sample_parallel(model; batch = 10, temperature = 0.1)

native = score(model; S = prepared.S)
logits = get_logits(model; seq = "ACDEFGHIKLMNPQRSTVWY")
unconditional = get_unconditional_logits(model)
```

Custom logits-to-AA control:

```julia
selector = (position, logits_af) -> AF_ALPHABET[argmax(view(logits_af, 1:20))]
samples = sample_parallel(model; batch = 10, temperature = 0.1, aa_selector = selector)
```

You can also pass a richer callback `ctx::SamplingStepContext` for advanced
policies (product-of-experts, top-k/nucleus, external model fusion).

### 4) Design controls

```julia
spec = make_design_spec(
    prepared;
    fixed = "A10,A11,A100A",
    numbering = :pdb,
    tied = [[25, 40], [26, 41]],
    global_bias = fill(0.1f0, 20),
    exclude_aa = "C",
)

out = sample_parallel(model; design = spec, batch = 8, temperature = 0.1)
```

### 5) Cross-target tied design

```julia
inp1 = prep_inputs(; pdb_filename = "state1.pdb", chain = "A")
inp2 = prep_inputs(; pdb_filename = "state2.pdb", chain = "A")

joint = sample_parallel_joint(
    model;
    inputs = [inp1, inp2],
    labels = ["state1", "state2"],
    tied_groups = [[(1, 35), (2, 52)]],
    batch = 4,
    temperature = 0.1,
)
```

## Numbering Modes

Selectors and range controls support:

- `:pdb` for PDB residue numbering with insertion codes (`A100A`),
- `:chain` for contiguous per-chain indices (`A:1-120`),
- `:global` for concatenated positions across selected chains.

## Full Documentation

A full multi-page docs set is in [`docs/src`](docs/src):

- [Overview](docs/src/index.md)
- [Getting Started](docs/src/getting_started.md)
- [Weights and Checkpoints](docs/src/weights.md)
- [PDB Parsing and `prep_inputs`](docs/src/prep_inputs.md)
- [Sampling and Scoring](docs/src/sampling.md)
- [Design Controls](docs/src/design_controls.md)
- [Joint / Multi-Target Design](docs/src/joint_design.md)
- [Parity, AD, and GPU Notes](docs/src/parity_and_ad.md)
- [Architecture and Module Layout](docs/src/architecture.md)
- [API Reference](docs/src/api_reference.md)
- [Troubleshooting](docs/src/troubleshooting.md)

Build docs locally:

```bash
julia docs/make.jl
```

## Notes

- Default Hugging Face repo: `MurrellLab/ProteinMPNN.jl`
- Default revision: `main`
- Alias `:orig` / `:original` maps to `:vanilla`
