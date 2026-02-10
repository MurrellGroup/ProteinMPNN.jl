# Getting Started

## Install

```julia
using Pkg
Pkg.add(url = "https://github.com/MurrellLab/ProteinMPNN.jl")
```

## Load package

```julia
using ProteinMPNN
```

## Build a model

```julia
model = mk_mpnn_model()
```

This call:

- resolves weight family/model defaults,
- downloads checkpoint/manifest/license from Hugging Face,
- loads safetensors into `ProteinMPNNParams`.

## Prepare structure

```julia
prepared = prep_inputs(
    model;
    pdb_filename = "example.pdb",
    chain = "A",
    ignore_missing = true,
)
```

`prep_inputs(model; ...)` also stores `prepared` in `model.prepared_inputs`, so
later calls can omit `inputs`.

## Sample sequences

```julia
out = sample_parallel(model; batch = 10, temperature = 0.1)
out.seq
```

Key output fields from `sample_parallel`:

- `out.seq`: sampled sequence strings,
- `out.S`: one-hot sampled tokens `(batch, L, 21)`,
- `out.logits`: logits in AF alphabet order `(batch, L, 21)`,
- `out.score`: per-sample mean negative log-prob,
- `out.seqid`: per-sample sequence identity to native input.

## Score native or custom sequences

```julia
native = score(model; S = prepared.S)
custom = score(model; seq = "ACDEFGHIKLMNPQRSTVWY")
```

## Recommended workflow

1. Create one model per checkpoint.
2. Call `prep_inputs` each time you switch target structure.
3. Build explicit `DesignSpec` objects for non-trivial design constraints.
4. Save seeds and decode settings for reproducibility.
