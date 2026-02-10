# Sampling and Scoring

## `sample_parallel`

```julia
out = sample_parallel(
    model;
    inputs = nothing,
    batch = 10,
    temperature = 0.1,
    rescore = false,
    decoding_order = nothing,
    design = nothing,
    fixed = nothing,
    designable = nothing,
    redesign_subseq = nothing,
    tied = nothing,
    numbering = :pdb,
    bias = nothing,
    global_bias = nothing,
    chain_bias = nothing,
    position_bias = nothing,
    exclude_aa = nothing,
    exclude_aa_chain = nothing,
    exclude_aa_pos = nothing,
    gumbel_noise = nothing,
    rng = Random.default_rng(),
)
```

### Output fields

- `seq`: sampled sequence strings,
- `S`: one-hot sampled sequences `(batch, L, 21)`,
- `logits`: AF-order logits `(batch, L, 21)`,
- `logits_internal`: model-order logits `(batch, L, 21)`,
- `score`: per-sample mean NLL,
- `seqid`: per-sample sequence identity to native,
- `decoding_order`: actual decode order used per sample.

## Sampling semantics

- Uses autoregressive decoding over selected positions.
- Supports tied groups (shared token choice across multiple residues).
- Non-designable residues are held fixed through decode-order and bias logic.
- If `rescore = true`, an additional conditional score pass is run after sampling.

## `rescore` explained

`rescore = false`:

- scores/logits are taken from the sampling-time decode trajectory.

`rescore = true`:

- package performs a clean conditional scoring pass on final sampled sequence,
- useful for stable comparable likelihood reporting across samples.

## `score`

```julia
result = score(
    model;
    inputs = nothing,
    seq = nothing,
    S = nothing,
    decoding_order = nothing,
    ar_mask = nothing,
)
```

Modes:

- no `seq`/`S`: unconditional score path,
- `seq` or `S`: conditional path using provided sequence.

## Convenience wrappers

- `get_logits(model; kwargs...)`
- `get_unconditional_logits(model; kwargs...)`

## Determinism and RNG

For reproducibility:

```julia
using Random
rng = MersenneTwister(42)
out = sample_parallel(model; batch = 8, rng = rng)
```

You can also pass explicit `gumbel_noise` for exact decode-noise replay.
