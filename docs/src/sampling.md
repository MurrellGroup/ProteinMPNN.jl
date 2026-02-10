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
    aa_selector = nothing,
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

## External AA Selection Hook (`aa_selector`)

You can override the final logits-to-amino-acid decision with `aa_selector`.
This enables:

- custom sampling policies (top-k, nucleus, tempered choices),
- product-of-experts style fusion with external sequence models,
- arbitrary user-defined token selection logic.

Two callback signatures are supported:

1. Minimal callback:

```julia
aa_selector(position::Int, logits_af::AbstractVector)
```

2. Full context callback:

```julia
aa_selector(ctx::SamplingStepContext)
```

`SamplingStepContext` fields:

- `step`: decode step index,
- `position`: first active position for the step,
- `positions`: all active positions for the step (length > 1 for tied groups),
- `logits_mpnn`: step logits in internal MPNN alphabet order (length 21),
- `logits_af`: same logits in AF alphabet order (length 21),
- `logits_mpnn_per_position`: per-position logits (rows = active positions),
- `logits_af_per_position`: same per-position logits in AF order,
- `temperature`: sampling temperature for the step,
- `tied`: whether this step decodes a tied group,
- `rng`: RNG used for this sample.

Return value must be one amino-acid choice:

- `Int` in `1:20` (MPNN internal index),
- `Char` one-letter AA code,
- one-letter `String`/`Symbol`.

`X` / index 21 is intentionally rejected in this API.

### Example: custom top-k sampling

```julia
using Random

function topk_selector(ctx::SamplingStepContext; k::Int = 5)
    logits = copy(view(ctx.logits_af, 1:20))
    perm = sortperm(logits; rev = true)
    keep = perm[1:min(k, length(perm))]
    probs = exp.(logits[keep] .- maximum(logits[keep]))
    probs ./= sum(probs)
    u = rand(ctx.rng)
    c = 0.0f0
    for (j, p) in pairs(probs)
        c += p
        if u <= c
            return AF_ALPHABET[keep[j]]
        end
    end
    return AF_ALPHABET[keep[end]]
end
```

### Example: product-of-experts fusion

```julia
# ext_logits_fn(position) should return AF-order logits length 20.
function poe_selector(ext_logits_fn, alpha::Float32)
    return function (position, logits_af)
        mpnn = Float32.(view(logits_af, 1:20))
        ext = Float32.(ext_logits_fn(position))
        fused = mpnn .+ alpha .* ext
        return AF_ALPHABET[argmax(fused)]
    end
end
```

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
