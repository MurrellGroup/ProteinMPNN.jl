# API Reference

This page lists user-facing functions and common call patterns.

## Model and weights

```julia
mk_mpnn_model(; family=:vanilla, model_name="v_48_020", repo_id, revision,
              auth_token, local_files_only=false, k_neighbors=nothing)
```

```julia
list_hf_weight_files(; repo_id, revision, auth_token)
download_hf_file(filename; repo_id, revision, auth_token, local_files_only=false)
download_hf_weights(; family, model_name, repo_id, revision, auth_token, local_files_only=false)
download_hf_weight_bundle(; family, model_name, repo_id, revision, auth_token, local_files_only=false)
```

```julia
params_from_safetensors(path; k_neighbors=48)
load_safetensors(path)
```

## Input preparation

```julia
prep_inputs(model::ProteinMPNNModel; kwargs...)
prep_inputs(; pdb_filename, chain=nothing, homooligomer=false, ignore_missing=true,
            fix_pos=nothing, fix_numbering=:pdb, inverse=false, rm_aa=nothing)
```

## Sampling and scoring

```julia
sample_parallel(model; inputs=nothing, batch=10, temperature=0.1, rescore=false,
                decoding_order=nothing, design=nothing,
                fixed=nothing, designable=nothing, redesign_subseq=nothing,
                tied=nothing, numbering=:pdb,
                bias=nothing, global_bias=nothing, chain_bias=nothing,
                position_bias=nothing, exclude_aa=nothing,
                exclude_aa_chain=nothing, exclude_aa_pos=nothing,
                gumbel_noise=nothing, aa_selector=nothing, rng=Random.default_rng())
```

`aa_selector` may be either:

- `(position::Int, logits_af::AbstractVector) -> aa_choice`
- `(ctx::SamplingStepContext) -> aa_choice`

```julia
score(model; inputs=nothing, seq=nothing, S=nothing,
      decoding_order=nothing, ar_mask=nothing, rng=Random.default_rng())

get_logits(model; kwargs...)
get_unconditional_logits(model; inputs=nothing, kwargs...)
```

## Design controls

```julia
make_design_spec(inputs; fixed=nothing, designable=nothing, redesign_subseq=nothing,
                 tied=nothing, numbering=:pdb,
                 bias=nothing, global_bias=nothing, chain_bias=nothing,
                 position_bias=nothing, exclude_aa=nothing,
                 exclude_aa_chain=nothing, exclude_aa_pos=nothing)
```

```julia
residue_table(inputs)
resolve_positions(inputs, selector; numbering=:pdb, default_chain=nothing)
redesignable_from_subseq(inputs, spec)
```

Typed selector constructors:

```julia
pdbnums(a, b=a; chain=nothing)
chainnums(a, b=a; chain=nothing)
globalnums(a, b=a)
```

## Joint design

```julia
combine_prepared_inputs(inputs; labels=nothing, coordinate_shift=10_000.0)

sample_parallel_joint(model; inputs, labels=nothing, tied_groups=nothing,
                      numbering=:global, kwargs...)
```

## Low-level model

```julia
score_logits(params, X, mask, residue_idx, chain_idx;
             S=nothing, ar_mask=nothing, decoding_order=nothing)
```

For detailed argument semantics and examples, see topic pages in this docs set.
