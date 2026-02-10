# Troubleshooting

## `No prepared inputs are cached on model`

Cause:

- Calling `sample_parallel(model)` before `prep_inputs(model; ...)`.

Fix:

```julia
prep_inputs(model; pdb_filename = "example.pdb", chain = "A")
```

or pass `inputs = prepared` explicitly.

## `unknown weight family`

Cause:

- invalid `family` argument.

Fix:

Use one of `:vanilla`, `:soluble`, `:ca` (or aliases `:orig`, `:original`).

## `chainnums does not accept insertion-code style labels`

Cause:

- insertion-code PDB labels (e.g. `"100A"`) were passed to `chainnums`.

Fix:

- use `pdbnums("100A", "112"; chain="A")` for PDB numbering,
- or use integer-only chain numbering with `chainnums(100, 112; chain="A")`.

## Ambiguous PDB residue selector

Cause:

- selector omitted insertion code where multiple residues share same number.

Fix:

- provide explicit insertion code, e.g. `A100A` instead of `A100`.

## Sequence length mismatch in `score(...; seq=...)`

Cause:

- sequence length does not match designable/full expected length.

Fix:

- provide full length sequence,
- or provide sequence corresponding to designable subset only when fixed
  positions are active.

## Hugging Face download issues

Checks:

1. Verify internet access and repository visibility.
2. Provide token if needed (`auth_token = "hf_..."`).
3. Use `local_files_only = true` only when files are already cached.

## CUDA-related failures

Checks:

1. Ensure `CUDA.jl` is installed and functional.
2. Disable accidental scalar indexing in your own call path.
3. Run package tests to isolate parity vs CUDA runtime issues.
