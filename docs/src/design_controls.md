# Design Controls

Design controls are centered around `make_design_spec` and selector resolution.

## High-level API

```julia
spec = make_design_spec(
    prepared;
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
)

out = sample_parallel(model; design = spec)
```

## Numbering modes

- `:pdb`: PDB residue numbering with insertion codes.
- `:chain`: contiguous numbering within each selected chain.
- `:global`: concatenated 1-based numbering across all selected chains.

## Selector types

`resolve_positions(inputs, selector; numbering = ...)` accepts:

- scalar integers,
- integer vectors,
- Julia ranges (`100:112`),
- selector strings (`"A10-A20"`, `"A:5-30"`, `"15-40"`),
- typed selectors:
  - `pdbnums(...)`
  - `chainnums(...)`
  - `globalnums(...)`
- nested vectors combining any of the above.

### Typed selector helpers

```julia
pdbnums("100A", "112"; chain = "A")
chainnums(10, 30; chain = "B")
globalnums(1, 40)
```

Validation is strict. Example invalid input:

```julia
chainnums("100A", "112"; chain = "A")
# throws ArgumentError
```

## Fixed vs designable

- `fixed`: directly marks residues that cannot change.
- `designable`: inverse-style control; non-selected residues become fixed.
- If both are given, explicit `fixed` is unioned in.

## Subsequence redesign

You can select redesignable positions by motif matching on native sequence.

Global motifs across each chain block:

```julia
redesign_subseq = ["RGG", "GSSS"]
```

Chain-local motifs:

```julia
redesign_subseq = [
    ("A", ["RGG", "GSSS"]),
    ("B", "NXS"),
]
```

## Tied residues

Examples:

```julia
tied = [[25, 40], [26, 41]]
```

or string form:

```julia
tied = "A10,A55;A11,A56"
```

Each tie-group is decoded jointly and shares the selected amino acid.

## Bias and exclusion controls

### Global bias

```julia
global_bias = fill(0.05f0, 20)
```

### Per-chain bias

```julia
chain_bias = Dict("A" => fill(0.2f0, 20), "B" => fill(-0.1f0, 20))
```

### Per-position bias matrix

```julia
position_bias = zeros(Float32, length(prepared.S), 20)
position_bias[15, :] .= -0.2f0
```

### Exclusions

```julia
exclude_aa = "C"
exclude_aa_chain = Dict("A" => "P")
exclude_aa_pos = Dict(globalnums(10, 12) => "W")
```

## Residue metadata table

Use `residue_table(prepared)` for an explicit index map:

- `chain`
- `chain_pos`
- `pdb_residue`
- `pdb_icode`

This is useful for inspecting exactly how selectors map to internal positions.
