# PDB Parsing and prep_inputs

## Main entrypoint

```julia
prepared = prep_inputs(
    model;
    pdb_filename = "example.pdb",
    chain = "A",
    homooligomer = false,
    ignore_missing = true,
    fix_pos = nothing,
    fix_numbering = :pdb,
    inverse = false,
    rm_aa = nothing,
)
```

A no-model variant is also available:

```julia
prepared = prep_inputs(; pdb_filename = "example.pdb", chain = "A")
```

## What gets produced

`PreparedMPNNInputs` includes:

- `X`: backbone coordinates `(L, 4, 3)` for N/CA/C/O,
- `mask`: residue mask,
- `S`: native amino-acid indices,
- `residue_idx`, `chain_idx`, `lengths`,
- `bias`: initial per-position logits bias matrix,
- `fix_pos`: fixed residues (if requested),
- `pdb`: full prepared PDB payload with metadata (`residue`, `chain`, `icode`,
  `chain_pos`).

## Missing residues

Behavior is controlled by `ignore_missing`:

- `ignore_missing = true`:
  - residues failing backbone-presence filter are removed.
  - output length shrinks to only resolvable residues.
- `ignore_missing = false`:
  - residues are scattered onto a contiguous per-chain index lattice,
  - missing locations are preserved as gaps with placeholder values.

This mirrors the reference behavior where you can either drop unresolved sites or
preserve chain-local numbering layout.

## Chain handling

`chain` accepts:

- single chain id string (`"A"`),
- comma-separated chain string (`"A,B"`),
- vector of chain identifiers.

`lengths` and `chain_idx` are derived from chain selection and determine
multi-chain concatenation order.

## Numbering and insertion codes

PDB residue identity is tracked as `(chain, resseq, icode)`:

- `A100`, `A100A`, and `A100B` are distinct residues,
- selectors can target insertion-coded residues explicitly.

`fix_pos` string parsing honors `fix_numbering`:

- `:pdb` for PDB labels (with insertion codes),
- `:chain` for per-chain contiguous indices.

## Native bias and residue exclusions

`rm_aa` lets you exclude amino acids globally at preprocessing time. More detailed
bias controls are described in [Design Controls](design_controls.md).
