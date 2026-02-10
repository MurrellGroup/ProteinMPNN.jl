# Joint Multi-Target Design

Use joint design when you want one sequence compatible with multiple structures
(states, conformations, targets).

## Main API

```julia
joint = sample_parallel_joint(
    model;
    inputs = [inp1, inp2],
    labels = ["state1", "state2"],
    tied_groups = [[(1, 35), (2, 52)]],
    numbering = :global,
    batch = 8,
    temperature = 0.1,
)
```

## How it works

1. `combine_prepared_inputs` concatenates prepared targets into one combined
   virtual system with coordinate shifts so graphs do not cross-connect.
2. tie groups are resolved from per-target selectors to combined global indices.
3. standard `sample_parallel` runs once on combined system.
4. outputs are split back into per-target views.

## Tie specification

`tied_groups` is a vector of groups, each group a vector of
`(target_index, selector)` tuples.

Example:

```julia
tied_groups = [
    [(1, chainnums(10, 15; chain = "A")), (2, chainnums(22, 27; chain = "A"))],
    [(1, 44), (2, 61)],
]
```

## Numbering in joint mode

`sample_parallel_joint` defaults to `numbering = :global` for tuple selectors.

- integer selector `35` means local global position 35 in that target,
- you can still pass string selectors or typed selectors with explicit
  numbering mode.

## Outputs

Returned named tuple fields:

- `combined`: full combined-system sample result,
- `per_target`: vector of per-target result tuples (`S`, `logits`, `seq`,
  `score`, `seqid`, `label`),
- `joint`: `JointPreparedInputs` metadata (offsets, labels, combined input).
