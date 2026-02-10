# ProteinMPNN.jl

Julia port of ProteinMPNN with a strict numerical-parity target against the
JAX ColabDesign implementation.

## Current status

- JAX ColabDesign reference is installed locally.
- CPU-only reference inference is validated.
- A reproducible baseline generator is available at
  `reference/python/generate_colabdesign_baseline.py`.
- `ProteinMPNN.jl` package skeleton is in place with:
  - alphabet conversion parity utilities (`aa_convert`)
  - input helpers (`chain_index_from_lengths`, `make_bias`)
  - baseline fixture loading (`load_baseline_npz`)
- Feature/encoder/decoder parity blocks are implemented and tested against
  dumped ColabDesign intermediates:
  - raw edge feature construction
  - edge projection + layernorm + `W_e`
  - encoder layer/stack forward
  - unconditional decoder stack forward
- End-to-end parity checks are in place for:
  - conditional `score` logits vs ColabDesign/JAX
  - unconditional logits (`ar_mask = 0`) vs ColabDesign/JAX
  - controlled autoregressive sampling with fixed gumbel noise
- Julia tests validate baseline fixture compatibility.

## Local reference setup

From the workspace root (the directory containing `ProteinMPNN.jl` and `ColabDesign`):

```bash
/opt/homebrew/bin/python3.11 -m venv .venv311
source .venv311/bin/activate
pip install -e ./ColabDesign
```

Generate a deterministic baseline artifact:

```bash
source .venv311/bin/activate
python ProteinMPNN.jl/reference/python/generate_colabdesign_baseline.py
```

Outputs are written to:

- `reference/baselines/1O91_chainA_seed0_batch2_temp0p1.npz`
- `reference/baselines/1O91_chainA_seed0_batch2_temp0p1.json`

Run Julia tests:

```bash
cd ProteinMPNN.jl
julia --project -e 'using Pkg; Pkg.test()'
```

## Hugging Face weights

`ProteinMPNN.jl` can now pull model artifacts directly from
[`MurrellLab/ProteinMPNN.jl`](https://huggingface.co/MurrellLab/ProteinMPNN.jl)
using `HuggingFaceApi.jl` (with cache managed by that package).

Example REPL usage:

```julia
using ProteinMPNN

# List all available safetensor files in the model repo.
files = list_hf_weight_files()

# Download a specific checkpoint.
weight_path = download_hf_weights(family = :vanilla, model_name = "v_48_020")

# Download checkpoint plus manifest/license sidecars.
bundle = download_hf_weight_bundle(family = :soluble, model_name = "v_48_030")
@show bundle.weight_path bundle.manifest_path bundle.license_path
```

Model-construction API (weights download + safetensors parsing):

```julia
using ProteinMPNN

mpnn_model = mk_mpnn_model()  # defaults to vanilla v_48_020 from MurrellLab/ProteinMPNN.jl
@show mpnn_model.weight_path
@show mpnn_model.params.k_neighbors
```

Structure prep + sampling/score API:

```julia
using ProteinMPNN

mpnn_model = mk_mpnn_model()

# Parses PDB and caches prepared inputs on the model.
prep_inputs(
    mpnn_model;
    pdb_filename = "/absolute/path/to/example.pdb",
    chain = "A",
    ignore_missing = true,
)

# Parallel autoregressive sampling (returns seq/logits/score/seqid).
samples = sample_parallel(mpnn_model; batch = 10, temperature = 0.1)
@show samples.seq

# Conditional score on native sequence (or pass seq="...").
native = score(mpnn_model; S = mpnn_model.prepared_inputs.S)
@show native.score native.seqid

# Unconditional logits (ar_mask = 0).
u_logits = get_unconditional_logits(mpnn_model)
@show size(u_logits)
```

Design-control API (Julia-native + Python-style selectors):

```julia
using ProteinMPNN

mpnn_model = mk_mpnn_model()
prep_inputs(mpnn_model; pdb_filename = "/abs/path/example.pdb", chain = "A", ignore_missing = true)

# Build a design spec:
# - fix residues by PDB numbering (supports insertion codes, e.g. A100A)
# - tie residues by global positions
# - apply global/per-chain/per-position bias + AA exclusions
spec = make_design_spec(
    mpnn_model.prepared_inputs;
    fixed = "A10,A11,A100A",
    numbering = :pdb,
    tied = [[25, 40], [26, 41]],
    global_bias = fill(0.0f0, 20),
    chain_bias = Dict("A" => fill(0.2f0, 20)),
    exclude_aa = "C",
)

out = sample_parallel(mpnn_model; design = spec, batch = 8, temperature = 0.1)
```

Residue selector numbering modes:

- `numbering = :pdb`: PDB residue labels (e.g. `A100`, `A100A`, `A100B`, ranges like `A10-A20`)
- `numbering = :chain`: per-chain raw numbering (e.g. `A:1-30`)
- `numbering = :global`: concatenated global positions (1-based over all chains)

Cross-target tied design (two independent structures):

```julia
using ProteinMPNN

model = mk_mpnn_model()
inp1 = prep_inputs(; pdb_filename = "/abs/path/state1.pdb", chain = "A")
inp2 = prep_inputs(; pdb_filename = "/abs/path/state2.pdb", chain = "A")

# Tie residue 35 in target 1 to residue 52 in target 2.
joint = sample_parallel_joint(
    model;
    inputs = [inp1, inp2],
    labels = ["state1", "state2"],
    tied_groups = [[(1, 35), (2, 52)]],
    numbering = :global,
    batch = 4,
    temperature = 0.1,
)
```

Under the hood:

- `load_safetensors(path)` reads safetensors files via `SafeTensors.jl`.
- `params_from_safetensors(path)` maps checkpoint tensors to `ProteinMPNNParams`.
- `mk_mpnn_model(...)` pulls weights from Hugging Face and returns `ProteinMPNNModel`.

Default settings:

- `repo_id = "MurrellLab/ProteinMPNN.jl"`
- `revision = "main"`
- family aliases: `:vanilla` (also `:original`), `:soluble`, `:ca`

## Roadmap

Implementation plan is tracked in `ROADMAP.md`.
