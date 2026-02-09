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

From `/Users/benmurrell/JuliaM3/ProteinMPNNJuliaPort`:

```bash
/opt/homebrew/bin/python3.11 -m venv .venv311
source .venv311/bin/activate
pip install -e ./ColabDesign
```

Generate a deterministic baseline artifact:

```bash
source /Users/benmurrell/JuliaM3/ProteinMPNNJuliaPort/.venv311/bin/activate
python /Users/benmurrell/JuliaM3/ProteinMPNNJuliaPort/ProteinMPNN.jl/reference/python/generate_colabdesign_baseline.py
```

Outputs are written to:

- `reference/baselines/1O91_chainA_seed0_batch2_temp0p1.npz`
- `reference/baselines/1O91_chainA_seed0_batch2_temp0p1.json`

Run Julia tests:

```bash
cd /Users/benmurrell/JuliaM3/ProteinMPNNJuliaPort/ProteinMPNN.jl
julia --project -e 'using Pkg; Pkg.test()'
```

## Roadmap

Implementation plan is tracked in `ROADMAP.md`.
