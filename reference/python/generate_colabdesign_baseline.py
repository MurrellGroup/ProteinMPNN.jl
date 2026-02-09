#!/usr/bin/env python3
"""Generate deterministic CPU baselines from ColabDesign ProteinMPNN."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")


def _weight_file(model_name: str, weights: str) -> Path:
    if weights == "original":
        from colabdesign.mpnn.weights import __file__ as w_init
    elif weights == "soluble":
        from colabdesign.mpnn.weights_soluble import __file__ as w_init
    else:
        raise ValueError(f"Unknown weights value: {weights}")
    return Path(w_init).resolve().parent / f"{model_name}.pkl"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_list(x):
    try:
        return x.tolist()
    except AttributeError:
        return x


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pdb",
        type=Path,
        default=Path(
            "/Users/benmurrell/JuliaM3/ProteinMPNNJuliaPort/ColabDesign/mpnn/pdb/1O91.pdb"
        ),
    )
    parser.add_argument("--chain", default="A")
    parser.add_argument("--model-name", default="v_48_020")
    parser.add_argument("--weights", choices=["original", "soluble"], default="original")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=Path(
            "/Users/benmurrell/JuliaM3/ProteinMPNNJuliaPort/ProteinMPNN.jl/reference/baselines/1O91_chainA_seed0_batch2_temp0p1"
        ),
    )
    args = parser.parse_args()

    # Avoid matplotlib trying to write to non-writable home cache.
    mpldir = Path("/tmp/proteinmpnn_mplconfig")
    mpldir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpldir))

    import jax
    import numpy as np
    from colabdesign.mpnn import mk_mpnn_model

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)

    model = mk_mpnn_model(
        model_name=args.model_name,
        seed=args.seed,
        weights=args.weights,
    )
    model.prep_inputs(
        pdb_filename=str(args.pdb),
        chain=args.chain,
        verbose=False,
    )

    native = model.score()
    sampled = model.sample_parallel(
        batch=args.batch,
        temperature=args.temperature,
        rescore=True,
    )
    unconditional_logits = model.get_unconditional_logits()

    data = {
        "inputs_X": np.asarray(model._inputs["X"]),
        "inputs_mask": np.asarray(model._inputs["mask"]),
        "inputs_S": np.asarray(model._inputs["S"]),
        "inputs_residue_idx": np.asarray(model._inputs["residue_idx"]),
        "inputs_chain_idx": np.asarray(model._inputs["chain_idx"]),
        "inputs_lengths": np.asarray(model._inputs["lengths"]),
        "inputs_bias": np.asarray(model._inputs["bias"]),
        "native_logits": np.asarray(native["logits"]),
        "native_score": np.asarray(native["score"]),
        "native_seqid": np.asarray(native["seqid"]),
        "sample_S": np.asarray(sampled["S"]),
        "sample_logits": np.asarray(sampled["logits"]),
        "sample_decoding_order": np.asarray(sampled["decoding_order"]),
        "sample_score": np.asarray(sampled["score"]),
        "sample_seqid": np.asarray(sampled["seqid"]),
        "unconditional_logits": np.asarray(unconditional_logits),
    }
    np.savez(args.output_prefix.with_suffix(".npz"), **data)

    weight_path = _weight_file(args.model_name, args.weights)
    metadata = {
        "jax_version": jax.__version__,
        "backend": jax.default_backend(),
        "seed": args.seed,
        "temperature": args.temperature,
        "batch": args.batch,
        "model_name": args.model_name,
        "weights": args.weights,
        "weights_path": str(weight_path),
        "weights_sha256": _sha256(weight_path),
        "pdb_path": str(args.pdb),
        "chain": args.chain,
        "sample_seq": [str(x) for x in _to_list(sampled["seq"])],
        "native_score": _to_list(np.asarray(native["score"])),
        "sample_score": _to_list(np.asarray(sampled["score"])),
        "sample_seqid": _to_list(np.asarray(sampled["seqid"])),
    }
    args.output_prefix.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print(f"Saved {args.output_prefix.with_suffix('.npz')}")
    print(f"Saved {args.output_prefix.with_suffix('.json')}")
    print(f"JAX backend: {jax.default_backend()}")


if __name__ == "__main__":
    main()
