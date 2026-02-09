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


def _get_ar_mask(jnp, order):
    order = order.flatten()
    L = order.shape[-1]
    tri = jnp.tri(L, k=-1)
    idx = order.argsort()
    return tri[idx, :][:, idx]


def _get_edge_idx(jax, jnp, X, mask, top_k: int, eps: float = 1e-6):
    mask_2D = mask[:, None] * mask[None, :]
    dX = X[None, :, :] - X[:, None, :]
    D = jnp.sqrt(jnp.square(dX).sum(-1) + eps)
    D_masked = jnp.where(mask_2D, D, D.max(-1, keepdims=True))
    k = min(top_k, X.shape[-2])
    return jax.lax.approx_min_k(D_masked, k, reduction_dimension=-1)[1]


def _rbf(jnp, D, count=16):
    D_min, D_max = 2.0, 22.0
    D_mu = jnp.linspace(D_min, D_max, count)
    D_sigma = (D_max - D_min) / count
    return jnp.exp(-((D[..., None] - D_mu) / D_sigma) ** 2)


def _get_rbf(jnp, A, B, E_idx):
    D = jnp.sqrt(jnp.square(A[:, None, :] - B[None, :, :]).sum(-1) + 1e-6)
    D_neighbors = jnp.take_along_axis(D, E_idx, 1)
    return _rbf(jnp, D_neighbors)


def _raw_feature_baseline(jax, jnp, I, top_k=30, max_relative_feature=32):
    X = I["X"]
    mask = I["mask"]
    residue_idx = I["residue_idx"]
    chain_idx = I["chain_idx"]

    # N, CA, C, O, Cb
    Y = jnp.swapaxes(X, 0, 1)
    if Y.shape[0] == 4:
        b, c = (Y[1] - Y[0]), (Y[2] - Y[1])
        Cb = -0.58273431 * jnp.cross(b, c) + 0.56802827 * b - 0.54067466 * c + Y[1]
        Y = jnp.concatenate([Y, Cb[None]], 0)

    E_idx = _get_edge_idx(jax, jnp, Y[1], mask, top_k=top_k)

    edges = jnp.array(
        [
            [1, 1],
            [0, 0],
            [2, 2],
            [3, 3],
            [4, 4],
            [1, 0],
            [1, 2],
            [1, 3],
            [1, 4],
            [0, 2],
            [0, 3],
            [0, 4],
            [4, 2],
            [4, 3],
            [3, 2],
            [0, 1],
            [2, 1],
            [3, 1],
            [4, 1],
            [2, 0],
            [3, 0],
            [4, 0],
            [2, 4],
            [3, 4],
            [2, 3],
        ]
    )
    RBF_all = jax.vmap(lambda x: _get_rbf(jnp, Y[x[0]], Y[x[1]], E_idx))(edges)
    RBF_all = RBF_all.transpose((1, 2, 0, 3))
    RBF_all = RBF_all.reshape(RBF_all.shape[:-2] + (-1,))

    offset = residue_idx[:, None] - residue_idx[None, :]
    offset_neighbors = jnp.take_along_axis(offset, E_idx, 1)

    chain_matches = (chain_idx[:, None] == chain_idx[None, :]).astype(int)
    chain_neighbors = jnp.take_along_axis(chain_matches, E_idx, 1)

    pos_bucket = (
        jnp.clip(offset_neighbors + max_relative_feature, 0, 2 * max_relative_feature)
        * chain_neighbors
        + (1 - chain_neighbors) * (2 * max_relative_feature + 1)
    )
    pos_onehot = jax.nn.one_hot(pos_bucket, 2 * max_relative_feature + 2)

    mask_2D = mask[:, None] * mask[None, :]
    mask_attend = jnp.take_along_axis(mask_2D, E_idx, 1)

    return {
        "raw_edge_idx": E_idx,
        "raw_rbf_all": RBF_all,
        "raw_offset_neighbors": offset_neighbors,
        "raw_chain_neighbors": chain_neighbors,
        "raw_positional_bucket": pos_bucket,
        "raw_positional_onehot": pos_onehot,
        "raw_mask_attend": mask_attend,
    }


def _linear_lastdim(jnp, x, w, b=None):
    y = jnp.tensordot(x, w, axes=1)
    if b is not None:
        y = y + b
    return y


def _layer_norm_lastdim(jnp, x, scale, offset, eps=1e-5):
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.mean(jnp.square(x - mean), axis=-1, keepdims=True)
    xhat = (x - mean) / jnp.sqrt(var + eps)
    return xhat * scale + offset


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
    import jax.numpy as jnp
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

    raw = _raw_feature_baseline(jax, jnp, model._inputs, top_k=30)
    decoding_order0 = jnp.asarray(sampled["decoding_order"])[0]
    ar_mask0 = _get_ar_mask(jnp, decoding_order0)
    ar_mask_attend0 = jnp.take_along_axis(ar_mask0, raw["raw_edge_idx"], 1)
    mask_bw0 = model._inputs["mask"][:, None] * ar_mask_attend0
    mask_fw0 = model._inputs["mask"][:, None] * (1 - ar_mask_attend0)

    # Parameter-backed feature projection path
    params = model._model.params
    pos_w = params["protein_mpnn/~/protein_features/~/positional_encodings/~/embedding_linear"]["w"]
    pos_b = params["protein_mpnn/~/protein_features/~/positional_encodings/~/embedding_linear"]["b"]
    edge_w = params["protein_mpnn/~/protein_features/~/edge_embedding"]["w"]
    norm_scale = params["protein_mpnn/~/protein_features/~/norm_edges"]["scale"]
    norm_offset = params["protein_mpnn/~/protein_features/~/norm_edges"]["offset"]
    W_e_w = params["protein_mpnn/~/W_e"]["w"]
    W_e_b = params["protein_mpnn/~/W_e"]["b"]

    E_positional = _linear_lastdim(jnp, raw["raw_positional_onehot"], pos_w, pos_b)
    E_concat = jnp.concatenate([E_positional, raw["raw_rbf_all"]], axis=-1)
    E_emb = _linear_lastdim(jnp, E_concat, edge_w, None)
    E_norm = _layer_norm_lastdim(jnp, E_emb, norm_scale, norm_offset, eps=1e-5)
    h_E0 = _linear_lastdim(jnp, E_norm, W_e_w, W_e_b)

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
        "raw_edge_idx": np.asarray(raw["raw_edge_idx"]),
        "raw_rbf_all": np.asarray(raw["raw_rbf_all"]),
        "raw_offset_neighbors": np.asarray(raw["raw_offset_neighbors"]),
        "raw_chain_neighbors": np.asarray(raw["raw_chain_neighbors"]),
        "raw_positional_bucket": np.asarray(raw["raw_positional_bucket"]),
        "raw_positional_onehot": np.asarray(raw["raw_positional_onehot"]),
        "raw_mask_attend": np.asarray(raw["raw_mask_attend"]),
        "raw_decoding_order0": np.asarray(decoding_order0),
        "raw_ar_mask0": np.asarray(ar_mask0),
        "raw_ar_mask_attend0": np.asarray(ar_mask_attend0),
        "raw_mask_bw0": np.asarray(mask_bw0),
        "raw_mask_fw0": np.asarray(mask_fw0),
        "raw_param_pos_w": np.asarray(pos_w),
        "raw_param_pos_b": np.asarray(pos_b),
        "raw_param_edge_w": np.asarray(edge_w),
        "raw_param_norm_scale": np.asarray(norm_scale),
        "raw_param_norm_offset": np.asarray(norm_offset),
        "raw_param_W_e_w": np.asarray(W_e_w),
        "raw_param_W_e_b": np.asarray(W_e_b),
        "raw_E_positional": np.asarray(E_positional),
        "raw_E_concat": np.asarray(E_concat),
        "raw_E_emb": np.asarray(E_emb),
        "raw_E_norm": np.asarray(E_norm),
        "raw_h_E0": np.asarray(h_E0),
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
