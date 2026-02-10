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


def _gather_nodes(jnp, nodes, neighbor_idx):
    neighbors_flat = neighbor_idx.reshape((1, -1))
    neighbors_flat = jnp.tile(neighbors_flat[..., None], (1, 1, nodes.shape[-1]))
    neighbor_features = jnp.take_along_axis(nodes[None], neighbors_flat, axis=1)
    neighbor_features = neighbor_features.reshape((1,) + neighbor_idx.shape + (nodes.shape[-1],))
    return neighbor_features[0]


def _cat_neighbors_nodes(jnp, h_nodes, h_neighbors, E_idx):
    h_nodes_g = _gather_nodes(jnp, h_nodes, E_idx)
    return jnp.concatenate([h_neighbors, h_nodes_g], axis=-1)


def _gelu_exact(jax, x):
    return jax.nn.gelu(x, approximate=False)


def _positionwise_ff(jax, jnp, x, W_in_w, W_in_b, W_out_w, W_out_b):
    h = _linear_lastdim(jnp, x, W_in_w, W_in_b)
    h = _gelu_exact(jax, h)
    return _linear_lastdim(jnp, h, W_out_w, W_out_b)


def _enc_layer_forward(jax, jnp, h_V, h_E, E_idx, mask_V, mask_attend, P, scale=30.0):
    h_EV = _cat_neighbors_nodes(jnp, h_V, h_E, E_idx)
    h_V_expand = jnp.tile(h_V[:, None, :], (1, h_EV.shape[1], 1))
    h_EV = jnp.concatenate([h_V_expand, h_EV], axis=-1)

    h_message = _linear_lastdim(
        jnp,
        _gelu_exact(
            jax,
            _linear_lastdim(
                jnp,
                _gelu_exact(jax, _linear_lastdim(jnp, h_EV, P["W1_w"], P["W1_b"])),
                P["W2_w"],
                P["W2_b"],
            ),
        ),
        P["W3_w"],
        P["W3_b"],
    )
    h_message = mask_attend[..., None] * h_message
    dh = jnp.sum(h_message, axis=-2) / scale
    h_V = _layer_norm_lastdim(jnp, h_V + dh, P["norm1_scale"], P["norm1_offset"], eps=1e-5)

    dh2 = _positionwise_ff(jax, jnp, h_V, P["dense_in_w"], P["dense_in_b"], P["dense_out_w"], P["dense_out_b"])
    h_V = _layer_norm_lastdim(jnp, h_V + dh2, P["norm2_scale"], P["norm2_offset"], eps=1e-5)
    h_V = mask_V[:, None] * h_V

    h_EV2 = _cat_neighbors_nodes(jnp, h_V, h_E, E_idx)
    h_V_expand2 = jnp.tile(h_V[:, None, :], (1, h_EV2.shape[1], 1))
    h_EV2 = jnp.concatenate([h_V_expand2, h_EV2], axis=-1)
    h_message2 = _linear_lastdim(
        jnp,
        _gelu_exact(
            jax,
            _linear_lastdim(
                jnp,
                _gelu_exact(jax, _linear_lastdim(jnp, h_EV2, P["W11_w"], P["W11_b"])),
                P["W12_w"],
                P["W12_b"],
            ),
        ),
        P["W13_w"],
        P["W13_b"],
    )
    h_E = _layer_norm_lastdim(jnp, h_E + h_message2, P["norm3_scale"], P["norm3_offset"], eps=1e-5)
    return h_V, h_E


def _enc_params(params, layer_idx: int):
    module_prefix = "protein_mpnn/~/enc_layer" if layer_idx == 0 else f"protein_mpnn/~/enc_layer_{layer_idx}"
    layer_tag = f"enc{layer_idx}"
    return {
        "W1_w": params[f"{module_prefix}/~/{layer_tag}_W1"]["w"],
        "W1_b": params[f"{module_prefix}/~/{layer_tag}_W1"]["b"],
        "W2_w": params[f"{module_prefix}/~/{layer_tag}_W2"]["w"],
        "W2_b": params[f"{module_prefix}/~/{layer_tag}_W2"]["b"],
        "W3_w": params[f"{module_prefix}/~/{layer_tag}_W3"]["w"],
        "W3_b": params[f"{module_prefix}/~/{layer_tag}_W3"]["b"],
        "W11_w": params[f"{module_prefix}/~/{layer_tag}_W11"]["w"],
        "W11_b": params[f"{module_prefix}/~/{layer_tag}_W11"]["b"],
        "W12_w": params[f"{module_prefix}/~/{layer_tag}_W12"]["w"],
        "W12_b": params[f"{module_prefix}/~/{layer_tag}_W12"]["b"],
        "W13_w": params[f"{module_prefix}/~/{layer_tag}_W13"]["w"],
        "W13_b": params[f"{module_prefix}/~/{layer_tag}_W13"]["b"],
        "norm1_scale": params[f"{module_prefix}/~/{layer_tag}_norm1"]["scale"],
        "norm1_offset": params[f"{module_prefix}/~/{layer_tag}_norm1"]["offset"],
        "norm2_scale": params[f"{module_prefix}/~/{layer_tag}_norm2"]["scale"],
        "norm2_offset": params[f"{module_prefix}/~/{layer_tag}_norm2"]["offset"],
        "norm3_scale": params[f"{module_prefix}/~/{layer_tag}_norm3"]["scale"],
        "norm3_offset": params[f"{module_prefix}/~/{layer_tag}_norm3"]["offset"],
        "dense_in_w": params[f"{module_prefix}/~/position_wise_feed_forward/~/{layer_tag}_dense_W_in"]["w"],
        "dense_in_b": params[f"{module_prefix}/~/position_wise_feed_forward/~/{layer_tag}_dense_W_in"]["b"],
        "dense_out_w": params[f"{module_prefix}/~/position_wise_feed_forward/~/{layer_tag}_dense_W_out"]["w"],
        "dense_out_b": params[f"{module_prefix}/~/position_wise_feed_forward/~/{layer_tag}_dense_W_out"]["b"],
    }


def _dec_layer_forward(jax, jnp, h_V, h_E, mask_V, P, scale=30.0):
    h_V_expand = jnp.tile(h_V[:, None, :], (1, h_E.shape[-2], 1))
    h_EV = jnp.concatenate([h_V_expand, h_E], axis=-1)
    h_message = _linear_lastdim(
        jnp,
        _gelu_exact(
            jax,
            _linear_lastdim(
                jnp,
                _gelu_exact(jax, _linear_lastdim(jnp, h_EV, P["W1_w"], P["W1_b"])),
                P["W2_w"],
                P["W2_b"],
            ),
        ),
        P["W3_w"],
        P["W3_b"],
    )
    dh = jnp.sum(h_message, axis=-2) / scale
    h_V = _layer_norm_lastdim(jnp, h_V + dh, P["norm1_scale"], P["norm1_offset"], eps=1e-5)
    dh2 = _positionwise_ff(jax, jnp, h_V, P["dense_in_w"], P["dense_in_b"], P["dense_out_w"], P["dense_out_b"])
    h_V = _layer_norm_lastdim(jnp, h_V + dh2, P["norm2_scale"], P["norm2_offset"], eps=1e-5)
    h_V = mask_V[:, None] * h_V
    return h_V


def _dec_params(params, layer_idx: int):
    module_prefix = "protein_mpnn/~/dec_layer" if layer_idx == 0 else f"protein_mpnn/~/dec_layer_{layer_idx}"
    layer_tag = f"dec{layer_idx}"
    return {
        "W1_w": params[f"{module_prefix}/~/{layer_tag}_W1"]["w"],
        "W1_b": params[f"{module_prefix}/~/{layer_tag}_W1"]["b"],
        "W2_w": params[f"{module_prefix}/~/{layer_tag}_W2"]["w"],
        "W2_b": params[f"{module_prefix}/~/{layer_tag}_W2"]["b"],
        "W3_w": params[f"{module_prefix}/~/{layer_tag}_W3"]["w"],
        "W3_b": params[f"{module_prefix}/~/{layer_tag}_W3"]["b"],
        "norm1_scale": params[f"{module_prefix}/~/{layer_tag}_norm1"]["scale"],
        "norm1_offset": params[f"{module_prefix}/~/{layer_tag}_norm1"]["offset"],
        "norm2_scale": params[f"{module_prefix}/~/{layer_tag}_norm2"]["scale"],
        "norm2_offset": params[f"{module_prefix}/~/{layer_tag}_norm2"]["offset"],
        "dense_in_w": params[f"{module_prefix}/~/position_wise_feed_forward/~/{layer_tag}_dense_W_in"]["w"],
        "dense_in_b": params[f"{module_prefix}/~/position_wise_feed_forward/~/{layer_tag}_dense_W_in"]["b"],
        "dense_out_w": params[f"{module_prefix}/~/position_wise_feed_forward/~/{layer_tag}_dense_W_out"]["w"],
        "dense_out_b": params[f"{module_prefix}/~/position_wise_feed_forward/~/{layer_tag}_dense_W_out"]["b"],
    }


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    package_root = script_dir.parent.parent
    workspace_root = package_root.parent
    default_pdb = workspace_root / "ColabDesign" / "mpnn" / "pdb" / "1O91.pdb"
    default_output_prefix = (
        package_root
        / "reference"
        / "baselines"
        / "1O91_chainA_seed0_batch2_temp0p1"
    )

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pdb",
        type=Path,
        default=default_pdb,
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
        default=default_output_prefix,
    )
    args = parser.parse_args()

    # Avoid matplotlib trying to write to non-writable home cache.
    mpldir = Path("/tmp/proteinmpnn_mplconfig")
    mpldir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpldir))

    import jax
    import numpy as np
    import jax.numpy as jnp
    import haiku as hk
    from colabdesign.mpnn import mk_mpnn_model
    from colabdesign.mpnn.model import _aa_convert
    from colabdesign.mpnn.modules import ProteinMPNN as ProteinMPNNModule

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

    raw_top_k = int(model._model.config["k_neighbors"])
    raw = _raw_feature_baseline(jax, jnp, model._inputs, top_k=raw_top_k)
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
    W_s = params["protein_mpnn/~/embed_token"]["W_s"]

    E_positional = _linear_lastdim(jnp, raw["raw_positional_onehot"], pos_w, pos_b)
    E_concat = jnp.concatenate([E_positional, raw["raw_rbf_all"]], axis=-1)
    E_emb = _linear_lastdim(jnp, E_concat, edge_w, None)
    E_norm = _layer_norm_lastdim(jnp, E_emb, norm_scale, norm_offset, eps=1e-5)
    h_E0 = _linear_lastdim(jnp, E_norm, W_e_w, W_e_b)

    # Encoder layer references (0..2)
    enc_layers = {}
    enc_outputs = {}
    h_V_prev = jnp.zeros((h_E0.shape[0], h_E0.shape[-1]))
    h_E_prev = h_E0
    for layer_idx in range(3):
        enc = _enc_params(params, layer_idx)
        h_V_next, h_E_next = _enc_layer_forward(
            jax,
            jnp,
            h_V_prev,
            h_E_prev,
            raw["raw_edge_idx"],
            model._inputs["mask"],
            raw["raw_mask_attend"],
            enc,
        )
        enc_layers[layer_idx] = enc
        enc_outputs[layer_idx] = {
            "h_V_in": h_V_prev,
            "h_E_in": h_E_prev,
            "h_V_out": h_V_next,
            "h_E_out": h_E_next,
        }
        h_V_prev, h_E_prev = h_V_next, h_E_next

    enc0 = enc_layers[0]
    h_V0 = enc_outputs[0]["h_V_in"]
    h_V1 = enc_outputs[0]["h_V_out"]
    h_E1 = enc_outputs[0]["h_E_out"]

    # Unconditional decoder stack reference
    dec_layers = {}
    dec_outputs = {}
    h_V_enc = enc_outputs[2]["h_V_out"]
    h_E_enc = enc_outputs[2]["h_E_out"]
    h_EX_encoder = _cat_neighbors_nodes(jnp, jnp.zeros_like(h_V_enc), h_E_enc, raw["raw_edge_idx"])
    h_EXV_encoder = _cat_neighbors_nodes(jnp, h_V_enc, h_EX_encoder, raw["raw_edge_idx"])

    h_V_dec_prev = h_V_enc
    for layer_idx in range(3):
        dec = _dec_params(params, layer_idx)
        h_V_dec_next = _dec_layer_forward(jax, jnp, h_V_dec_prev, h_EXV_encoder, model._inputs["mask"], dec)
        dec_layers[layer_idx] = dec
        dec_outputs[layer_idx] = {"h_V_in": h_V_dec_prev, "h_V_out": h_V_dec_next}
        h_V_dec_prev = h_V_dec_next

    W_out_w = params["protein_mpnn/~/W_out"]["w"]
    W_out_b = params["protein_mpnn/~/W_out"]["b"]
    uncond_logits_internal = _linear_lastdim(jnp, h_V_dec_prev, W_out_w, W_out_b)

    # Controlled sampling reference with explicit key/order for parity testing.
    L = model._inputs["X"].shape[0]
    sample_ctrl_order = jnp.arange(L)[:, None]
    sample_ctrl_key = jax.random.PRNGKey(123)
    sample_ctrl_bias = _aa_convert(model._inputs["bias"])
    sample_ctrl_inputs = {
        "X": jnp.asarray(model._inputs["X"]),
        "mask": jnp.asarray(model._inputs["mask"]),
        "residue_idx": jnp.asarray(model._inputs["residue_idx"]),
        "chain_idx": jnp.asarray(model._inputs["chain_idx"]),
        "temperature": 0.1,
        "decoding_order": sample_ctrl_order,
        "bias": jnp.asarray(sample_ctrl_bias),
    }
    sample_ctrl = model._model.sample(model._model.params, sample_ctrl_key, sample_ctrl_inputs)
    def _forward_sample_key(_):
        _ = ProteinMPNNModule(**model._model.config)
        return hk.next_rng_key()

    sample_key_fn = hk.transform(_forward_sample_key).apply
    sample_ctrl_model_key = sample_key_fn(model._model.params, sample_ctrl_key, None)
    sample_ctrl_step_keys = jax.random.split(sample_ctrl_model_key, sample_ctrl_order.shape[0])
    sample_ctrl_gumbel = jax.vmap(lambda k: jax.random.gumbel(k, (1, 21)))(sample_ctrl_step_keys)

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
        "native_decoding_order": np.asarray(native["decoding_order"]),
        "sample_S": np.asarray(sampled["S"]),
        "sample_logits": np.asarray(sampled["logits"]),
        "sample_decoding_order": np.asarray(sampled["decoding_order"]),
        "sample_score": np.asarray(sampled["score"]),
        "sample_seqid": np.asarray(sampled["seqid"]),
        "unconditional_logits": np.asarray(unconditional_logits),
        "raw_edge_idx": np.asarray(raw["raw_edge_idx"]),
        "raw_top_k": np.asarray(raw_top_k),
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
        "raw_param_W_s": np.asarray(W_s),
        "raw_param_W_out_w": np.asarray(W_out_w),
        "raw_param_W_out_b": np.asarray(W_out_b),
        "raw_E_positional": np.asarray(E_positional),
        "raw_E_concat": np.asarray(E_concat),
        "raw_E_emb": np.asarray(E_emb),
        "raw_E_norm": np.asarray(E_norm),
        "raw_h_E0": np.asarray(h_E0),
        "enc0_param_W1_w": np.asarray(enc0["W1_w"]),
        "enc0_param_W1_b": np.asarray(enc0["W1_b"]),
        "enc0_param_W2_w": np.asarray(enc0["W2_w"]),
        "enc0_param_W2_b": np.asarray(enc0["W2_b"]),
        "enc0_param_W3_w": np.asarray(enc0["W3_w"]),
        "enc0_param_W3_b": np.asarray(enc0["W3_b"]),
        "enc0_param_W11_w": np.asarray(enc0["W11_w"]),
        "enc0_param_W11_b": np.asarray(enc0["W11_b"]),
        "enc0_param_W12_w": np.asarray(enc0["W12_w"]),
        "enc0_param_W12_b": np.asarray(enc0["W12_b"]),
        "enc0_param_W13_w": np.asarray(enc0["W13_w"]),
        "enc0_param_W13_b": np.asarray(enc0["W13_b"]),
        "enc0_param_norm1_scale": np.asarray(enc0["norm1_scale"]),
        "enc0_param_norm1_offset": np.asarray(enc0["norm1_offset"]),
        "enc0_param_norm2_scale": np.asarray(enc0["norm2_scale"]),
        "enc0_param_norm2_offset": np.asarray(enc0["norm2_offset"]),
        "enc0_param_norm3_scale": np.asarray(enc0["norm3_scale"]),
        "enc0_param_norm3_offset": np.asarray(enc0["norm3_offset"]),
        "enc0_param_dense_in_w": np.asarray(enc0["dense_in_w"]),
        "enc0_param_dense_in_b": np.asarray(enc0["dense_in_b"]),
        "enc0_param_dense_out_w": np.asarray(enc0["dense_out_w"]),
        "enc0_param_dense_out_b": np.asarray(enc0["dense_out_b"]),
        "enc0_h_V0": np.asarray(h_V0),
        "enc0_h_V1": np.asarray(h_V1),
        "enc0_h_E0": np.asarray(h_E0),
        "enc0_h_E1": np.asarray(h_E1),
        "dec_uncond_h_V_enc": np.asarray(h_V_enc),
        "dec_uncond_h_E_enc": np.asarray(h_E_enc),
        "dec_uncond_h_EX_encoder": np.asarray(h_EX_encoder),
        "dec_uncond_h_EXV_encoder": np.asarray(h_EXV_encoder),
        "dec_uncond_logits_internal": np.asarray(uncond_logits_internal),
        "sample_ctrl_key": np.asarray(sample_ctrl_key),
        "sample_ctrl_model_key": np.asarray(sample_ctrl_model_key),
        "sample_ctrl_order": np.asarray(sample_ctrl_order),
        "sample_ctrl_bias_internal": np.asarray(sample_ctrl_bias),
        "sample_ctrl_gumbel": np.asarray(sample_ctrl_gumbel),
        "sample_ctrl_S_internal": np.asarray(sample_ctrl["S"]),
        "sample_ctrl_logits_internal": np.asarray(sample_ctrl["logits"]),
        "sample_ctrl_logits_af": np.asarray(_aa_convert(sample_ctrl["logits"], rev=True)),
    }
    for layer_idx in (1, 2):
        enc = enc_layers[layer_idx]
        out = enc_outputs[layer_idx]
        data.update(
            {
                f"enc{layer_idx}_param_W1_w": np.asarray(enc["W1_w"]),
                f"enc{layer_idx}_param_W1_b": np.asarray(enc["W1_b"]),
                f"enc{layer_idx}_param_W2_w": np.asarray(enc["W2_w"]),
                f"enc{layer_idx}_param_W2_b": np.asarray(enc["W2_b"]),
                f"enc{layer_idx}_param_W3_w": np.asarray(enc["W3_w"]),
                f"enc{layer_idx}_param_W3_b": np.asarray(enc["W3_b"]),
                f"enc{layer_idx}_param_W11_w": np.asarray(enc["W11_w"]),
                f"enc{layer_idx}_param_W11_b": np.asarray(enc["W11_b"]),
                f"enc{layer_idx}_param_W12_w": np.asarray(enc["W12_w"]),
                f"enc{layer_idx}_param_W12_b": np.asarray(enc["W12_b"]),
                f"enc{layer_idx}_param_W13_w": np.asarray(enc["W13_w"]),
                f"enc{layer_idx}_param_W13_b": np.asarray(enc["W13_b"]),
                f"enc{layer_idx}_param_norm1_scale": np.asarray(enc["norm1_scale"]),
                f"enc{layer_idx}_param_norm1_offset": np.asarray(enc["norm1_offset"]),
                f"enc{layer_idx}_param_norm2_scale": np.asarray(enc["norm2_scale"]),
                f"enc{layer_idx}_param_norm2_offset": np.asarray(enc["norm2_offset"]),
                f"enc{layer_idx}_param_norm3_scale": np.asarray(enc["norm3_scale"]),
                f"enc{layer_idx}_param_norm3_offset": np.asarray(enc["norm3_offset"]),
                f"enc{layer_idx}_param_dense_in_w": np.asarray(enc["dense_in_w"]),
                f"enc{layer_idx}_param_dense_in_b": np.asarray(enc["dense_in_b"]),
                f"enc{layer_idx}_param_dense_out_w": np.asarray(enc["dense_out_w"]),
                f"enc{layer_idx}_param_dense_out_b": np.asarray(enc["dense_out_b"]),
                f"enc{layer_idx}_h_V0": np.asarray(out["h_V_in"]),
                f"enc{layer_idx}_h_V1": np.asarray(out["h_V_out"]),
                f"enc{layer_idx}_h_E0": np.asarray(out["h_E_in"]),
                f"enc{layer_idx}_h_E1": np.asarray(out["h_E_out"]),
            }
        )
    for layer_idx in (0, 1, 2):
        dec = dec_layers[layer_idx]
        out = dec_outputs[layer_idx]
        data.update(
            {
                f"dec{layer_idx}_param_W1_w": np.asarray(dec["W1_w"]),
                f"dec{layer_idx}_param_W1_b": np.asarray(dec["W1_b"]),
                f"dec{layer_idx}_param_W2_w": np.asarray(dec["W2_w"]),
                f"dec{layer_idx}_param_W2_b": np.asarray(dec["W2_b"]),
                f"dec{layer_idx}_param_W3_w": np.asarray(dec["W3_w"]),
                f"dec{layer_idx}_param_W3_b": np.asarray(dec["W3_b"]),
                f"dec{layer_idx}_param_norm1_scale": np.asarray(dec["norm1_scale"]),
                f"dec{layer_idx}_param_norm1_offset": np.asarray(dec["norm1_offset"]),
                f"dec{layer_idx}_param_norm2_scale": np.asarray(dec["norm2_scale"]),
                f"dec{layer_idx}_param_norm2_offset": np.asarray(dec["norm2_offset"]),
                f"dec{layer_idx}_param_dense_in_w": np.asarray(dec["dense_in_w"]),
                f"dec{layer_idx}_param_dense_in_b": np.asarray(dec["dense_in_b"]),
                f"dec{layer_idx}_param_dense_out_w": np.asarray(dec["dense_out_w"]),
                f"dec{layer_idx}_param_dense_out_b": np.asarray(dec["dense_out_b"]),
                f"dec{layer_idx}_h_V0": np.asarray(out["h_V_in"]),
                f"dec{layer_idx}_h_V1": np.asarray(out["h_V_out"]),
            }
        )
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
