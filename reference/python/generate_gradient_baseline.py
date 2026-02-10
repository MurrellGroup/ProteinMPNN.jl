#!/usr/bin/env python3
"""Generate JAX gradient parity fixtures for Zygote-compatible layer forwards."""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


def gelu_exact(x):
    return 0.5 * x * (1.0 + jax.lax.erf(x / jnp.sqrt(2.0)))


def linear_lastdim(x, w, b=None):
    x2 = x.reshape(-1, x.shape[-1])
    y2 = x2 @ w
    if b is not None:
        y2 = y2 + b[None, :]
    return y2.reshape(*x.shape[:-1], w.shape[1])


def layernorm_lastdim(x, scale, offset, eps=1e-5):
    mu = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.mean((x - mu) ** 2, axis=-1, keepdims=True)
    xhat = (x - mu) / jnp.sqrt(var + eps)
    return xhat * scale + offset


def gather_nodes_by_edge(node_features, E_idx):
    return node_features[E_idx]


def cat_neighbors_nodes(h_nodes, h_neighbors, E_idx):
    return jnp.concatenate([h_neighbors, gather_nodes_by_edge(h_nodes, E_idx)], axis=-1)


def positionwise_ff(x, p):
    return linear_lastdim(
        gelu_exact(linear_lastdim(x, p["W_in_w"], p["W_in_b"])),
        p["W_out_w"],
        p["W_out_b"],
    )


def enc_layer_forward(h_V, h_E, E_idx, mask_V, mask_attend, p, scale=30.0):
    L, K = E_idx.shape
    h_EV = cat_neighbors_nodes(h_V, h_E, E_idx)
    h_V_expand = jnp.broadcast_to(h_V[:, None, :], (L, K, h_V.shape[-1]))
    h_EV_full = jnp.concatenate([h_V_expand, h_EV], axis=-1)

    h_message = linear_lastdim(
        gelu_exact(
            linear_lastdim(
                gelu_exact(linear_lastdim(h_EV_full, p["W1_w"], p["W1_b"])),
                p["W2_w"],
                p["W2_b"],
            )
        ),
        p["W3_w"],
        p["W3_b"],
    )
    h_message = h_message * mask_attend[:, :, None]
    dh = jnp.sum(h_message, axis=1) / scale
    h_V1 = layernorm_lastdim(h_V + dh, p["norm1_scale"], p["norm1_offset"])

    dh2 = positionwise_ff(h_V1, p["dense"])
    h_V2 = layernorm_lastdim(h_V1 + dh2, p["norm2_scale"], p["norm2_offset"])
    h_V2 = h_V2 * mask_V[:, None]

    h_EV2 = cat_neighbors_nodes(h_V2, h_E, E_idx)
    h_V_expand2 = jnp.broadcast_to(h_V2[:, None, :], (L, K, h_V2.shape[-1]))
    h_EV_full2 = jnp.concatenate([h_V_expand2, h_EV2], axis=-1)

    h_message2 = linear_lastdim(
        gelu_exact(
            linear_lastdim(
                gelu_exact(linear_lastdim(h_EV_full2, p["W11_w"], p["W11_b"])),
                p["W12_w"],
                p["W12_b"],
            )
        ),
        p["W13_w"],
        p["W13_b"],
    )
    h_E2 = layernorm_lastdim(h_E + h_message2, p["norm3_scale"], p["norm3_offset"])
    return h_V2, h_E2


def dec_layer_forward(h_V, h_E, mask_V, p, scale=30.0):
    L, K = h_E.shape[:2]
    h_V_expand = jnp.broadcast_to(h_V[:, None, :], (L, K, h_V.shape[-1]))
    h_EV = jnp.concatenate([h_V_expand, h_E], axis=-1)

    h_message = linear_lastdim(
        gelu_exact(
            linear_lastdim(
                gelu_exact(linear_lastdim(h_EV, p["W1_w"], p["W1_b"])),
                p["W2_w"],
                p["W2_b"],
            )
        ),
        p["W3_w"],
        p["W3_b"],
    )

    dh = jnp.sum(h_message, axis=1) / scale
    h_V1 = layernorm_lastdim(h_V + dh, p["norm1_scale"], p["norm1_offset"])
    dh2 = positionwise_ff(h_V1, p["dense"])
    h_V2 = layernorm_lastdim(h_V1 + dh2, p["norm2_scale"], p["norm2_offset"])
    return h_V2 * mask_V[:, None]


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    package_root = script_dir.parent.parent
    baseline_default = package_root / "reference" / "baselines" / "1O91_chainA_seed0_batch2_temp0p1.npz"
    out_default = package_root / "reference" / "baselines" / "1O91_chainA_gradients_jax.npz"

    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=baseline_default)
    parser.add_argument("--output", type=Path, default=out_default)
    args = parser.parse_args()

    fx = np.load(args.baseline)

    # Decoder gradient fixtures
    dec = {
        "W1_w": jnp.array(fx["dec0_param_W1_w"], dtype=jnp.float32),
        "W1_b": jnp.array(fx["dec0_param_W1_b"].reshape(-1), dtype=jnp.float32),
        "W2_w": jnp.array(fx["dec0_param_W2_w"], dtype=jnp.float32),
        "W2_b": jnp.array(fx["dec0_param_W2_b"].reshape(-1), dtype=jnp.float32),
        "W3_w": jnp.array(fx["dec0_param_W3_w"], dtype=jnp.float32),
        "W3_b": jnp.array(fx["dec0_param_W3_b"].reshape(-1), dtype=jnp.float32),
        "norm1_scale": jnp.array(fx["dec0_param_norm1_scale"].reshape(-1), dtype=jnp.float32),
        "norm1_offset": jnp.array(fx["dec0_param_norm1_offset"].reshape(-1), dtype=jnp.float32),
        "norm2_scale": jnp.array(fx["dec0_param_norm2_scale"].reshape(-1), dtype=jnp.float32),
        "norm2_offset": jnp.array(fx["dec0_param_norm2_offset"].reshape(-1), dtype=jnp.float32),
        "dense": {
            "W_in_w": jnp.array(fx["dec0_param_dense_in_w"], dtype=jnp.float32),
            "W_in_b": jnp.array(fx["dec0_param_dense_in_b"].reshape(-1), dtype=jnp.float32),
            "W_out_w": jnp.array(fx["dec0_param_dense_out_w"], dtype=jnp.float32),
            "W_out_b": jnp.array(fx["dec0_param_dense_out_b"].reshape(-1), dtype=jnp.float32),
        },
    }
    h_V_dec = jnp.array(fx["dec0_h_V0"], dtype=jnp.float32)
    h_E_dec = jnp.array(fx["dec_uncond_h_EXV_encoder"], dtype=jnp.float32)
    mask_V = jnp.array(fx["inputs_mask"].reshape(-1), dtype=jnp.float32)

    def dec_loss_W1(W1):
        p = dict(dec)
        p["W1_w"] = W1
        return jnp.sum(dec_layer_forward(h_V_dec, h_E_dec, mask_V, p))

    def dec_loss_dense_out(W):
        p = dict(dec)
        dense = dict(dec["dense"])
        dense["W_out_w"] = W
        p["dense"] = dense
        return jnp.sum(dec_layer_forward(h_V_dec, h_E_dec, mask_V, p))

    grad_dec_W1_w = jax.grad(dec_loss_W1)(dec["W1_w"])
    grad_dec_dense_out_w = jax.grad(dec_loss_dense_out)(dec["dense"]["W_out_w"])

    # Encoder gradient fixtures
    enc = {
        "W1_w": jnp.array(fx["enc0_param_W1_w"], dtype=jnp.float32),
        "W1_b": jnp.array(fx["enc0_param_W1_b"].reshape(-1), dtype=jnp.float32),
        "W2_w": jnp.array(fx["enc0_param_W2_w"], dtype=jnp.float32),
        "W2_b": jnp.array(fx["enc0_param_W2_b"].reshape(-1), dtype=jnp.float32),
        "W3_w": jnp.array(fx["enc0_param_W3_w"], dtype=jnp.float32),
        "W3_b": jnp.array(fx["enc0_param_W3_b"].reshape(-1), dtype=jnp.float32),
        "W11_w": jnp.array(fx["enc0_param_W11_w"], dtype=jnp.float32),
        "W11_b": jnp.array(fx["enc0_param_W11_b"].reshape(-1), dtype=jnp.float32),
        "W12_w": jnp.array(fx["enc0_param_W12_w"], dtype=jnp.float32),
        "W12_b": jnp.array(fx["enc0_param_W12_b"].reshape(-1), dtype=jnp.float32),
        "W13_w": jnp.array(fx["enc0_param_W13_w"], dtype=jnp.float32),
        "W13_b": jnp.array(fx["enc0_param_W13_b"].reshape(-1), dtype=jnp.float32),
        "norm1_scale": jnp.array(fx["enc0_param_norm1_scale"].reshape(-1), dtype=jnp.float32),
        "norm1_offset": jnp.array(fx["enc0_param_norm1_offset"].reshape(-1), dtype=jnp.float32),
        "norm2_scale": jnp.array(fx["enc0_param_norm2_scale"].reshape(-1), dtype=jnp.float32),
        "norm2_offset": jnp.array(fx["enc0_param_norm2_offset"].reshape(-1), dtype=jnp.float32),
        "norm3_scale": jnp.array(fx["enc0_param_norm3_scale"].reshape(-1), dtype=jnp.float32),
        "norm3_offset": jnp.array(fx["enc0_param_norm3_offset"].reshape(-1), dtype=jnp.float32),
        "dense": {
            "W_in_w": jnp.array(fx["enc0_param_dense_in_w"], dtype=jnp.float32),
            "W_in_b": jnp.array(fx["enc0_param_dense_in_b"].reshape(-1), dtype=jnp.float32),
            "W_out_w": jnp.array(fx["enc0_param_dense_out_w"], dtype=jnp.float32),
            "W_out_b": jnp.array(fx["enc0_param_dense_out_b"].reshape(-1), dtype=jnp.float32),
        },
    }
    h_V_enc = jnp.array(fx["enc0_h_V0"], dtype=jnp.float32)
    h_E_enc = jnp.array(fx["enc0_h_E0"], dtype=jnp.float32)
    E_idx = jnp.array(fx["raw_edge_idx"], dtype=jnp.int32)  # zero-based
    mask_attend = jnp.array(fx["raw_mask_attend"], dtype=jnp.float32)

    def enc_loss_W1(W1):
        p = dict(enc)
        p["W1_w"] = W1
        hV, hE = enc_layer_forward(h_V_enc, h_E_enc, E_idx, mask_V, mask_attend, p)
        return jnp.sum(hV) + jnp.sum(hE)

    def enc_loss_W13(W13):
        p = dict(enc)
        p["W13_w"] = W13
        hV, hE = enc_layer_forward(h_V_enc, h_E_enc, E_idx, mask_V, mask_attend, p)
        return jnp.sum(hV) + jnp.sum(hE)

    grad_enc_W1_w = jax.grad(enc_loss_W1)(enc["W1_w"])
    grad_enc_W13_w = jax.grad(enc_loss_W13)(enc["W13_w"])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        grad_dec0_W1_w=np.array(grad_dec_W1_w, dtype=np.float32),
        grad_dec0_dense_out_w=np.array(grad_dec_dense_out_w, dtype=np.float32),
        grad_enc0_W1_w=np.array(grad_enc_W1_w, dtype=np.float32),
        grad_enc0_W13_w=np.array(grad_enc_W13_w, dtype=np.float32),
    )
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
