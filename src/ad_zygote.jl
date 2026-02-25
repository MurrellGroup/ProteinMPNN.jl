@inline function _lastdim_affine(scale::AbstractVector{<:Real}, x::AbstractArray)
    n = ndims(x)
    return reshape(scale, ntuple(i -> i == n ? length(scale) : 1, n))
end

@inline function _one_based_edge_index(E_idx::AbstractMatrix{<:Integer}, zero_based::Bool)
    return zero_based ? (E_idx .+ one(eltype(E_idx))) : E_idx
end

@inline function gelu_zygote(x)
    one_x = one(x)
    half_x = one_x / (one_x + one_x)
    sqrt2_x = sqrt(one_x + one_x)
    return half_x * x * (one_x + erf(x / sqrt2_x))
end

function linear_lastdim_zygote(
    x::AbstractArray{<:Real},
    w::AbstractMatrix{<:Real},
    b::Union{Nothing, AbstractVector{<:Real}} = nothing,
)
    size(x, ndims(x)) == size(w, 1) || throw(ArgumentError("last dim of x must match first dim of w"))
    b !== nothing && (length(b) == size(w, 2) || throw(ArgumentError("bias length must match output dim")))

    x2 = reshape(x, :, size(w, 1))
    y2 = x2 * w
    if b !== nothing
        y2 = y2 .+ reshape(b, 1, :)
    end
    return reshape(y2, Base.front(size(x))..., size(w, 2))
end

function layernorm_lastdim_zygote(
    x::AbstractArray{<:Real},
    scale::AbstractVector{<:Real},
    offset::AbstractVector{<:Real};
    eps::Real = 1e-5,
)
    C = size(x, ndims(x))
    length(scale) == C || throw(ArgumentError("scale length must match feature dimension"))
    length(offset) == C || throw(ArgumentError("offset length must match feature dimension"))

    n = ndims(x)
    μ = mean(x; dims = n)
    σ2 = mean((x .- μ) .^ 2; dims = n)
    eps_t = convert(eltype(x), eps)
    xhat = (x .- μ) ./ sqrt.(σ2 .+ eps_t)
    return xhat .* _lastdim_affine(scale, x) .+ _lastdim_affine(offset, x)
end

function gather_nodes_by_edge_zygote(
    node_features::AbstractMatrix{<:Real},
    E_idx::AbstractMatrix{<:Integer};
    zero_based::Bool = false,
)
    L, K = size(E_idx)
    idx = _one_based_edge_index(E_idx, zero_based)
    C = size(node_features, 2)
    gathered_flat = node_features[vec(idx), :]
    return reshape(gathered_flat, L, K, C)
end

function cat_neighbors_nodes_zygote(
    h_nodes::AbstractMatrix{<:Real},
    h_neighbors::AbstractArray{<:Real, 3},
    E_idx::AbstractMatrix{<:Integer};
    zero_based::Bool = false,
)
    gathered = gather_nodes_by_edge_zygote(h_nodes, E_idx; zero_based = zero_based)
    return cat(h_neighbors, gathered; dims = 3)
end

function positionwise_ff_zygote(x::AbstractMatrix{<:Real}, params::PositionWiseFFParams)
    h = linear_lastdim_zygote(x, params.W_in_w, params.W_in_b)
    h = gelu_zygote.(h)
    return linear_lastdim_zygote(h, params.W_out_w, params.W_out_b)
end

function enc_layer_forward_zygote(
    h_V::AbstractMatrix{<:Real},
    h_E::AbstractArray{<:Real, 3},
    E_idx::AbstractMatrix{<:Integer},
    mask_V::AbstractVector{<:Real},
    mask_attend::AbstractMatrix{<:Real},
    params::EncLayerParams;
    scale::Real = 30.0,
)
    L, K, _ = size(h_E)
    size(h_V, 1) == L || throw(ArgumentError("h_V rows must match h_E rows"))
    size(E_idx) == (L, K) || throw(ArgumentError("E_idx must have shape (L,K)"))
    length(mask_V) == L || throw(ArgumentError("mask_V length must match L"))
    size(mask_attend) == (L, K) || throw(ArgumentError("mask_attend must have shape (L,K)"))

    h_EV = cat_neighbors_nodes_zygote(h_V, h_E, E_idx)
    h_V_expand = repeat(reshape(h_V, L, 1, size(h_V, 2)), 1, K, 1)
    h_EV_full = cat(h_V_expand, h_EV; dims = 3)

    h_message = linear_lastdim_zygote(
        gelu_zygote.(
            linear_lastdim_zygote(
                gelu_zygote.(linear_lastdim_zygote(h_EV_full, params.W1_w, params.W1_b)),
                params.W2_w,
                params.W2_b,
            ),
        ),
        params.W3_w,
        params.W3_b,
    )
    h_message = h_message .* reshape(mask_attend, L, K, 1)
    scale_t = convert(eltype(h_message), scale)
    dh = dropdims(sum(h_message; dims = 2), dims = 2) ./ scale_t
    h_V1 = layernorm_lastdim_zygote(h_V .+ dh, params.norm1_scale, params.norm1_offset; eps = 1e-5)

    dh2 = positionwise_ff_zygote(h_V1, params.dense)
    h_V2 = layernorm_lastdim_zygote(h_V1 .+ dh2, params.norm2_scale, params.norm2_offset; eps = 1e-5)
    h_V2 = h_V2 .* reshape(mask_V, L, 1)

    h_EV2 = cat_neighbors_nodes_zygote(h_V2, h_E, E_idx)
    h_V_expand2 = repeat(reshape(h_V2, L, 1, size(h_V2, 2)), 1, K, 1)
    h_EV_full2 = cat(h_V_expand2, h_EV2; dims = 3)

    h_message2 = linear_lastdim_zygote(
        gelu_zygote.(
            linear_lastdim_zygote(
                gelu_zygote.(linear_lastdim_zygote(h_EV_full2, params.W11_w, params.W11_b)),
                params.W12_w,
                params.W12_b,
            ),
        ),
        params.W13_w,
        params.W13_b,
    )
    h_E2 = layernorm_lastdim_zygote(h_E .+ h_message2, params.norm3_scale, params.norm3_offset; eps = 1e-5)
    return (h_V = h_V2, h_E = h_E2)
end

function encoder_stack_forward_zygote(
    h_V0::AbstractMatrix{<:Real},
    h_E0::AbstractArray{<:Real, 3},
    E_idx::AbstractMatrix{<:Integer},
    mask_V::AbstractVector{<:Real},
    mask_attend::AbstractMatrix{<:Real},
    layers::AbstractVector{<:EncLayerParams};
    scale::Real = 30.0,
)
    h_V = h_V0
    h_E = h_E0
    for layer in layers
        out = enc_layer_forward_zygote(h_V, h_E, E_idx, mask_V, mask_attend, layer; scale = scale)
        h_V, h_E = out.h_V, out.h_E
    end
    return (h_V = h_V, h_E = h_E)
end

function dec_layer_forward_zygote(
    h_V::AbstractMatrix{<:Real},
    h_E::AbstractArray{<:Real, 3},
    mask_V::AbstractVector{<:Real},
    params::DecLayerParams;
    scale::Real = 30.0,
)
    L, K, _ = size(h_E)
    size(h_V, 1) == L || throw(ArgumentError("h_V rows must match h_E rows"))
    length(mask_V) == L || throw(ArgumentError("mask_V length must match L"))

    h_V_expand = repeat(reshape(h_V, L, 1, size(h_V, 2)), 1, K, 1)
    h_EV = cat(h_V_expand, h_E; dims = 3)
    h_message = linear_lastdim_zygote(
        gelu_zygote.(
            linear_lastdim_zygote(
                gelu_zygote.(linear_lastdim_zygote(h_EV, params.W1_w, params.W1_b)),
                params.W2_w,
                params.W2_b,
            ),
        ),
        params.W3_w,
        params.W3_b,
    )

    scale_t = convert(eltype(h_message), scale)
    dh = dropdims(sum(h_message; dims = 2), dims = 2) ./ scale_t
    h_V1 = layernorm_lastdim_zygote(h_V .+ dh, params.norm1_scale, params.norm1_offset; eps = 1e-5)

    dh2 = positionwise_ff_zygote(h_V1, params.dense)
    h_V2 = layernorm_lastdim_zygote(h_V1 .+ dh2, params.norm2_scale, params.norm2_offset; eps = 1e-5)
    return h_V2 .* reshape(mask_V, L, 1)
end

# ── Full pipeline: encode + decode with Zygote-safe decoder ──────────────

"""
    encode_structure(params, X, mask, residue_idx, chain_idx)

Pre-compute ProteinMPNN structure encoding (non-differentiable).

Returns a NamedTuple with encoder outputs and graph data. Call this once
outside the AD graph, then pass the result to `decode_zygote`.

- `X`: backbone coordinates `(L, 4, 3)` for N, CA, C, O
- `mask`: residue mask `(L,)` with 1.0 for valid residues
- `residue_idx`: 1-based residue indices `(L,)`
- `chain_idx`: chain indices `(L,)`
"""
function encode_structure(
    params::ProteinMPNNParams,
    X::AbstractArray{<:Real, 3},
    mask::AbstractVector{<:Real},
    residue_idx::AbstractVector{<:Integer},
    chain_idx::AbstractVector{<:Integer},
)
    raw = raw_edge_features(X, mask, residue_idx, chain_idx; top_k = params.k_neighbors, num_rbf = 16)
    projected = project_edge_embeddings(raw.positional_onehot, raw.rbf_all, params.edge_projection; eps = 1e-5)
    h_E0 = initial_edge_state(projected.E_norm, params.W_e_w, params.W_e_b)
    h_V0 = zeros(Float32, size(h_E0, 1), size(h_E0, 3))
    enc = encoder_stack_forward(h_V0, h_E0, raw.E_idx, mask, raw.mask_attend, params.enc_layers; scale = 30.0)
    return (h_V = enc.h_V, h_E = enc.h_E, E_idx = raw.E_idx, mask = Float32.(mask))
end

"""
    _gather_2d_zygote(mat, E_idx)

GPU/Zygote-safe version of `gather_2d_by_neighbors`.
Returns `out[i, k] = mat[i, E_idx[i, k]]` for all `(i, k)`.
Uses linear indexing to avoid `@inbounds` loops.
"""
function _gather_2d_zygote(mat::AbstractMatrix{<:Real}, E_idx::AbstractMatrix{<:Integer})
    L, K = size(E_idx)
    T = eltype(E_idx)
    # Create row indices on same device as E_idx via similar + copyto!
    row_cpu = repeat(T.(1:L), 1, K)
    row_idx = similar(E_idx)
    @ignore_derivatives copyto!(row_idx, row_cpu)
    # Linear index: (col-1) * nrows + row  (column-major)
    linear_idx = (E_idx .- oneunit(T)) .* T(L) .+ row_idx
    return reshape(mat[vec(linear_idx)], size(E_idx))
end

"""
    _decoder_conditional_forward_zygote(h_V_enc, h_E_enc, E_idx, mask, h_S, dec_layers, ar_mask)

Zygote-safe conditional decoder. Replaces in-place mask construction with
pure broadcasting, uses `cat_neighbors_nodes_zygote` and `dec_layer_forward_zygote`.

All operations are GPU-safe (no `@inbounds` loops, no `Array(undef)`).
Encoder context (`h_V_enc`, `h_E_enc`) is treated as constant. Gradients
flow through `h_S` (the embedded sequence) and back to the soft sequence.
"""
function _decoder_conditional_forward_zygote(
    h_V_enc::AbstractMatrix{<:Real},
    h_E_enc::AbstractArray{<:Real, 3},
    E_idx::AbstractMatrix{<:Integer},
    mask::AbstractVector{<:Real},
    h_S::AbstractMatrix{<:Real},
    dec_layers::AbstractVector{<:DecLayerParams},
    ar_mask::AbstractMatrix{<:Real},
)
    # Pre-compute encoder context (constant w.r.t. sequence)
    # Uses Zygote/GPU-safe ops throughout (no @inbounds loops)
    h_EXV_encoder_fw, mask_bw = @ignore_derivatives begin
        zero_h_V = fill!(similar(h_V_enc), 0f0)
        h_EX_encoder = cat_neighbors_nodes_zygote(zero_h_V, h_E_enc, E_idx)
        h_EXV_encoder = cat_neighbors_nodes_zygote(h_V_enc, h_EX_encoder, E_idx)

        ar_mask_attend = _gather_2d_zygote(ar_mask, E_idx)
        m_vec = reshape(Float32.(mask), :, 1)
        _mask_bw = m_vec .* ar_mask_attend
        mask_fw = m_vec .* (1f0 .- ar_mask_attend)

        L, K = size(E_idx)
        _h_EXV_encoder_fw = h_EXV_encoder .* reshape(mask_fw, L, K, 1)
        (_h_EXV_encoder_fw, _mask_bw)
    end

    # Sequence-dependent context (differentiable w.r.t. h_S)
    h_ES = cat_neighbors_nodes_zygote(h_S, h_E_enc, E_idx)

    L, K = size(E_idx)
    mask_bw_3d = reshape(mask_bw, L, K, 1)

    h_V = h_V_enc
    for layer in dec_layers
        h_ESV = cat_neighbors_nodes_zygote(h_V, h_ES, E_idx)
        h_ESV = mask_bw_3d .* h_ESV .+ h_EXV_encoder_fw
        h_V = dec_layer_forward_zygote(h_V, h_ESV, mask, layer; scale = 30.0)
    end
    return h_V
end

"""
    decode_zygote(params, encoded, S; ar_mask=nothing, decoding_order=nothing)

Zygote-safe decoder: compute logits from a pre-encoded structure and a
(possibly soft) sequence `S`. Gradients flow through `S`.

- `params`: `ProteinMPNNParams`
- `encoded`: NamedTuple from `encode_structure`
- `S`: sequence — integer indices, one-hot `(L, 20)` or `(L, 21)`, or soft probabilities.
        Uses AlphaFold alphabet order (ARNDCQEGHILKMFPSTWYV).
- `ar_mask`: pre-computed autoregressive mask `(L, L)`, or
- `decoding_order`: integer vector `(L,)` specifying decode order (1-based)
"""
# GPU-safe aa_convert: pad 20→21 with device-matching zeros, then reorder.
# Uses non-mutating ops only (no fill!) so Zygote can differentiate through it.
function _aa_convert_zygote(S::AbstractArray)
    y = S
    if size(y, ndims(y)) == 20
        # Create a column of zeros on the same device, without mutation
        pad = y[ntuple(_ -> :, ndims(y) - 1)..., 1:1] .* 0f0
        y = cat(y, pad; dims = ndims(y))
    elseif size(y, ndims(y)) != 21
        throw(ArgumentError("_aa_convert_zygote expects last dim 20 or 21"))
    end
    return _reorder_lastdim(y, _AF_TO_MPNN)
end

# GPU-safe reverse aa_convert.
function _aa_unconvert_zygote(x::AbstractArray)
    return _reorder_lastdim(x, _MPNN_TO_AF)
end

function decode_zygote(
    params::ProteinMPNNParams,
    encoded::NamedTuple,
    S::AbstractArray;
    ar_mask::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    decoding_order::Union{Nothing, AbstractArray{<:Integer}} = nothing,
)
    S_mpnn = _aa_convert_zygote(S)
    h_S = linear_lastdim_zygote(S_mpnn, params.W_s, nothing)

    ar = if ar_mask !== nothing
        Float32.(ar_mask)
    else
        decoding_order === nothing && throw(ArgumentError(
            "either ar_mask or decoding_order must be provided when S is given",
        ))
        @ignore_derivatives get_ar_mask(decoding_order)
    end

    # Move ar_mask to same device as encoded state (ar comes from CPU get_ar_mask)
    ar_dev = @ignore_derivatives begin
        _ar = similar(encoded.h_V, Float32, size(ar))
        copyto!(_ar, Float32.(ar))
        _ar
    end

    h_V_dec = _decoder_conditional_forward_zygote(
        encoded.h_V, encoded.h_E, encoded.E_idx, encoded.mask,
        h_S, params.dec_layers, ar_dev,
    )
    logits_internal = linear_lastdim_zygote(h_V_dec, params.W_out_w, params.W_out_b)

    return (
        logits_internal = logits_internal,
        logits = _aa_unconvert_zygote(logits_internal),
    )
end

"""
    score_logits_zygote(params, X, mask, residue_idx, chain_idx; S, ar_mask, decoding_order)

Zygote-safe full scoring pipeline. Computes structure encoding once
(outside the AD graph), then runs the Zygote-safe decoder.

Same signature as `score_logits` but differentiable w.r.t. `S`.
"""
function score_logits_zygote(
    params::ProteinMPNNParams,
    X::AbstractArray{<:Real, 3},
    mask::AbstractVector{<:Real},
    residue_idx::AbstractVector{<:Integer},
    chain_idx::AbstractVector{<:Integer};
    S::AbstractArray,
    ar_mask::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    decoding_order::Union{Nothing, AbstractArray{<:Integer}} = nothing,
)
    encoded = @ignore_derivatives encode_structure(params, X, mask, residue_idx, chain_idx)
    return decode_zygote(params, encoded, S; ar_mask = ar_mask, decoding_order = decoding_order)
end
