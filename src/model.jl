struct ProteinMPNNParams{
    TEP<:EdgeProjectionParams,
    TW<:AbstractMatrix,
    TV<:AbstractVector,
    TEL<:EncLayerParams,
    TDL<:DecLayerParams,
}
    edge_projection::TEP
    W_e_w::TW
    W_e_b::TV
    W_s::TW
    enc_layers::Vector{TEL}
    dec_layers::Vector{TDL}
    W_out_w::TW
    W_out_b::TV
    k_neighbors::Int
end

function embed_tokens(S::AbstractArray, W_s::AbstractMatrix{<:Real})
    x = S
    if eltype(x) <: Integer
        x = one_hot_aa(x, 21)
    elseif size(x, ndims(x)) != 21
        throw(ArgumentError("embed_tokens expects integer aa indices or one-hot with last dim 21"))
    end
    return linear_lastdim(x, W_s, nothing)
end

function _enc_layer_from_fixture(fixture::AbstractDict{String, V}, idx::Int) where {V}
    dense = PositionWiseFFParams(
        Float32.(fixture["enc$(idx)_param_dense_in_w"]),
        Float32.(vec(fixture["enc$(idx)_param_dense_in_b"])),
        Float32.(fixture["enc$(idx)_param_dense_out_w"]),
        Float32.(vec(fixture["enc$(idx)_param_dense_out_b"])),
    )
    return EncLayerParams(
        Float32.(fixture["enc$(idx)_param_W1_w"]),
        Float32.(vec(fixture["enc$(idx)_param_W1_b"])),
        Float32.(fixture["enc$(idx)_param_W2_w"]),
        Float32.(vec(fixture["enc$(idx)_param_W2_b"])),
        Float32.(fixture["enc$(idx)_param_W3_w"]),
        Float32.(vec(fixture["enc$(idx)_param_W3_b"])),
        Float32.(fixture["enc$(idx)_param_W11_w"]),
        Float32.(vec(fixture["enc$(idx)_param_W11_b"])),
        Float32.(fixture["enc$(idx)_param_W12_w"]),
        Float32.(vec(fixture["enc$(idx)_param_W12_b"])),
        Float32.(fixture["enc$(idx)_param_W13_w"]),
        Float32.(vec(fixture["enc$(idx)_param_W13_b"])),
        Float32.(vec(fixture["enc$(idx)_param_norm1_scale"])),
        Float32.(vec(fixture["enc$(idx)_param_norm1_offset"])),
        Float32.(vec(fixture["enc$(idx)_param_norm2_scale"])),
        Float32.(vec(fixture["enc$(idx)_param_norm2_offset"])),
        Float32.(vec(fixture["enc$(idx)_param_norm3_scale"])),
        Float32.(vec(fixture["enc$(idx)_param_norm3_offset"])),
        dense,
    )
end

function _dec_layer_from_fixture(fixture::AbstractDict{String, V}, idx::Int) where {V}
    dense = PositionWiseFFParams(
        Float32.(fixture["dec$(idx)_param_dense_in_w"]),
        Float32.(vec(fixture["dec$(idx)_param_dense_in_b"])),
        Float32.(fixture["dec$(idx)_param_dense_out_w"]),
        Float32.(vec(fixture["dec$(idx)_param_dense_out_b"])),
    )
    return DecLayerParams(
        Float32.(fixture["dec$(idx)_param_W1_w"]),
        Float32.(vec(fixture["dec$(idx)_param_W1_b"])),
        Float32.(fixture["dec$(idx)_param_W2_w"]),
        Float32.(vec(fixture["dec$(idx)_param_W2_b"])),
        Float32.(fixture["dec$(idx)_param_W3_w"]),
        Float32.(vec(fixture["dec$(idx)_param_W3_b"])),
        Float32.(vec(fixture["dec$(idx)_param_norm1_scale"])),
        Float32.(vec(fixture["dec$(idx)_param_norm1_offset"])),
        Float32.(vec(fixture["dec$(idx)_param_norm2_scale"])),
        Float32.(vec(fixture["dec$(idx)_param_norm2_offset"])),
        dense,
    )
end

function params_from_fixture(fixture::AbstractDict{String, V}) where {V}
    edge_projection = EdgeProjectionParams(
        Float32.(fixture["raw_param_pos_w"]),
        Float32.(vec(fixture["raw_param_pos_b"])),
        Float32.(fixture["raw_param_edge_w"]),
        Float32.(vec(fixture["raw_param_norm_scale"])),
        Float32.(vec(fixture["raw_param_norm_offset"])),
    )
    enc_layers = [_enc_layer_from_fixture(fixture, i) for i in 0:2]
    dec_layers = [_dec_layer_from_fixture(fixture, i) for i in 0:2]
    return ProteinMPNNParams(
        edge_projection,
        Float32.(fixture["raw_param_W_e_w"]),
        Float32.(vec(fixture["raw_param_W_e_b"])),
        Float32.(fixture["raw_param_W_s"]),
        enc_layers,
        dec_layers,
        Float32.(fixture["raw_param_W_out_w"]),
        Float32.(vec(fixture["raw_param_W_out_b"])),
        haskey(fixture, "raw_top_k") ? Int(fixture["raw_top_k"]) : size(fixture["raw_edge_idx"], 2),
    )
end

function _decoder_conditional_forward(
    h_V_enc::AbstractMatrix{<:Real},
    h_E_enc::AbstractArray{<:Real, 3},
    E_idx::AbstractMatrix{<:Integer},
    mask::AbstractVector{<:Real},
    h_S::AbstractMatrix{<:Real},
    dec_layers::AbstractVector{<:DecLayerParams},
    ar_mask::AbstractMatrix{<:Real},
)
    h_EX_encoder = cat_neighbors_nodes(zeros(Float32, size(h_V_enc)), h_E_enc, E_idx)
    h_EXV_encoder = cat_neighbors_nodes(h_V_enc, h_EX_encoder, E_idx)
    h_ES = cat_neighbors_nodes(h_S, h_E_enc, E_idx)

    ar_mask_attend = gather_2d_by_neighbors(ar_mask, E_idx)
    L, K = size(E_idx)
    mask_bw = Array{Float32}(undef, L, K)
    mask_fw = Array{Float32}(undef, L, K)
    @inbounds for i in 1:L, k in 1:K
        m = Float32(mask[i])
        a = Float32(ar_mask_attend[i, k])
        mask_bw[i, k] = m * a
        mask_fw[i, k] = m * (1f0 - a)
    end

    h_EXV_encoder_fw = h_EXV_encoder .* reshape(mask_fw, L, K, 1)
    h_V = Float32.(h_V_enc)
    for layer in dec_layers
        h_ESV = cat_neighbors_nodes(h_V, h_ES, E_idx)
        h_ESV = reshape(mask_bw, L, K, 1) .* h_ESV .+ h_EXV_encoder_fw
        h_V = dec_layer_forward(h_V, h_ESV, mask, layer; scale = 30.0)
    end
    return h_V
end

function score_logits(
    params::ProteinMPNNParams,
    X::AbstractArray{<:Real, 3},
    mask::AbstractVector{<:Real},
    residue_idx::AbstractVector{<:Integer},
    chain_idx::AbstractVector{<:Integer};
    S::Union{Nothing, AbstractArray} = nothing,
    ar_mask::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    decoding_order::Union{Nothing, AbstractArray{<:Integer}} = nothing,
)
    raw = raw_edge_features(X, mask, residue_idx, chain_idx; top_k = params.k_neighbors, num_rbf = 16)
    projected = project_edge_embeddings(raw.positional_onehot, raw.rbf_all, params.edge_projection; eps = 1e-5)
    h_E0 = initial_edge_state(projected.E_norm, params.W_e_w, params.W_e_b)
    h_V0 = zeros(Float32, size(h_E0, 1), size(h_E0, 3))

    enc = encoder_stack_forward(h_V0, h_E0, raw.E_idx, mask, raw.mask_attend, params.enc_layers; scale = 30.0)
    h_V_enc, h_E_enc = enc.h_V, enc.h_E

    logits_internal = if S === nothing
        dec = unconditional_decoder_forward(h_V_enc, h_E_enc, raw.E_idx, mask, params.dec_layers, params.W_out_w, params.W_out_b; scale = 30.0)
        dec.logits_internal
    else
        S_mpnn = aa_convert(S)
        h_S = embed_tokens(S_mpnn, params.W_s)

        ar = if ar_mask !== nothing
            Float32.(ar_mask)
        else
            decoding_order === nothing && throw(ArgumentError("either ar_mask or decoding_order must be provided when S is given"))
            get_ar_mask(decoding_order)
        end

        h_V_dec = _decoder_conditional_forward(h_V_enc, h_E_enc, raw.E_idx, mask, h_S, params.dec_layers, ar)
        linear_lastdim(h_V_dec, params.W_out_w, params.W_out_b)
    end

    return (
        logits_internal = logits_internal,
        logits = aa_convert(logits_internal; rev = true),
        E_idx = raw.E_idx,
    )
end
