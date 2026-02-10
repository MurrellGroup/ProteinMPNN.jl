struct DecLayerParams{
    TW<:AbstractMatrix,
    TV<:AbstractVector,
}
    W1_w::TW
    W1_b::TV
    W2_w::TW
    W2_b::TV
    W3_w::TW
    W3_b::TV
    norm1_scale::TV
    norm1_offset::TV
    norm2_scale::TV
    norm2_offset::TV
    dense::PositionWiseFFParams
end

function _decoder_message_input(
    h_V::AbstractMatrix{<:Real},
    h_E::AbstractArray{<:Real, 3},
)
    L, K, Ce = size(h_E)
    D = size(h_V, 2)
    size(h_V, 1) == L || throw(ArgumentError("h_V rows must match h_E rows"))
    out = Array{Float32}(undef, L, K, D + Ce)
    @inbounds for i in 1:L, k in 1:K
        for c in 1:D
            out[i, k, c] = Float32(h_V[i, c])
        end
        for c in 1:Ce
            out[i, k, D + c] = Float32(h_E[i, k, c])
        end
    end
    return out
end

function dec_layer_forward(
    h_V::AbstractMatrix{<:Real},
    h_E::AbstractArray{<:Real, 3},
    mask_V::AbstractVector{<:Real},
    params::DecLayerParams;
    scale::Real = 30.0,
)
    L, K, _ = size(h_E)
    size(h_V, 1) == L || throw(ArgumentError("h_V rows must match h_E rows"))
    length(mask_V) == L || throw(ArgumentError("mask_V length must match L"))

    h_Vf = h_V isa AbstractMatrix{Float32} ? h_V : Float32.(h_V)
    h_EV = _decoder_message_input(h_Vf, h_E)
    h_message = linear_lastdim(gelu_exact(linear_lastdim(gelu_exact(linear_lastdim(h_EV, params.W1_w, params.W1_b)), params.W2_w, params.W2_b)), params.W3_w, params.W3_b)

    dh = dropdims(sum(h_message; dims = 2), dims = 2) ./ Float32(scale)
    h_V1 = layernorm_lastdim(h_Vf .+ dh, params.norm1_scale, params.norm1_offset; eps = 1e-5)

    dh2 = positionwise_ff(h_V1, params.dense)
    h_V2 = layernorm_lastdim(h_V1 .+ dh2, params.norm2_scale, params.norm2_offset; eps = 1e-5)
    @inbounds for i in 1:L, c in 1:size(h_V2, 2)
        h_V2[i, c] *= Float32(mask_V[i])
    end
    return h_V2
end

function unconditional_decoder_forward(
    h_V_enc::AbstractMatrix{<:Real},
    h_E_enc::AbstractArray{<:Real, 3},
    E_idx::AbstractMatrix{<:Integer},
    mask_V::AbstractVector{<:Real},
    dec_layers::AbstractVector{<:DecLayerParams},
    W_out_w::AbstractMatrix{<:Real},
    W_out_b::AbstractVector{<:Real};
    scale::Real = 30.0,
)
    h_EX_encoder = cat_neighbors_nodes(zeros(Float32, size(h_V_enc)), h_E_enc, E_idx)
    h_EXV_encoder = cat_neighbors_nodes(h_V_enc, h_EX_encoder, E_idx)

    h_V = Float32.(h_V_enc)
    h_V_states = Vector{Array{Float32, 2}}(undef, length(dec_layers) + 1)
    h_V_states[1] = copy(h_V)
    for (i, layer) in enumerate(dec_layers)
        h_V = dec_layer_forward(h_V, h_EXV_encoder, mask_V, layer; scale = scale)
        h_V_states[i + 1] = copy(h_V)
    end
    logits_internal = linear_lastdim(h_V, W_out_w, W_out_b)
    return (
        h_EX_encoder = h_EX_encoder,
        h_EXV_encoder = h_EXV_encoder,
        h_V_states = h_V_states,
        h_V_final = h_V,
        logits_internal = logits_internal,
    )
end
