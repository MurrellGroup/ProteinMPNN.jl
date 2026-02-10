struct PositionWiseFFParams{
    TW1<:AbstractMatrix,
    TV1<:AbstractVector,
    TW2<:AbstractMatrix,
    TV2<:AbstractVector,
}
    W_in_w::TW1
    W_in_b::TV1
    W_out_w::TW2
    W_out_b::TV2
end

struct EncLayerParams{
    TW<:AbstractMatrix,
    TV<:AbstractVector,
}
    W1_w::TW
    W1_b::TV
    W2_w::TW
    W2_b::TV
    W3_w::TW
    W3_b::TV
    W11_w::TW
    W11_b::TV
    W12_w::TW
    W12_b::TV
    W13_w::TW
    W13_b::TV
    norm1_scale::TV
    norm1_offset::TV
    norm2_scale::TV
    norm2_offset::TV
    norm3_scale::TV
    norm3_offset::TV
    dense::PositionWiseFFParams
end

gelu_exact(x::Real) = Float32(0.5f0 * x * (1f0 + erf(Float32(x) / sqrt(2f0))))
gelu_exact(x::AbstractArray{<:Real}) = gelu_exact.(x)

function gather_nodes_by_edge(
    node_features::AbstractMatrix{<:Real},
    E_idx::AbstractMatrix{<:Integer};
    zero_based::Bool = false,
)
    L, K = size(E_idx)
    N = size(node_features, 1)
    C = size(node_features, 2)
    out = Array{Float32}(undef, L, K, C)
    @inbounds for i in 1:L, k in 1:K
        idx = Int(E_idx[i, k]) + (zero_based ? 1 : 0)
        1 <= idx <= N || throw(ArgumentError("neighbor index out of bounds"))
        for c in 1:C
            out[i, k, c] = Float32(node_features[idx, c])
        end
    end
    return out
end

function cat_neighbors_nodes(
    h_nodes::AbstractMatrix{<:Real},
    h_neighbors::AbstractArray{<:Real, 3},
    E_idx::AbstractMatrix{<:Integer};
    zero_based::Bool = false,
)
    L, K, Cn = size(h_neighbors)
    size(E_idx) == (L, K) || throw(ArgumentError("E_idx must have shape (L,K)"))
    Cg = size(h_nodes, 2)
    N = size(h_nodes, 1)
    offset = zero_based ? 1 : 0
    out = Array{Float32}(undef, L, K, Cn + Cg)
    @inbounds for i in 1:L, k in 1:K
        idx = Int(E_idx[i, k]) + offset
        1 <= idx <= N || throw(ArgumentError("neighbor index out of bounds"))
        for c in 1:Cn
            out[i, k, c] = Float32(h_neighbors[i, k, c])
        end
        for c in 1:Cg
            out[i, k, Cn + c] = Float32(h_nodes[idx, c])
        end
    end
    return out
end

function _encoder_message_input(
    h_V::AbstractMatrix{<:Real},
    h_E::AbstractArray{<:Real, 3},
    E_idx::AbstractMatrix{<:Integer},
)
    L, K, Ce = size(h_E)
    D = size(h_V, 2)
    size(h_V, 1) == L || throw(ArgumentError("h_V rows must match h_E rows"))
    size(E_idx) == (L, K) || throw(ArgumentError("E_idx must have shape (L,K)"))
    N = size(h_V, 1)
    out = Array{Float32}(undef, L, K, D + Ce + D)
    @inbounds for i in 1:L, k in 1:K
        idx = Int(E_idx[i, k])
        1 <= idx <= N || throw(ArgumentError("neighbor index out of bounds"))
        for c in 1:D
            out[i, k, c] = Float32(h_V[i, c])
        end
        for c in 1:Ce
            out[i, k, D + c] = Float32(h_E[i, k, c])
        end
        for c in 1:D
            out[i, k, D + Ce + c] = Float32(h_V[idx, c])
        end
    end
    return out
end

function positionwise_ff(x::AbstractMatrix{<:Real}, params::PositionWiseFFParams)
    h = linear_lastdim(x, params.W_in_w, params.W_in_b)
    h = gelu_exact(h)
    return linear_lastdim(h, params.W_out_w, params.W_out_b)
end

function enc_layer_forward(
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

    h_Vf = h_V isa AbstractMatrix{Float32} ? h_V : Float32.(h_V)
    h_Ef = h_E isa AbstractArray{Float32, 3} ? h_E : Float32.(h_E)

    h_EV_full = _encoder_message_input(h_Vf, h_Ef, E_idx)

    h_message = linear_lastdim(gelu_exact(linear_lastdim(gelu_exact(linear_lastdim(h_EV_full, params.W1_w, params.W1_b)), params.W2_w, params.W2_b)), params.W3_w, params.W3_b)
    @inbounds for i in 1:L, k in 1:K, c in 1:size(h_message, 3)
        h_message[i, k, c] *= Float32(mask_attend[i, k])
    end
    dh = dropdims(sum(h_message; dims = 2), dims = 2) ./ Float32(scale)
    h_V1 = layernorm_lastdim(h_Vf .+ dh, params.norm1_scale, params.norm1_offset; eps = 1e-5)

    dh2 = positionwise_ff(h_V1, params.dense)
    h_V2 = layernorm_lastdim(h_V1 .+ dh2, params.norm2_scale, params.norm2_offset; eps = 1e-5)
    @inbounds for i in 1:L, c in 1:size(h_V2, 2)
        h_V2[i, c] *= Float32(mask_V[i])
    end

    h_EV_full2 = _encoder_message_input(h_V2, h_Ef, E_idx)

    h_message2 = linear_lastdim(gelu_exact(linear_lastdim(gelu_exact(linear_lastdim(h_EV_full2, params.W11_w, params.W11_b)), params.W12_w, params.W12_b)), params.W13_w, params.W13_b)
    h_E2 = layernorm_lastdim(h_Ef .+ h_message2, params.norm3_scale, params.norm3_offset; eps = 1e-5)
    return (h_V = h_V2, h_E = h_E2)
end

function encoder_stack_forward(
    h_V0::AbstractMatrix{<:Real},
    h_E0::AbstractArray{<:Real, 3},
    E_idx::AbstractMatrix{<:Integer},
    mask_V::AbstractVector{<:Real},
    mask_attend::AbstractMatrix{<:Real},
    layers::AbstractVector{<:EncLayerParams};
    scale::Real = 30.0,
)
    h_V = Float32.(h_V0)
    h_E = Float32.(h_E0)
    h_V_states = Vector{Array{Float32, 2}}(undef, length(layers) + 1)
    h_E_states = Vector{Array{Float32, 3}}(undef, length(layers) + 1)
    h_V_states[1] = copy(h_V)
    h_E_states[1] = copy(h_E)

    for (i, layer) in enumerate(layers)
        out = enc_layer_forward(h_V, h_E, E_idx, mask_V, mask_attend, layer; scale = scale)
        h_V, h_E = out.h_V, out.h_E
        h_V_states[i + 1] = copy(h_V)
        h_E_states[i + 1] = copy(h_E)
    end
    return (h_V = h_V, h_E = h_E, h_V_states = h_V_states, h_E_states = h_E_states)
end
