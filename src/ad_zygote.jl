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
