struct EdgeProjectionParams{TW<:AbstractMatrix, TV<:AbstractVector}
    positional_w::TW
    positional_b::TV
    edge_w::TW
    norm_scale::TV
    norm_offset::TV
end

function project_edge_embeddings(
    positional_onehot::AbstractArray{<:Real, 3},
    rbf_all::AbstractArray{<:Real, 3},
    params::EdgeProjectionParams;
    eps::Real = 1e-5,
)
    E_positional = linear_lastdim(positional_onehot, params.positional_w, params.positional_b)
    E_concat = cat(E_positional, rbf_all; dims = 3)
    E_emb = linear_lastdim(E_concat, params.edge_w, nothing)
    E_norm = layernorm_lastdim(E_emb, params.norm_scale, params.norm_offset; eps = eps)
    return (E_positional = E_positional, E_concat = E_concat, E_emb = E_emb, E_norm = E_norm)
end

function initial_edge_state(E_norm::AbstractArray{<:Real, 3}, W_e_w::AbstractMatrix{<:Real}, W_e_b::AbstractVector{<:Real})
    return linear_lastdim(E_norm, W_e_w, W_e_b)
end
