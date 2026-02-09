function sample_with_gumbel(
    params::ProteinMPNNParams,
    X::AbstractArray{<:Real, 3},
    mask::AbstractVector{<:Real},
    residue_idx::AbstractVector{<:Integer},
    chain_idx::AbstractVector{<:Integer};
    decoding_order::AbstractArray{<:Integer},
    temperature::Real = 0.1,
    bias::Union{Nothing, AbstractArray{<:Real, 2}} = nothing,
    gumbel_noise::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
)
    raw = raw_edge_features(X, mask, residue_idx, chain_idx; top_k = params.k_neighbors, num_rbf = 16)
    projected = project_edge_embeddings(raw.positional_onehot, raw.rbf_all, params.edge_projection; eps = 1e-5)
    h_E0 = initial_edge_state(projected.E_norm, params.W_e_w, params.W_e_b)
    h_V0 = zeros(Float32, size(h_E0, 1), size(h_E0, 3))

    enc = encoder_stack_forward(h_V0, h_E0, raw.E_idx, mask, raw.mask_attend, params.enc_layers; scale = 30.0)
    h_V_enc, h_E_enc = enc.h_V, enc.h_E

    t = ndims(decoding_order) == 1 ? reshape(Int.(decoding_order), :, 1) : Int.(decoding_order)
    ar = get_ar_mask(t)
    masks = autoregressive_masks(mask, raw.E_idx, t)
    mask_bw, mask_fw = masks.mask_bw, masks.mask_fw

    L = size(h_V_enc, 1)
    D = size(h_V_enc, 2)
    K = size(raw.E_idx, 2)
    n_dec = length(params.dec_layers)

    h_EX_encoder = cat_neighbors_nodes(zeros(Float32, size(h_V_enc)), h_E_enc, raw.E_idx)
    h_EXV_encoder = cat_neighbors_nodes(h_V_enc, h_EX_encoder, raw.E_idx)
    h_EXV_encoder = reshape(mask_fw, L, K, 1) .* h_EXV_encoder

    h_S = zeros(Float32, L, D)
    h_V_layers = Vector{Matrix{Float32}}(undef, n_dec + 1)
    h_V_layers[1] = copy(h_V_enc)
    for i in 2:(n_dec + 1)
        h_V_layers[i] = zeros(Float32, L, D)
    end
    S_out = zeros(Float32, L, 21)
    logits_out = zeros(Float32, L, 21)

    if gumbel_noise !== nothing
        size(gumbel_noise, 1) == size(t, 1) || throw(ArgumentError("gumbel_noise first dimension must match decoding steps"))
        size(gumbel_noise, 3) == 21 || throw(ArgumentError("gumbel_noise last dimension must be 21"))
    end

    for step in 1:size(t, 1)
        t_group = vec(t[step, :])
        G = length(t_group)
        E_idx_t = raw.E_idx[t_group, :]
        h_EXV_encoder_t = h_EXV_encoder[t_group, :, :]
        mask_t = mask[t_group]
        mask_bw_t = mask_bw[t_group, :]
        h_ES_t = cat_neighbors_nodes(h_S, h_E_enc[t_group, :, :], E_idx_t)

        h_V_t = zeros(Float32, G, D)
        for l in 1:n_dec
            h_V_l = h_V_layers[l]
            h_ESV_decoder_t = cat_neighbors_nodes(h_V_l, h_ES_t, E_idx_t)
            h_ESV_t = reshape(mask_bw_t, G, K, 1) .* h_ESV_decoder_t .+ h_EXV_encoder_t
            h_V_t = dec_layer_forward(h_V_l[t_group, :], h_ESV_t, mask_t, params.dec_layers[l]; scale = 30.0)
            h_V_layers[l + 1][t_group, :] = h_V_t
        end

        logits_t = linear_lastdim(h_V_t, params.W_out_w, params.W_out_b)
        logits_out[t_group, :] = logits_t

        logits_sample = copy(logits_t)
        if bias !== nothing
            logits_sample .+= bias[t_group, :]
        end
        logits_sample ./= Float32(temperature)
        if gumbel_noise !== nothing
            logits_sample .+= Float32.(gumbel_noise[step, 1:G, :])
        end

        logits_mean = vec(mean(logits_sample; dims = 1))
        aa_idx = argmax(logits_mean[1:20])
        S_t = zeros(Float32, G, 21)
        S_t[:, aa_idx] .= 1f0
        h_S[t_group, :] = embed_tokens(S_t, params.W_s)
        S_out[t_group, :] = S_t
    end

    return (S = S_out, logits_internal = logits_out, decoding_order = t, ar_mask = ar)
end
