@inline function _sample_gumbel!(rng::AbstractRNG, out::AbstractMatrix{Float32})
    eps = 1f-6
    rand!(rng, out)
    @inbounds for i in axes(out, 1), j in axes(out, 2)
        u = clamp(out[i, j], eps, 1f0 - eps)
        out[i, j] = -log(-log(u))
    end
    return out
end

@inline function _validated_temperature(temperature::Real)
    t = Float32(temperature)
    isfinite(t) || throw(ArgumentError("temperature must be finite, got $temperature"))
    t > 0f0 || throw(ArgumentError("temperature must be > 0, got $temperature"))
    return t
end

struct SamplingStepContext{R<:AbstractRNG}
    step::Int
    position::Int
    positions::Vector{Int}
    logits_mpnn::Vector{Float32}
    logits_af::Vector{Float32}
    logits_mpnn_per_position::Matrix{Float32}
    logits_af_per_position::Matrix{Float32}
    temperature::Float32
    tied::Bool
    rng::R
end

@inline function _char_to_mpnn_index(aa::Char)
    idx = findfirst(==(uppercase(aa)), MPNN_ALPHABET)
    idx === nothing && throw(ArgumentError("unknown amino acid '$aa' returned by aa_selector"))
    idx <= 20 || throw(ArgumentError("aa_selector returned '$aa' (index $idx), but only the 20 standard amino acids are allowed"))
    return Int(idx)
end

@inline function _aa_choice_to_mpnn_index(choice)
    if choice isa Integer
        idx = Int(choice)
        1 <= idx <= 20 || throw(ArgumentError("aa_selector integer output must be in 1:20, got $choice"))
        return idx
    elseif choice isa Char
        return _char_to_mpnn_index(choice)
    elseif choice isa Symbol
        s = String(choice)
        length(s) == 1 || throw(ArgumentError("aa_selector Symbol output must be one-letter amino acid code"))
        return _char_to_mpnn_index(s[1])
    elseif choice isa AbstractString
        s = strip(String(choice))
        length(s) == 1 || throw(ArgumentError("aa_selector string output must be one-letter amino acid code"))
        return _char_to_mpnn_index(s[1])
    else
        throw(ArgumentError("unsupported aa_selector output type: $(typeof(choice)); expected Int(1:20), Char, Symbol, or one-letter String"))
    end
end

@inline function _default_aa_index_from_logits(logits::AbstractVector{<:Real})
    aa_idx = 1
    best = Float32(logits[1])
    @inbounds for a in 2:20
        v = Float32(logits[a])
        if v > best
            best = v
            aa_idx = a
        end
    end
    return aa_idx
end

function _invoke_aa_selector(aa_selector::Function, ctx::SamplingStepContext)
    if applicable(aa_selector, ctx.position, ctx.logits_af)
        return aa_selector(ctx.position, ctx.logits_af)
    elseif applicable(aa_selector, ctx)
        return aa_selector(ctx)
    end
    throw(
        ArgumentError(
            "aa_selector must accept either (position::Int, logits_af::AbstractVector) " *
            "or a single SamplingStepContext argument",
        ),
    )
end

function _encode_sampling_context(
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
    h_V_enc, h_E_enc = enc.h_V, enc.h_E

    h_EX_encoder = cat_neighbors_nodes(zeros(Float32, size(h_V_enc)), h_E_enc, raw.E_idx)
    h_EXV_encoder = cat_neighbors_nodes(h_V_enc, h_EX_encoder, raw.E_idx)
    return (
        E_idx = raw.E_idx,
        mask = Float32.(mask),
        h_V_enc = h_V_enc,
        h_E_enc = h_E_enc,
        h_EXV_encoder = h_EXV_encoder,
    )
end

@inline function _as_order_matrix(decoding_order::AbstractArray{<:Integer})
    if ndims(decoding_order) == 1
        v = decoding_order isa Vector{Int} ? decoding_order : Int.(decoding_order)
        return reshape(v, :, 1)
    end
    return decoding_order isa Matrix{Int} ? decoding_order : Int.(decoding_order)
end

@inline function _gelu_inplace!(x::AbstractArray{Float32})
    inv_sqrt2 = 0.70710677f0
    @inbounds for i in eachindex(x)
        v = x[i]
        x[i] = 0.5f0 * v * (1f0 + erf(v * inv_sqrt2))
    end
    return x
end

function _linear_lastdim_inplace!(
    y::AbstractArray{Float32},
    x::AbstractArray{Float32},
    w::AbstractMatrix{<:Real},
    b::Union{Nothing, AbstractVector{<:Real}} = nothing,
)
    size(x, ndims(x)) == size(w, 1) || throw(ArgumentError("last dim of x must match first dim of w"))
    size(y) == (Base.front(size(x))..., size(w, 2)) || throw(ArgumentError("output shape mismatch for linear_lastdim_inplace!"))

    x2 = reshape(x, :, size(w, 1))
    y2 = reshape(y, :, size(w, 2))
    mul!(y2, x2, w)
    if b !== nothing
        @inbounds for i in axes(y2, 1), o in axes(y2, 2)
            y2[i, o] += Float32(b[o])
        end
    end
    return y
end

function _layernorm_rows_inplace!(
    y::AbstractMatrix{Float32},
    x::AbstractMatrix{Float32},
    scale::AbstractVector{<:Real},
    offset::AbstractVector{<:Real};
    eps::Float32 = 1f-5,
)
    size(y) == size(x) || throw(ArgumentError("layernorm output/input shape mismatch"))
    C = size(x, 2)
    length(scale) == C || throw(ArgumentError("layernorm scale length mismatch"))
    length(offset) == C || throw(ArgumentError("layernorm offset length mismatch"))

    @inbounds for i in axes(x, 1)
        mean = 0f0
        for c in 1:C
            mean += x[i, c]
        end
        mean /= C

        var = 0f0
        for c in 1:C
            d = x[i, c] - mean
            var += d * d
        end
        var /= C
        inv_std = 1f0 / sqrt(var + eps)

        for c in 1:C
            xhat = (x[i, c] - mean) * inv_std
            y[i, c] = xhat * Float32(scale[c]) + Float32(offset[c])
        end
    end
    return y
end

function _positionwise_ff_inplace!(
    out::Matrix{Float32},
    x::Matrix{Float32},
    params::PositionWiseFFParams,
    hidden::Matrix{Float32},
)
    _linear_lastdim_inplace!(hidden, x, params.W_in_w, params.W_in_b)
    _gelu_inplace!(hidden)
    _linear_lastdim_inplace!(out, hidden, params.W_out_w, params.W_out_b)
    return out
end

function _dec_layer_forward_step!(
    out::Matrix{Float32},
    h_V_in::Matrix{Float32},
    h_E_in::Array{Float32, 3},
    mask_t::Vector{Float32},
    params::DecLayerParams,
    h_EV::Array{Float32, 3},
    t1::Array{Float32, 3},
    t2::Array{Float32, 3},
    h_message::Array{Float32, 3},
    dh::Matrix{Float32},
    h_V1::Matrix{Float32},
    ff_hidden::Matrix{Float32},
    ff_out::Matrix{Float32};
    scale::Float32 = 30f0,
)
    G, D = size(h_V_in)
    G2, K, Ce = size(h_E_in)
    G == G2 || throw(ArgumentError("decoder step h_V/h_E row mismatch"))
    size(out) == (G, D) || throw(ArgumentError("decoder step output shape mismatch"))
    length(mask_t) == G || throw(ArgumentError("decoder step mask length mismatch"))
    Ce == 3D || throw(ArgumentError("decoder step h_E channel mismatch"))

    @inbounds for i in 1:G, k in 1:K
        for c in 1:D
            h_EV[i, k, c] = h_V_in[i, c]
        end
        for c in 1:Ce
            h_EV[i, k, D + c] = h_E_in[i, k, c]
        end
    end

    _linear_lastdim_inplace!(t1, h_EV, params.W1_w, params.W1_b)
    _gelu_inplace!(t1)
    _linear_lastdim_inplace!(t2, t1, params.W2_w, params.W2_b)
    _gelu_inplace!(t2)
    _linear_lastdim_inplace!(h_message, t2, params.W3_w, params.W3_b)

    inv_scale = 1f0 / scale
    @inbounds for i in 1:G, c in 1:D
        acc = 0f0
        for k in 1:K
            acc += h_message[i, k, c]
        end
        dh[i, c] = acc * inv_scale
        h_V1[i, c] = h_V_in[i, c] + dh[i, c]
    end

    _layernorm_rows_inplace!(h_V1, h_V1, params.norm1_scale, params.norm1_offset; eps = 1f-5)
    _positionwise_ff_inplace!(ff_out, h_V1, params.dense, ff_hidden)

    @inbounds for i in 1:G, c in 1:D
        out[i, c] = h_V1[i, c] + ff_out[i, c]
    end
    _layernorm_rows_inplace!(out, out, params.norm2_scale, params.norm2_offset; eps = 1f-5)

    @inbounds for i in 1:G, c in 1:D
        out[i, c] *= mask_t[i]
    end
    return out
end

function _sample_with_gumbel_from_context(
    params::ProteinMPNNParams,
    ctx;
    decoding_order::AbstractMatrix{<:Integer},
    temperature::Real = 0.1,
    bias::Union{Nothing, AbstractArray{<:Real, 2}} = nothing,
    gumbel_noise::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
    aa_selector::Union{Nothing, Function} = nothing,
    rng::AbstractRNG = Random.default_rng(),
)
    t = _as_order_matrix(decoding_order)
    ar = get_ar_mask(t)
    masks = autoregressive_masks(ctx.mask, ctx.E_idx, t)
    mask_bw, mask_fw = masks.mask_bw, masks.mask_fw

    L = size(ctx.h_V_enc, 1)
    D = size(ctx.h_V_enc, 2)
    K = size(ctx.E_idx, 2)
    G = size(t, 2)
    n_dec = length(params.dec_layers)

    h_S = zeros(Float32, L, D)
    h_V_layers = Vector{Matrix{Float32}}(undef, n_dec + 1)
    h_V_layers[1] = copy(ctx.h_V_enc)
    for i in 2:(n_dec + 1)
        h_V_layers[i] = zeros(Float32, L, D)
    end
    S_out = zeros(Float32, L, 21)
    logits_out = zeros(Float32, L, 21)

    if gumbel_noise !== nothing
        size(gumbel_noise, 1) == size(t, 1) || throw(ArgumentError("gumbel_noise first dimension must match decoding steps"))
        size(gumbel_noise, 2) == G || throw(ArgumentError("gumbel_noise second dimension must match decoding group width"))
        size(gumbel_noise, 3) == 21 || throw(ArgumentError("gumbel_noise last dimension must be 21"))
    end
    t_temp = _validated_temperature(temperature)
    gbuf = zeros(Float32, G, 21)
    logits_select_mean = zeros(Float32, 21)
    logits_mpnn_mean = zeros(Float32, 21)
    inv_temp = 1f0 / t_temp
    slot_of_g = Vector{Int}(undef, G)
    active_positions = Vector{Int}(undef, G)
    logits_mpnn_active = Matrix{Float32}(undef, G, 21)

    E_idx_t = Matrix{Int}(undef, G, K)
    mask_t = Vector{Float32}(undef, G)
    mask_bw_t = Matrix{Float32}(undef, G, K)
    h_ES_t = Array{Float32}(undef, G, K, 2D)
    h_ESV_t = Array{Float32}(undef, G, K, 3D)
    h_V_prev_t = Matrix{Float32}(undef, G, D)
    h_V_t = Matrix{Float32}(undef, G, D)
    logits_t = Matrix{Float32}(undef, G, 21)
    h_EV = Array{Float32}(undef, G, K, 4D)
    t1 = Array{Float32}(undef, G, K, D)
    t2 = Array{Float32}(undef, G, K, D)
    h_message = Array{Float32}(undef, G, K, D)
    dh = Matrix{Float32}(undef, G, D)
    h_V1 = Matrix{Float32}(undef, G, D)
    ff_hidden = Matrix{Float32}(undef, G, size(params.dec_layers[1].dense.W_in_w, 2))
    ff_out = Matrix{Float32}(undef, G, D)
    is_active = Vector{Bool}(undef, G)

    for step in 1:size(t, 1)
        t_group = @view t[step, :]
        active_count = 0

        @inbounds for g in 1:G
            pos = t_group[g]
            if pos <= 0
                is_active[g] = false
                slot_of_g[g] = 0
                mask_t[g] = 0f0
                for k in 1:K
                    E_idx_t[g, k] = 1
                    mask_bw_t[g, k] = 0f0
                    for c in 1:(2D)
                        h_ES_t[g, k, c] = 0f0
                    end
                end
                continue
            end
            is_active[g] = true
            active_count += 1
            slot_of_g[g] = active_count
            active_positions[active_count] = pos
            mask_t[g] = ctx.mask[pos]
            for k in 1:K
                nbr = ctx.E_idx[pos, k]
                E_idx_t[g, k] = nbr
                mask_bw_t[g, k] = mask_bw[pos, k]
                for c in 1:D
                    h_ES_t[g, k, c] = ctx.h_E_enc[pos, k, c]
                    h_ES_t[g, k, D + c] = h_S[nbr, c]
                end
            end
        end

        for l in 1:n_dec
            h_V_l = h_V_layers[l]

            @inbounds for g in 1:G
                if !is_active[g]
                    for c in 1:D
                        h_V_prev_t[g, c] = 0f0
                    end
                    for k in 1:K, c in 1:(3D)
                        h_ESV_t[g, k, c] = 0f0
                    end
                    continue
                end
                pos = t_group[g]
                for c in 1:D
                    h_V_prev_t[g, c] = h_V_l[pos, c]
                end
                for k in 1:K
                    nbr = E_idx_t[g, k]
                    m = mask_bw_t[g, k]
                    fw = mask_fw[pos, k]
                    for c in 1:(2D)
                        h_ESV_t[g, k, c] = m * h_ES_t[g, k, c] + fw * ctx.h_EXV_encoder[pos, k, c]
                    end
                    for c in 1:D
                        h_ESV_t[g, k, 2D + c] = m * h_V_l[nbr, c] + fw * ctx.h_EXV_encoder[pos, k, 2D + c]
                    end
                end
            end

            _dec_layer_forward_step!(
                h_V_t,
                h_V_prev_t,
                h_ESV_t,
                mask_t,
                params.dec_layers[l],
                h_EV,
                t1,
                t2,
                h_message,
                dh,
                h_V1,
                ff_hidden,
                ff_out;
                scale = 30f0,
            )

            @inbounds for g in 1:G
                is_active[g] || continue
                pos = t_group[g]
                for c in 1:D
                    h_V_layers[l + 1][pos, c] = h_V_t[g, c]
                end
            end
        end

        _linear_lastdim_inplace!(logits_t, h_V_t, params.W_out_w, params.W_out_b)
        @inbounds for g in 1:G
            is_active[g] || continue
            pos = t_group[g]
            for a in 1:21
                logits_out[pos, a] = logits_t[g, a]
            end
        end

        active_count > 0 || continue

        if gumbel_noise === nothing
            _sample_gumbel!(rng, gbuf)
        end
        fill!(logits_select_mean, 0f0)
        fill!(logits_mpnn_mean, 0f0)
        @inbounds for g in 1:G
            is_active[g] || continue
            slot = slot_of_g[g]
            pos = t_group[g]
            for a in 1:21
                v_mpnn = Float32(logits_t[g, a])
                if bias !== nothing
                    v_mpnn += Float32(bias[pos, a])
                end
                aa_selector !== nothing && (logits_mpnn_active[slot, a] = v_mpnn)
                logits_mpnn_mean[a] += v_mpnn
                v = v_mpnn * inv_temp
                if gumbel_noise === nothing
                    v += gbuf[g, a]
                else
                    v += Float32(gumbel_noise[step, g, a])
                end
                logits_select_mean[a] += v
            end
        end
        @inbounds for a in 1:21
            logits_select_mean[a] /= active_count
            logits_mpnn_mean[a] /= active_count
        end

        aa_idx = if aa_selector === nothing
            _default_aa_index_from_logits(logits_select_mean)
        else
            pos_vec = collect(view(active_positions, 1:active_count))
            mpnn_per_pos = copy(view(logits_mpnn_active, 1:active_count, :))
            ctx_step = SamplingStepContext(
                step,
                pos_vec[1],
                pos_vec,
                copy(logits_mpnn_mean),
                Vector{Float32}(aa_convert(logits_mpnn_mean; rev = true)),
                mpnn_per_pos,
                Matrix{Float32}(aa_convert(mpnn_per_pos; rev = true)),
                t_temp,
                active_count > 1,
                rng,
            )
            _aa_choice_to_mpnn_index(_invoke_aa_selector(aa_selector, ctx_step))
        end

        @inbounds for g in 1:G
            is_active[g] || continue
            pos = t_group[g]
            S_out[pos, aa_idx] = 1f0
            for d in 1:D
                h_S[pos, d] = Float32(params.W_s[aa_idx, d])
            end
        end
    end

    return (S = S_out, logits_internal = logits_out, decoding_order = t, ar_mask = ar)
end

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
    aa_selector::Union{Nothing, Function} = nothing,
    rng::AbstractRNG = Random.default_rng(),
)
    temp = _validated_temperature(temperature)
    ctx = _encode_sampling_context(params, X, mask, residue_idx, chain_idx)
    return _sample_with_gumbel_from_context(
        params,
        ctx;
        decoding_order = _as_order_matrix(decoding_order),
        temperature = temp,
        bias = bias,
        gumbel_noise = gumbel_noise,
        aa_selector = aa_selector,
        rng = rng,
    )
end

@inline function _reshape_row_major(v::AbstractVector{T}, rows::Integer, cols::Integer) where {T}
    r = Int(rows)
    c = Int(cols)
    length(v) == r * c || throw(ArgumentError("vector length mismatch for row-major reshape"))
    return permutedims(reshape(v, c, r), (2, 1))
end

function _default_decoding_order(
    inputs::PreparedMPNNInputs,
    rng::AbstractRNG;
    fixed_positions::AbstractVector{<:Integer} = inputs.fix_pos,
    tied_groups::AbstractVector{<:AbstractVector{<:Integer}} = homooligomer_tie_groups(inputs),
)
    return make_decoding_order(
        inputs;
        fixed_positions = fixed_positions,
        tied_groups = tied_groups,
        rng = rng,
    )
end

function _mask_for_scoring(inputs::PreparedMPNNInputs; fixed_positions::AbstractVector{<:Integer} = inputs.fix_pos)
    m = copy(Float32.(inputs.mask))
    @inbounds for p in fixed_positions
        1 <= p <= length(m) || continue
        m[p] = 0f0
    end
    return m
end

function _score_and_seqid(
    logits_af::AbstractArray{<:Real, 3},
    S_af::AbstractArray{<:Real, 3},
    inputs::PreparedMPNNInputs;
    fixed_positions::AbstractVector{<:Integer} = inputs.fix_pos,
)
    B, L, C = size(logits_af)
    C == 21 || throw(ArgumentError("logits last dimension must be 21"))
    size(S_af) == size(logits_af) || throw(ArgumentError("S/logits size mismatch"))

    mask = _mask_for_scoring(inputs; fixed_positions = fixed_positions)
    denom = sum(mask) + 1f-8
    score = zeros(Float32, B)
    seqid = zeros(Float32, B)

    @inbounds for b in 1:B
        score_acc = 0f0
        seqid_acc = 0f0
        for i in 1:L
            m = mask[i]
            m <= 0f0 && continue

            vmax = logits_af[b, i, 1]
            for a in 2:21
                v = Float32(logits_af[b, i, a])
                vmax = v > vmax ? v : vmax
            end
            z = 0f0
            for a in 1:21
                z += exp(Float32(logits_af[b, i, a]) - vmax)
            end
            lse = vmax + log(z)

            ce = 0f0
            for a in 1:20
                ce -= Float32(S_af[b, i, a]) * (Float32(logits_af[b, i, a]) - lse)
            end
            score_acc += ce

            native_idx = Int(inputs.S[i]) + 1
            sample_idx = argmax(view(S_af, b, i, 1:20))
            seqid_acc += sample_idx == native_idx ? 1f0 : 0f0
        end
        score[b] = score_acc / denom
        seqid[b] = seqid_acc / denom
    end

    return score, seqid
end

function _seq_strings(S_af::AbstractArray{<:Real, 3}, lengths::AbstractVector{<:Integer}, tied_lengths::Bool)
    B, L, C = size(S_af)
    C == 21 || throw(ArgumentError("S last dimension must be 21"))
    sum(lengths) == L || throw(ArgumentError("lengths do not sum to sequence length"))

    seqs = Vector{String}(undef, B)
    aa_chars = collect(AF_ALPHABET)
    @inbounds for b in 1:B
        chars = Vector{Char}(undef, L)
        for i in 1:L
            idx = argmax(view(S_af, b, i, 1:20))
            chars[i] = aa_chars[idx]
        end

        if length(lengths) > 1
            parts = String[]
            start = 1
            for len in lengths
                stop = start + Int(len) - 1
                push!(parts, join(chars[start:stop]))
                start = stop + 1
            end
            seqs[b] = tied_lengths ? parts[1] : join(parts, "/")
        else
            seqs[b] = join(chars)
        end
    end
    return seqs
end

function _resolve_prepared_inputs(model::ProteinMPNNModel, inputs::Union{Nothing, PreparedMPNNInputs})
    if inputs !== nothing
        return inputs
    end
    model.prepared_inputs === nothing && throw(ArgumentError("No prepared inputs are cached on model. Call prep_inputs(model; ...) or pass inputs=..."))
    return model.prepared_inputs::PreparedMPNNInputs
end

function sample_parallel(
    model::ProteinMPNNModel;
    inputs::Union{Nothing, PreparedMPNNInputs} = nothing,
    batch::Integer = 10,
    temperature::Real = 0.1,
    rescore::Bool = false,
    decoding_order::Union{Nothing, AbstractArray{<:Integer}} = nothing,
    design::Union{Nothing, DesignSpec} = nothing,
    fixed = nothing,
    designable = nothing,
    redesign_subseq = nothing,
    tied = nothing,
    numbering::Symbol = :pdb,
    bias::Union{Nothing, AbstractArray{<:Real}} = nothing,
    global_bias::Union{Nothing, AbstractVector{<:Real}} = nothing,
    chain_bias::Union{Nothing, AbstractDict} = nothing,
    position_bias::Union{Nothing, AbstractArray{<:Real, 2}} = nothing,
    exclude_aa = nothing,
    exclude_aa_chain::Union{Nothing, AbstractDict} = nothing,
    exclude_aa_pos::Union{Nothing, AbstractDict} = nothing,
    gumbel_noise::Union{Nothing, AbstractArray{<:Real, 4}} = nothing,
    aa_selector::Union{Nothing, Function} = nothing,
    rng::AbstractRNG = Random.default_rng(),
)
    prepared = _resolve_prepared_inputs(model, inputs)
    B = Int(batch)
    B > 0 || throw(ArgumentError("batch must be positive"))
    temp = _validated_temperature(temperature)

    if gumbel_noise !== nothing
        size(gumbel_noise, 1) == B || throw(ArgumentError("gumbel_noise first dimension must equal batch"))
    end

    L = length(prepared.S)
    S_internal = zeros(Float32, B, L, 21)
    logits_internal = zeros(Float32, B, L, 21)
    orders = Vector{Matrix{Int}}(undef, B)

    use_control_spec = (
        design !== nothing ||
        fixed !== nothing || designable !== nothing || redesign_subseq !== nothing || tied !== nothing ||
        global_bias !== nothing || chain_bias !== nothing || position_bias !== nothing ||
        exclude_aa !== nothing || exclude_aa_chain !== nothing || exclude_aa_pos !== nothing
    )
    design_spec = if design !== nothing
        design
    elseif use_control_spec
        make_design_spec(
            prepared;
            fixed = fixed,
            designable = designable,
            redesign_subseq = redesign_subseq,
            tied = tied,
            numbering = numbering,
            global_bias = global_bias,
            chain_bias = chain_bias,
            position_bias = position_bias,
            exclude_aa = exclude_aa,
            exclude_aa_chain = exclude_aa_chain,
            exclude_aa_pos = exclude_aa_pos,
        )
    else
        nothing
    end

    bias_af = if bias !== nothing
        Float32.(bias)
    elseif design_spec !== nothing && design_spec.bias_af !== nothing
        design_spec.bias_af
    else
        prepared.bias
    end
    size(bias_af, 1) == L || throw(ArgumentError("bias must have L rows"))
    size(bias_af, 2) in (20, 21) || throw(ArgumentError("bias must have 20 or 21 columns"))
    bias_internal = aa_convert(bias_af)
    ctx = _encode_sampling_context(
        model.params,
        prepared.X,
        prepared.mask,
        prepared.residue_idx,
        prepared.chain_idx,
    )

    fixed_order = decoding_order === nothing ? nothing : _as_order_matrix(decoding_order)
    fixed_positions = design_spec === nothing ? prepared.fix_pos : design_spec.fixed_positions
    tied_groups = design_spec === nothing ? homooligomer_tie_groups(prepared) : design_spec.tied_groups
    if Threads.nthreads() > 1 && B > 1
        order_inputs = Vector{Matrix{Int}}(undef, B)
        if fixed_order === nothing
            for b in 1:B
                order_inputs[b] = _default_decoding_order(
                    prepared,
                    rng;
                    fixed_positions = fixed_positions,
                    tied_groups = tied_groups,
                )
            end
        else
            for b in 1:B
                order_inputs[b] = fixed_order
            end
        end
        rng_seeds = rand(rng, UInt64, B)

        Threads.@threads for b in 1:B
            gumbel_b = gumbel_noise === nothing ? nothing : view(gumbel_noise, b, :, :, :)
                out = _sample_with_gumbel_from_context(
                    model.params,
                    ctx;
                    decoding_order = order_inputs[b],
                    temperature = temp,
                    bias = bias_internal,
                    gumbel_noise = gumbel_b,
                    aa_selector = aa_selector,
                    rng = MersenneTwister(rng_seeds[b]),
            )
            S_internal[b, :, :] .= out.S
            logits_internal[b, :, :] .= out.logits_internal
            orders[b] = out.decoding_order
        end
    else
        for b in 1:B
            order_b = fixed_order === nothing ? _default_decoding_order(
                prepared,
                rng;
                fixed_positions = fixed_positions,
                tied_groups = tied_groups,
            ) : fixed_order
            gumbel_b = gumbel_noise === nothing ? nothing : view(gumbel_noise, b, :, :, :)
                out = _sample_with_gumbel_from_context(
                    model.params,
                    ctx;
                    decoding_order = order_b,
                    temperature = temp,
                    bias = bias_internal,
                    gumbel_noise = gumbel_b,
                    aa_selector = aa_selector,
                    rng = rng,
            )
            S_internal[b, :, :] .= out.S
            logits_internal[b, :, :] .= out.logits_internal
            orders[b] = out.decoding_order
        end
    end

    S_af = aa_convert(S_internal; rev = true)
    logits_af = aa_convert(logits_internal; rev = true)

    if rescore
        if Threads.nthreads() > 1 && B > 1
            Threads.@threads for b in 1:B
                rescored = score_logits(
                    model.params,
                    prepared.X,
                    prepared.mask,
                    prepared.residue_idx,
                    prepared.chain_idx;
                    S = S_af[b, :, :],
                    decoding_order = orders[b],
                )
                logits_internal[b, :, :] .= rescored.logits_internal
                logits_af[b, :, :] .= rescored.logits
            end
        else
            for b in 1:B
                rescored = score_logits(
                    model.params,
                    prepared.X,
                    prepared.mask,
                    prepared.residue_idx,
                    prepared.chain_idx;
                    S = S_af[b, :, :],
                    decoding_order = orders[b],
                )
                logits_internal[b, :, :] .= rescored.logits_internal
                logits_af[b, :, :] .= rescored.logits
            end
        end
    end

    order0 = orders[1]
    decoding_order_batch = Array{Int}(undef, B, size(order0, 1), size(order0, 2))
    for b in 1:B
        size(orders[b]) == size(order0) || throw(ArgumentError("all decoding orders must have identical shape across batch"))
        decoding_order_batch[b, :, :] .= orders[b]
    end

    seq = _seq_strings(S_af, prepared.lengths, prepared.tied_lengths)
    score, seqid = _score_and_seqid(logits_af, S_af, prepared; fixed_positions = fixed_positions)
    return (
        S = S_af,
        logits = logits_af,
        logits_internal = logits_internal,
        decoding_order = decoding_order_batch,
        seq = seq,
        score = score,
        seqid = seqid,
    )
end

function _entropy_score(
    logits_af::AbstractMatrix{<:Real},
    inputs::PreparedMPNNInputs;
    fixed_positions::AbstractVector{<:Integer} = inputs.fix_pos,
)
    L, C = size(logits_af)
    C == 21 || throw(ArgumentError("logits last dimension must be 21"))
    mask = _mask_for_scoring(inputs; fixed_positions = fixed_positions)
    denom = sum(mask) + 1f-8
    acc = 0f0

    @inbounds for i in 1:L
        m = mask[i]
        m <= 0f0 && continue
        vmax = Float32(logits_af[i, 1])
        for a in 2:21
            v = Float32(logits_af[i, a])
            vmax = v > vmax ? v : vmax
        end
        z21 = 0f0
        for a in 1:20
            z21 += exp(Float32(logits_af[i, a]) - vmax)
        end
        z20 = z21
        z21 += exp(Float32(logits_af[i, 21]) - vmax)
        lse21 = vmax + log(z21)
        lse20 = vmax + log(z20)
        for a in 1:20
            q20 = exp(Float32(logits_af[i, a]) - lse20)
            logq = Float32(logits_af[i, a]) - lse21
            acc -= q20 * logq
        end
    end
    return acc / denom
end

function _prepare_S_from_seq(seq::AbstractString, inputs::PreparedMPNNInputs)
    L = length(inputs.S)
    seq_clean = uppercase(replace(seq, "/" => ""))
    if inputs.tied_lengths
        copies = length(inputs.lengths)
        if copies > 1 && length(seq_clean) == inputs.lengths[1]
            seq_clean = repeat(seq_clean, copies)
        end
    end

    positions = if length(seq_clean) == L
        collect(1:L)
    elseif length(seq_clean) == L - length(inputs.fix_pos)
        fixed = Set(inputs.fix_pos)
        [i for i in 1:L if !(i in fixed)]
    else
        throw(ArgumentError("sequence length $(length(seq_clean)) does not match expected $L (or $((L - length(inputs.fix_pos))) with fixed positions)"))
    end
    length(positions) == length(seq_clean) || throw(ArgumentError("sequence/position mapping mismatch"))

    S_idx = copy(inputs.S)
    @inbounds for (i, p) in enumerate(positions)
        aa = seq_clean[i]
        idx0 = get(AF_AA_ORDER, aa, nothing)
        idx0 === nothing && throw(ArgumentError("unknown amino acid '$aa' in sequence"))
        S_idx[p] = Int32(idx0)
    end
    return one_hot_aa(S_idx, 21)
end

function _normalize_S_input(S)
    if S isa AbstractVector{<:Integer}
        return one_hot_aa(S, 21)
    elseif S isa AbstractArray{<:Real, 2}
        size(S, 2) in (20, 21) || throw(ArgumentError("S must have 20 or 21 columns"))
        if size(S, 2) == 20
            pad = zeros(Float32, size(S, 1), 1)
            return cat(Float32.(S), pad; dims = 2)
        end
        return Float32.(S)
    else
        throw(ArgumentError("S must be integer indices or a (L,20/21) tensor"))
    end
end

function score(
    model::ProteinMPNNModel;
    inputs::Union{Nothing, PreparedMPNNInputs} = nothing,
    seq::Union{Nothing, AbstractString} = nothing,
    S = nothing,
    decoding_order::Union{Nothing, AbstractArray{<:Integer}} = nothing,
    ar_mask::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    rng::AbstractRNG = Random.default_rng(),
)
    prepared = _resolve_prepared_inputs(model, inputs)
    (seq !== nothing && S !== nothing) && throw(ArgumentError("Provide at most one of seq or S"))

    S_af = if seq !== nothing
        _prepare_S_from_seq(seq, prepared)
    elseif S !== nothing
        _normalize_S_input(S)
    else
        nothing
    end

    if S_af === nothing
        out = score_logits(
            model.params,
            prepared.X,
            prepared.mask,
            prepared.residue_idx,
            prepared.chain_idx,
        )
        return (
            logits = out.logits,
            logits_internal = out.logits_internal,
            decoding_order = nothing,
            S = nothing,
            score = _entropy_score(out.logits, prepared),
            seqid = 0f0,
        )
    end

    order = decoding_order === nothing && ar_mask === nothing ? _default_decoding_order(prepared, rng) : decoding_order
    out = score_logits(
        model.params,
        prepared.X,
        prepared.mask,
        prepared.residue_idx,
        prepared.chain_idx;
        S = S_af,
        ar_mask = ar_mask === nothing ? nothing : Float32.(ar_mask),
        decoding_order = order,
    )
    score_v, seqid_v = _score_and_seqid(reshape(out.logits, 1, size(out.logits, 1), size(out.logits, 2)), reshape(S_af, 1, size(S_af, 1), size(S_af, 2)), prepared)
    return (
        logits = out.logits,
        logits_internal = out.logits_internal,
        decoding_order = order,
        S = S_af,
        score = score_v[1],
        seqid = seqid_v[1],
    )
end

function get_logits(model::ProteinMPNNModel; kwargs...)
    return score(model; kwargs...).logits
end

function get_unconditional_logits(model::ProteinMPNNModel; inputs::Union{Nothing, PreparedMPNNInputs} = nothing, kwargs...)
    prepared = _resolve_prepared_inputs(model, inputs)
    L = length(prepared.mask)
    return get_logits(model; inputs = prepared, ar_mask = zeros(Float32, L, L), kwargs...)
end
