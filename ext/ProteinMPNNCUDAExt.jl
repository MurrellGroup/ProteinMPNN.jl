module ProteinMPNNCUDAExt

using CUDA
using ProteinMPNN
import ProteinMPNN: to_gpu, to_cpu, gumbel_noise_gpu, gumbel_argmax_onehot_gpu, jacobi_sample_gpu

# ── Generic helpers ──────────────────────────────────────────────────────────

_to_gpu(x::AbstractArray) = CuArray(x)
_to_gpu(x::CuArray) = x
_to_cpu(x::AbstractArray) = Array(x)
_to_cpu(x::Array) = x

# ── PositionWiseFFParams ─────────────────────────────────────────────────────

function to_gpu(p::PositionWiseFFParams)
    PositionWiseFFParams(_to_gpu(p.W_in_w), _to_gpu(p.W_in_b),
                          _to_gpu(p.W_out_w), _to_gpu(p.W_out_b))
end

function to_cpu(p::PositionWiseFFParams)
    PositionWiseFFParams(_to_cpu(p.W_in_w), _to_cpu(p.W_in_b),
                          _to_cpu(p.W_out_w), _to_cpu(p.W_out_b))
end

# ── EdgeProjectionParams ─────────────────────────────────────────────────────

function to_gpu(p::EdgeProjectionParams)
    EdgeProjectionParams(_to_gpu(p.positional_w), _to_gpu(p.positional_b),
                          _to_gpu(p.edge_w), _to_gpu(p.norm_scale), _to_gpu(p.norm_offset))
end

function to_cpu(p::EdgeProjectionParams)
    EdgeProjectionParams(_to_cpu(p.positional_w), _to_cpu(p.positional_b),
                          _to_cpu(p.edge_w), _to_cpu(p.norm_scale), _to_cpu(p.norm_offset))
end

# ── EncLayerParams ───────────────────────────────────────────────────────────

function to_gpu(p::EncLayerParams)
    EncLayerParams(
        _to_gpu(p.W1_w), _to_gpu(p.W1_b), _to_gpu(p.W2_w), _to_gpu(p.W2_b),
        _to_gpu(p.W3_w), _to_gpu(p.W3_b), _to_gpu(p.W11_w), _to_gpu(p.W11_b),
        _to_gpu(p.W12_w), _to_gpu(p.W12_b), _to_gpu(p.W13_w), _to_gpu(p.W13_b),
        _to_gpu(p.norm1_scale), _to_gpu(p.norm1_offset),
        _to_gpu(p.norm2_scale), _to_gpu(p.norm2_offset),
        _to_gpu(p.norm3_scale), _to_gpu(p.norm3_offset),
        to_gpu(p.dense),
    )
end

function to_cpu(p::EncLayerParams)
    EncLayerParams(
        _to_cpu(p.W1_w), _to_cpu(p.W1_b), _to_cpu(p.W2_w), _to_cpu(p.W2_b),
        _to_cpu(p.W3_w), _to_cpu(p.W3_b), _to_cpu(p.W11_w), _to_cpu(p.W11_b),
        _to_cpu(p.W12_w), _to_cpu(p.W12_b), _to_cpu(p.W13_w), _to_cpu(p.W13_b),
        _to_cpu(p.norm1_scale), _to_cpu(p.norm1_offset),
        _to_cpu(p.norm2_scale), _to_cpu(p.norm2_offset),
        _to_cpu(p.norm3_scale), _to_cpu(p.norm3_offset),
        to_cpu(p.dense),
    )
end

# ── DecLayerParams ───────────────────────────────────────────────────────────

function to_gpu(p::DecLayerParams)
    DecLayerParams(
        _to_gpu(p.W1_w), _to_gpu(p.W1_b), _to_gpu(p.W2_w), _to_gpu(p.W2_b),
        _to_gpu(p.W3_w), _to_gpu(p.W3_b),
        _to_gpu(p.norm1_scale), _to_gpu(p.norm1_offset),
        _to_gpu(p.norm2_scale), _to_gpu(p.norm2_offset),
        to_gpu(p.dense),
    )
end

function to_cpu(p::DecLayerParams)
    DecLayerParams(
        _to_cpu(p.W1_w), _to_cpu(p.W1_b), _to_cpu(p.W2_w), _to_cpu(p.W2_b),
        _to_cpu(p.W3_w), _to_cpu(p.W3_b),
        _to_cpu(p.norm1_scale), _to_cpu(p.norm1_offset),
        _to_cpu(p.norm2_scale), _to_cpu(p.norm2_offset),
        to_cpu(p.dense),
    )
end

# ── ProteinMPNNParams ────────────────────────────────────────────────────────

function to_gpu(p::ProteinMPNNParams)
    ProteinMPNNParams(
        to_gpu(p.edge_projection),
        _to_gpu(p.W_e_w), _to_gpu(p.W_e_b),
        _to_gpu(p.W_s),
        [to_gpu(l) for l in p.enc_layers],
        [to_gpu(l) for l in p.dec_layers],
        _to_gpu(p.W_out_w), _to_gpu(p.W_out_b),
        p.k_neighbors,
    )
end

function to_cpu(p::ProteinMPNNParams)
    ProteinMPNNParams(
        to_cpu(p.edge_projection),
        _to_cpu(p.W_e_w), _to_cpu(p.W_e_b),
        _to_cpu(p.W_s),
        [to_cpu(l) for l in p.enc_layers],
        [to_cpu(l) for l in p.dec_layers],
        _to_cpu(p.W_out_w), _to_cpu(p.W_out_b),
        p.k_neighbors,
    )
end

# ── Encoded structure ────────────────────────────────────────────────────────

function to_gpu(encoded::NamedTuple{(:h_V, :h_E, :E_idx, :mask)})
    (;
        h_V = _to_gpu(encoded.h_V),
        h_E = _to_gpu(encoded.h_E),
        E_idx = _to_gpu(encoded.E_idx),
        mask = _to_gpu(encoded.mask),
    )
end

function to_cpu(encoded::NamedTuple{(:h_V, :h_E, :E_idx, :mask)})
    (;
        h_V = _to_cpu(encoded.h_V),
        h_E = _to_cpu(encoded.h_E),
        E_idx = _to_cpu(encoded.E_idx),
        mask = _to_cpu(encoded.mask),
    )
end

# ── GPU-native sampling utilities ────────────────────────────────────────────

"""
    gumbel_noise_gpu(rows, cols) → CuArray{Float32}

Generate standard Gumbel noise directly on GPU: -log(-log(U)) where U ~ Uniform(0,1).
"""
function gumbel_noise_gpu(rows::Int, cols::Int)
    u = CUDA.rand(Float32, rows, cols)
    eps = 1f-8
    return -log.(-log.(u .+ eps) .+ eps)
end

"""
    gumbel_argmax_onehot_gpu(logits, gumbel, temperature) → CuArray{Float32}

GPU-native Gumbel-max sampling: computes argmax(logits/temp + gumbel) and returns
a one-hot matrix, all on GPU without CPU round-trips.

Exploits that Gumbel noise is continuous, so ties have probability 0.
"""
function gumbel_argmax_onehot_gpu(logits::CuArray{Float32}, gumbel::CuArray{Float32},
                                   temperature::Float32)
    scores = logits ./ temperature .+ gumbel
    maxvals = maximum(scores; dims=2)
    return Float32.(scores .== maxvals)
end

"""
    jacobi_sample_gpu(params_gpu, encoded_gpu, target_oh_cpu, binder_length;
                      temperature=0.1f0, num_samples=16, jacobi_iterations=10,
                      num_tokens=20) → Matrix{Float32}

Full GPU-native Jacobi iteration sampling for inverse folding.

Runs `num_samples` independent trajectories of `jacobi_iterations` steps each,
entirely on GPU. Returns the averaged one-hot binder sequence on CPU as
a `(binder_length, num_tokens)` matrix.

Matches the semantics of OmniProt's `InverseFoldingRecovery` but runs ~5-7x faster.
"""
function jacobi_sample_gpu(params_gpu, encoded_gpu, target_oh_cpu::AbstractMatrix{Float32},
                            binder_length::Int;
                            temperature::Float32=0.1f0, num_samples::Int=16,
                            jacobi_iterations::Int=10, num_tokens::Int=20)
    bl = binder_length
    tl = size(target_oh_cpu, 1)
    L = bl + tl

    # Move target to GPU once
    target_oh_gpu = CuArray(target_oh_cpu)

    # Accumulate on GPU
    accum = CUDA.zeros(Float32, bl, num_tokens)

    for _ in 1:num_samples
        # Fixed Gumbel noise per trajectory
        gumbel = gumbel_noise_gpu(bl, num_tokens)

        # Init random one-hot binder on GPU
        init_idx = rand(1:num_tokens, bl)
        binder_cpu = zeros(Float32, bl, num_tokens)
        for i in 1:bl
            binder_cpu[i, init_idx[i]] = 1f0
        end
        binder_oh = CuArray(binder_cpu)

        for _ in 1:jacobi_iterations
            full_seq = vcat(binder_oh, target_oh_gpu)

            # Decoding order: binder last (high random values → decoded last)
            vals = rand(Float32, L)
            for i in 1:bl
                vals[i] += 2f0
            end
            order = sortperm(vals)

            result = ProteinMPNN.decode_zygote(params_gpu, encoded_gpu, full_seq; decoding_order=order)
            logits_binder = result.logits[1:bl, 1:num_tokens]

            # GPU-native Gumbel-max → one-hot
            binder_oh = gumbel_argmax_onehot_gpu(logits_binder, gumbel, temperature)
        end

        accum = accum .+ binder_oh
    end

    return Array(accum) ./ Float32(num_samples)
end

end # module ProteinMPNNCUDAExt
