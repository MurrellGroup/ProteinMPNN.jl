function linear_lastdim(
    x::AbstractArray{<:Real},
    w::AbstractMatrix{<:Real},
    b::Union{Nothing, AbstractVector{<:Real}} = nothing,
)
    size(x, ndims(x)) == size(w, 1) || throw(ArgumentError("last dim of x must match first dim of w"))
    b !== nothing && (length(b) == size(w, 2) || throw(ArgumentError("bias length must match output dim")))

    x2_raw = reshape(x, :, size(x, ndims(x)))
    x2 = eltype(x2_raw) <: Float32 ? x2_raw : Matrix{Float32}(x2_raw)
    wf = eltype(w) <: Float32 ? w : Matrix{Float32}(w)
    y2 = Matrix{Float32}(undef, size(x2, 1), size(wf, 2))
    mul!(y2, x2, wf)

    if b !== nothing
        bf = eltype(b) <: Float32 ? b : Float32.(b)
        @inbounds for i in axes(y2, 1), o in axes(y2, 2)
            y2[i, o] += bf[o]
        end
    end
    return reshape(y2, Base.front(size(x))..., size(wf, 2))
end

function layernorm_lastdim(
    x::AbstractArray{<:Real},
    scale::AbstractVector{<:Real},
    offset::AbstractVector{<:Real};
    eps::Real = 1e-5,
)
    C = size(x, ndims(x))
    length(scale) == C || throw(ArgumentError("scale length must match feature dimension"))
    length(offset) == C || throw(ArgumentError("offset length must match feature dimension"))

    x2_raw = reshape(x, :, C)
    x2 = eltype(x2_raw) <: Float32 ? x2_raw : Matrix{Float32}(x2_raw)
    sf = eltype(scale) <: Float32 ? scale : Float32.(scale)
    of = eltype(offset) <: Float32 ? offset : Float32.(offset)
    y2 = Matrix{Float32}(undef, size(x2, 1), C)
    epsf = Float32(eps)

    @inbounds for i in 1:size(x2, 1)
        mean = 0f0
        for c in 1:C
            mean += x2[i, c]
        end
        mean /= C

        var = 0f0
        for c in 1:C
            d = x2[i, c] - mean
            var += d * d
        end
        var /= C
        inv_std = 1f0 / sqrt(var + epsf)

        for c in 1:C
            xhat = (x2[i, c] - mean) * inv_std
            y2[i, c] = xhat * sf[c] + of[c]
        end
    end
    return reshape(y2, size(x))
end
