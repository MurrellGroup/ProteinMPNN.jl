function linear_lastdim(
    x::AbstractArray{<:Real},
    w::AbstractMatrix{<:Real},
    b::Union{Nothing, AbstractVector{<:Real}} = nothing,
)
    size(x, ndims(x)) == size(w, 1) || throw(ArgumentError("last dim of x must match first dim of w"))
    b !== nothing && (length(b) == size(w, 2) || throw(ArgumentError("bias length must match output dim")))

    x2 = reshape(x, :, size(x, ndims(x)))
    y2 = Matrix{Float32}(undef, size(x2, 1), size(w, 2))
    @inbounds for i in 1:size(x2, 1), o in 1:size(w, 2)
        acc = 0f0
        for j in 1:size(w, 1)
            acc += Float32(x2[i, j]) * Float32(w[j, o])
        end
        if b !== nothing
            acc += Float32(b[o])
        end
        y2[i, o] = acc
    end
    return reshape(y2, Base.front(size(x))..., size(w, 2))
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

    x2 = reshape(x, :, C)
    y2 = Matrix{Float32}(undef, size(x2, 1), C)
    epsf = Float32(eps)

    @inbounds for i in 1:size(x2, 1)
        mean = 0f0
        for c in 1:C
            mean += Float32(x2[i, c])
        end
        mean /= C

        var = 0f0
        for c in 1:C
            d = Float32(x2[i, c]) - mean
            var += d * d
        end
        var /= C
        inv_std = 1f0 / sqrt(var + epsf)

        for c in 1:C
            xhat = (Float32(x2[i, c]) - mean) * inv_std
            y2[i, c] = xhat * Float32(scale[c]) + Float32(offset[c])
        end
    end
    return reshape(y2, size(x))
end
