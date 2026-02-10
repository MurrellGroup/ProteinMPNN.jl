function gather_2d_by_neighbors(mat::AbstractMatrix, neighbors::AbstractMatrix{<:Integer}; zero_based::Bool = false)
    size(mat, 1) == size(neighbors, 1) || throw(ArgumentError("matrix rows must match neighbor rows"))
    idx = zero_based ? neighbors .+ 1 : neighbors
    out = similar(mat, size(neighbors, 1), size(neighbors, 2))
    @inbounds for i in axes(idx, 1), k in axes(idx, 2)
        j = idx[i, k]
        1 <= j <= size(mat, 2) || throw(ArgumentError("neighbor index out of bounds"))
        out[i, k] = mat[i, j]
    end
    return out
end

function get_ar_mask(order::AbstractArray{<:Integer})
    ord = Int.(order)
    if ndims(ord) == 1 && minimum(ord) == 0
        # Backward compatibility with 0-based decoding orders from Python fixtures.
        ord = ord .+ 1
    elseif ndims(ord) > 1 && size(ord, 2) == 1 && minimum(ord) == 0
        # Same compatibility path when the order is provided as an (L,1) matrix.
        ord = ord .+ 1
    end

    max_pos = if ndims(ord) == 1
        maximum(ord)
    else
        posvals = ord[ord .> 0]
        isempty(posvals) && throw(ArgumentError("decoding order must contain positive residue indices"))
        maximum(posvals)
    end
    max_pos > 0 || throw(ArgumentError("decoding order must contain positive residue indices"))
    L = Int(max_pos)

    rank = fill(typemax(Int), L)
    if ndims(ord) == 1
        length(ord) == L || throw(ArgumentError("decoding order vector must contain each position exactly once"))
        @inbounds for step in eachindex(ord)
            pos = ord[step]
            1 <= pos <= L || throw(ArgumentError("decoding order index out of bounds: $pos"))
            rank[pos] = step
        end
    else
        @inbounds for step in axes(ord, 1), col in axes(ord, 2)
            pos = ord[step, col]
            pos <= 0 && continue
            1 <= pos <= L || throw(ArgumentError("decoding order index out of bounds: $pos"))
            rank[pos] = min(rank[pos], Int(step))
        end
    end

    any(==(typemax(Int)), rank) && throw(ArgumentError("decoding order must reference every residue position at least once"))

    ar = zeros(Float32, L, L)
    @inbounds for i in 1:L, j in 1:L
        ar[i, j] = rank[j] < rank[i] ? 1f0 : 0f0
    end
    return ar
end

function pairwise_distances(
    A::AbstractMatrix{<:Real},
    B::AbstractMatrix{<:Real};
    eps::Real = 1e-6,
)
    size(A, 2) == 3 || throw(ArgumentError("A must have shape (L,3)"))
    size(B, 2) == 3 || throw(ArgumentError("B must have shape (L,3)"))
    L = size(A, 1)
    size(B, 1) == L || throw(ArgumentError("A and B must have the same number of rows"))

    out = Matrix{Float32}(undef, L, L)
    @inbounds for i in 1:L, j in 1:L
        dx1 = Float32(B[j, 1] - A[i, 1])
        dx2 = Float32(B[j, 2] - A[i, 2])
        dx3 = Float32(B[j, 3] - A[i, 3])
        out[i, j] = sqrt(dx1 * dx1 + dx2 * dx2 + dx3 * dx3 + Float32(eps))
    end
    return out
end

function edge_index_from_ca(
    ca::AbstractMatrix{<:Real},
    mask::AbstractVector{<:Real};
    top_k::Integer = 30,
    eps::Real = 1e-6,
    zero_based::Bool = false,
)
    size(ca, 2) == 3 || throw(ArgumentError("ca must have shape (L,3)"))
    L = size(ca, 1)
    length(mask) == L || throw(ArgumentError("mask length must match ca rows"))
    k = min(Int(top_k), L)

    D = pairwise_distances(ca, ca; eps = eps)
    out = Matrix{Int}(undef, L, k)
    dmask = Vector{Float32}(undef, L)

    @inbounds for i in 1:L
        rowmax = maximum(view(D, i, :))
        mi = Float32(mask[i])
        for j in 1:L
            dmask[j] = (mi != 0f0 && Float32(mask[j]) != 0f0) ? D[i, j] : rowmax
        end
        out[i, :] = partialsortperm(dmask, 1:k)
    end

    return zero_based ? (out .- 1) : out
end

function mask_attend_from_mask(
    mask::AbstractVector{<:Real},
    E_idx::AbstractMatrix{<:Integer};
    zero_based::Bool = false,
)
    L = length(mask)
    size(E_idx, 1) == L || throw(ArgumentError("E_idx rows must match mask length"))
    mask_2d = Matrix{Float32}(undef, L, L)
    @inbounds for i in 1:L, j in 1:L
        mask_2d[i, j] = Float32(mask[i]) * Float32(mask[j])
    end
    return gather_2d_by_neighbors(mask_2d, E_idx; zero_based = zero_based)
end

function autoregressive_masks(
    mask::AbstractVector{<:Real},
    E_idx::AbstractMatrix{<:Integer},
    decoding_order::AbstractArray{<:Integer};
    zero_based::Bool = false,
)
    ar_mask = get_ar_mask(decoding_order)
    ar_mask_attend = gather_2d_by_neighbors(ar_mask, E_idx; zero_based = zero_based)
    L = length(mask)
    size(E_idx, 1) == L || throw(ArgumentError("E_idx rows must match mask length"))
    mask_bw = Matrix{Float32}(undef, size(E_idx))
    mask_fw = Matrix{Float32}(undef, size(E_idx))
    @inbounds for i in 1:size(E_idx, 1), j in 1:size(E_idx, 2)
        m = Float32(mask[i])
        a = ar_mask_attend[i, j]
        mask_bw[i, j] = m * a
        mask_fw[i, j] = m * (1f0 - a)
    end
    return (ar_mask = ar_mask, ar_mask_attend = ar_mask_attend, mask_bw = mask_bw, mask_fw = mask_fw)
end
