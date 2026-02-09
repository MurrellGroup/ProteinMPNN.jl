const _RBF_EDGE_PAIRS = [
    (2, 2), (1, 1), (3, 3), (4, 4), (5, 5),
    (2, 1), (2, 3), (2, 4), (2, 5), (1, 3),
    (1, 4), (1, 5), (5, 3), (5, 4), (4, 3),
    (1, 2), (3, 2), (4, 2), (5, 2), (3, 1),
    (4, 1), (5, 1), (3, 5), (4, 5), (3, 4),
]

function _atom_matrix(X::AbstractArray{<:Real, 3}, atom_idx::Integer)
    L = size(X, 1)
    out = Matrix{Float32}(undef, L, 3)
    @inbounds for i in 1:L, c in 1:3
        out[i, c] = Float32(X[i, atom_idx, c])
    end
    return out
end

function _rowwise_cross(B::AbstractMatrix{<:Real}, C::AbstractMatrix{<:Real})
    size(B) == size(C) || throw(ArgumentError("cross inputs must have same shape"))
    size(B, 2) == 3 || throw(ArgumentError("cross inputs must have shape (L,3)"))
    L = size(B, 1)
    out = Matrix{Float32}(undef, L, 3)
    @inbounds for i in 1:L
        b1, b2, b3 = Float32(B[i, 1]), Float32(B[i, 2]), Float32(B[i, 3])
        c1, c2, c3 = Float32(C[i, 1]), Float32(C[i, 2]), Float32(C[i, 3])
        out[i, 1] = b2 * c3 - b3 * c2
        out[i, 2] = b3 * c1 - b1 * c3
        out[i, 3] = b1 * c2 - b2 * c1
    end
    return out
end

function backbone_atoms_with_cb(X::AbstractArray{<:Real, 3})
    size(X, 2) == 4 || throw(ArgumentError("expected X to have shape (L,4,3) for N,CA,C,O atoms"))
    size(X, 3) == 3 || throw(ArgumentError("expected X to have 3 coordinate dimensions"))
    N = _atom_matrix(X, 1)
    CA = _atom_matrix(X, 2)
    C = _atom_matrix(X, 3)
    O = _atom_matrix(X, 4)

    b = CA .- N
    c = C .- CA
    cross_bc = _rowwise_cross(b, c)
    Cb = (-0.58273431f0 .* cross_bc) .+ (0.56802827f0 .* b) .- (0.54067466f0 .* c) .+ CA
    return (N = N, CA = CA, C = C, O = O, CB = Cb)
end

function rbf_encode(
    D::AbstractArray{<:Real};
    D_min::Real = 2.0,
    D_max::Real = 22.0,
    D_count::Integer = 16,
)
    dc = Int(D_count)
    D_mu = collect(Float32, range(Float32(D_min), Float32(D_max), length = dc))
    D_sigma = Float32(D_max - D_min) / dc

    out = Array{Float32}(undef, size(D)..., dc)
    @inbounds for ci in CartesianIndices(D)
        d = Float32(D[ci])
        for r in 1:dc
            x = (d - D_mu[r]) / D_sigma
            out[Tuple(ci)..., r] = exp(-(x * x))
        end
    end
    return out
end

function _offset_matrix(residue_idx::AbstractVector{<:Integer})
    L = length(residue_idx)
    out = Matrix{Int}(undef, L, L)
    @inbounds for i in 1:L, j in 1:L
        out[i, j] = Int(residue_idx[i]) - Int(residue_idx[j])
    end
    return out
end

function _chain_match_matrix(chain_idx::AbstractVector{<:Integer})
    L = length(chain_idx)
    out = Matrix{Int}(undef, L, L)
    @inbounds for i in 1:L, j in 1:L
        out[i, j] = Int(chain_idx[i] == chain_idx[j])
    end
    return out
end

function positional_buckets(offset_neighbors::AbstractMatrix{<:Integer}, chain_neighbors::AbstractMatrix{<:Integer}; max_relative_feature::Integer = 32)
    mrf = Int(max_relative_feature)
    L, K = size(offset_neighbors)
    out = Matrix{Int}(undef, L, K)
    @inbounds for i in 1:L, k in 1:K
        chain_mask = chain_neighbors[i, k]
        clipped = clamp(offset_neighbors[i, k] + mrf, 0, 2 * mrf)
        out[i, k] = clipped * chain_mask + (1 - chain_mask) * (2 * mrf + 1)
    end
    return out
end

function positional_onehot(pos_buckets::AbstractMatrix{<:Integer}; max_relative_feature::Integer = 32)
    classes = 2 * Int(max_relative_feature) + 2
    out = zeros(Float32, size(pos_buckets, 1), size(pos_buckets, 2), classes)
    @inbounds for i in axes(pos_buckets, 1), k in axes(pos_buckets, 2)
        cls = Int(pos_buckets[i, k]) + 1
        1 <= cls <= classes || throw(ArgumentError("positional bucket out of range"))
        out[i, k, cls] = 1f0
    end
    return out
end

function raw_edge_features(
    X::AbstractArray{<:Real, 3},
    mask::AbstractVector{<:Real},
    residue_idx::AbstractVector{<:Integer},
    chain_idx::AbstractVector{<:Integer};
    top_k::Integer = 30,
    num_rbf::Integer = 16,
    max_relative_feature::Integer = 32,
)
    atoms = backbone_atoms_with_cb(X)
    atom_list = [atoms.N, atoms.CA, atoms.C, atoms.O, atoms.CB]

    E_idx = edge_index_from_ca(atoms.CA, mask; top_k = top_k, zero_based = false)

    L, K = size(E_idx)
    rbf_all = Array{Float32}(undef, L, K, length(_RBF_EDGE_PAIRS) * Int(num_rbf))

    for (pair_idx, (a, b)) in enumerate(_RBF_EDGE_PAIRS)
        D = pairwise_distances(atom_list[a], atom_list[b])
        D_neighbors = gather_2d_by_neighbors(D, E_idx)
        R = rbf_encode(D_neighbors; D_count = num_rbf)
        col_start = (pair_idx - 1) * Int(num_rbf) + 1
        col_stop = pair_idx * Int(num_rbf)
        rbf_all[:, :, col_start:col_stop] .= R
    end

    offset = _offset_matrix(residue_idx)
    offset_neighbors = gather_2d_by_neighbors(offset, E_idx)

    chain_match = _chain_match_matrix(chain_idx)
    chain_neighbors = gather_2d_by_neighbors(chain_match, E_idx)

    pos_buckets = positional_buckets(offset_neighbors, chain_neighbors; max_relative_feature = max_relative_feature)
    pos_onehot = positional_onehot(pos_buckets; max_relative_feature = max_relative_feature)
    mask_attend = mask_attend_from_mask(mask, E_idx)

    return (
        E_idx = E_idx,
        rbf_all = rbf_all,
        offset_neighbors = offset_neighbors,
        chain_neighbors = chain_neighbors,
        positional_buckets = pos_buckets,
        positional_onehot = pos_onehot,
        mask_attend = mask_attend,
    )
end
