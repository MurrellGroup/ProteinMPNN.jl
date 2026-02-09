const MPNN_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
const AF_ALPHABET = "ARNDCQEGHILKMFPSTWYVX"

const AF_AA_ORDER = Dict{Char, Int}(aa => i - 1 for (i, aa) in enumerate(AF_ALPHABET))

function _alphabet_permutation(from_alphabet::AbstractString, to_alphabet::AbstractString)
    from_chars = collect(from_alphabet)
    perm = Int[]
    for aa in to_alphabet
        idx = findfirst(==(aa), from_chars)
        idx === nothing && throw(ArgumentError("amino acid '$aa' not found in source alphabet"))
        push!(perm, idx)
    end
    return perm
end

const _AF_TO_MPNN = _alphabet_permutation(AF_ALPHABET, MPNN_ALPHABET)
const _MPNN_TO_AF = _alphabet_permutation(MPNN_ALPHABET, AF_ALPHABET)

function one_hot_aa(indices::AbstractArray{<:Integer}, depth::Integer = 21; T = Float32, zero_based::Bool = true)
    depth > 0 || throw(ArgumentError("depth must be > 0"))
    out = zeros(T, size(indices)..., Int(depth))
    offset = zero_based ? 1 : 0
    @inbounds for ci in CartesianIndices(indices)
        idx = Int(indices[ci]) + offset
        1 <= idx <= depth || throw(ArgumentError("index $(indices[ci]) is out of range for depth $depth"))
        out[Tuple(ci)..., idx] = one(T)
    end
    return out
end

aa_convert(::Nothing; rev::Bool = false) = nothing

function _reorder_lastdim(x::AbstractArray, perm::AbstractVector{<:Integer})
    size(x, ndims(x)) == length(perm) || throw(ArgumentError("last dimension does not match permutation length"))
    leading = Base.front(size(x))
    x2 = reshape(x, :, size(x, ndims(x)))
    y2 = x2[:, perm]
    return reshape(y2, leading..., length(perm))
end

function aa_convert(x::AbstractArray; rev::Bool = false)
    if rev
        return _reorder_lastdim(x, _MPNN_TO_AF)
    end

    y = x
    if eltype(y) <: Integer
        y = one_hot_aa(y, 21)
    end

    if size(y, ndims(y)) == 20
        pad = zeros(eltype(y), Base.front(size(y))..., 1)
        y = cat(y, pad; dims = ndims(y))
    elseif size(y, ndims(y)) != 21
        throw(ArgumentError("aa_convert expects the last dimension to be 20 or 21"))
    end

    return _reorder_lastdim(y, _AF_TO_MPNN)
end
