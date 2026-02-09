function chain_index_from_lengths(lengths::AbstractVector{<:Integer}; zero_based::Bool = true)
    total = sum(lengths)
    out = Vector{Int}(undef, total)
    offset = 1
    @inbounds for (chain_idx, len) in enumerate(lengths)
        len >= 0 || throw(ArgumentError("chain lengths must be non-negative"))
        value = zero_based ? chain_idx - 1 : chain_idx
        out[offset:(offset + len - 1)] .= value
        offset += len
    end
    return out
end

function make_bias(
    native_S::AbstractVector{<:Integer};
    rm_aa::Union{Nothing, AbstractString} = nothing,
    fix_pos::AbstractVector{<:Integer} = Int[],
)
    L = length(native_S)
    bias = zeros(Float32, L, 20)

    if rm_aa !== nothing
        for aa_raw in split(rm_aa, ",")
            aa = strip(aa_raw)
            isempty(aa) && continue
            length(aa) == 1 || throw(ArgumentError("rm_aa must contain single-letter amino acid codes"))
            idx0 = get(AF_AA_ORDER, aa[1], nothing)
            idx0 === nothing && throw(ArgumentError("unknown amino acid in rm_aa: $aa"))
            if idx0 < 20
                bias[:, idx0 + 1] .-= 1f6
            end
        end
    end

    if !isempty(fix_pos)
        fixed_one_hot = one_hot_aa(native_S, 21)
        @inbounds for p in fix_pos
            1 <= p <= L || throw(ArgumentError("fix_pos index $p out of bounds for length $L"))
            bias[p, :] .= 1f7 .* fixed_one_hot[p, 1:20]
        end
    end

    return bias
end
