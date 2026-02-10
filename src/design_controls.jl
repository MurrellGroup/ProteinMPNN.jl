struct ResidueTable
    chain::Vector{String}
    chain_pos::Vector{Int}
    pdb_residue::Vector{Int}
    pdb_icode::Vector{Char}
end

struct DesignSpec
    fixed_positions::Vector{Int}
    tied_groups::Vector{Vector{Int}}
    bias_af::Union{Nothing, Matrix{Float32}}
end

abstract type AbstractNumberSelector end

struct PDBNumsSelector <: AbstractNumberSelector
    start::String
    stop::String
    chain::Union{Nothing, String}
end

struct ChainNumsSelector <: AbstractNumberSelector
    start::Int
    stop::Int
    chain::Union{Nothing, String}
end

struct GlobalNumsSelector <: AbstractNumberSelector
    start::Int
    stop::Int
end

@inline _as_label(x::Integer) = string(Int(x))
@inline _as_label(x::AbstractString) = strip(String(x))

@inline function _parse_intlike(x::Integer)
    return Int(x)
end

@inline function _parse_intlike(x::AbstractString)
    t = strip(String(x))
    v = tryparse(Int, t)
    v === nothing && throw(ArgumentError("expected integer-like value, got: $x"))
    return v
end

function pdbnums(a, b = a; chain::Union{Nothing, AbstractString} = nothing)
    return PDBNumsSelector(_as_label(a), _as_label(b), chain === nothing ? nothing : String(chain))
end

function chainnums(a, b = a; chain::Union{Nothing, AbstractString} = nothing)
    if a isa AbstractString && occursin(r"[A-Za-z]", String(a))
        throw(ArgumentError("chainnums does not accept insertion-code style labels like \"$a\""))
    end
    if b isa AbstractString && occursin(r"[A-Za-z]", String(b))
        throw(ArgumentError("chainnums does not accept insertion-code style labels like \"$b\""))
    end
    return ChainNumsSelector(_parse_intlike(a), _parse_intlike(b), chain === nothing ? nothing : String(chain))
end

function globalnums(a, b = a)
    return GlobalNumsSelector(_parse_intlike(a), _parse_intlike(b))
end

@inline function _normalize_chain_name(x)
    x === nothing && return ""
    s = String(x)
    return strip(s)
end

function residue_table(inputs::PreparedMPNNInputs)
    L = length(inputs.S)
    idx = inputs.pdb.idx
    raw_chain = hasproperty(idx, :chain) ? getproperty(idx, :chain) : fill(nothing, L)
    raw_chain_pos = hasproperty(idx, :chain_pos) ? Int.(getproperty(idx, :chain_pos)) : Int.(collect(1:L))
    raw_residue = hasproperty(idx, :residue) ? Int.(getproperty(idx, :residue)) : Int.(inputs.residue_idx)
    raw_icode = hasproperty(idx, :icode) ? Char.(getproperty(idx, :icode)) : fill(' ', L)

    chains = Vector{String}(undef, L)
    for i in 1:L
        c = _normalize_chain_name(raw_chain[i])
        if isempty(c)
            # Fallback chain id from chain index if chain labels are unavailable.
            chains[i] = string(Char(Int('A') + inputs.chain_idx[i]))
        else
            chains[i] = c
        end
    end
    return ResidueTable(chains, raw_chain_pos, raw_residue, raw_icode)
end

@inline function _parse_pdb_ref(token::AbstractString, default_chain::String)
    m = match(r"^([A-Za-z]?)(-?\d+)([A-Za-z]?)$", strip(String(token)))
    m === nothing && throw(ArgumentError("invalid PDB residue token: $token"))
    chain = isempty(m.captures[1]) ? default_chain : String(m.captures[1])
    residue = parse(Int, m.captures[2])
    icode = isempty(m.captures[3]) ? ' ' : m.captures[3][1]
    return (chain = chain, residue = residue, icode = icode)
end

@inline function _parse_chain_ref(token::AbstractString, default_chain::AbstractString)
    t = strip(String(token))
    if occursin(":", t)
        c, n = split(t, ":", limit = 2)
        isempty(strip(c)) && throw(ArgumentError("invalid chain-position token: $token"))
        return (chain = strip(c), chain_pos = parse(Int, strip(n)))
    end
    return (chain = default_chain, chain_pos = parse(Int, t))
end

@inline function _push_unique!(out::Vector{Int}, seen::Set{Int}, v::Int)
    if !(v in seen)
        push!(out, v)
        push!(seen, v)
    end
    return out
end

function _find_pdb_pos(tbl::ResidueTable, ref)
    idxs = findall(
        (tbl.chain .== ref.chain) .&
        (tbl.pdb_residue .== ref.residue) .&
        (tbl.pdb_icode .== ref.icode),
    )
    if length(idxs) == 1
        return idxs[1]
    end
    if ref.icode == ' '
        idxs2 = findall((tbl.chain .== ref.chain) .& (tbl.pdb_residue .== ref.residue))
        if length(idxs2) == 1
            return idxs2[1]
        end
        if length(idxs2) > 1
            throw(ArgumentError("ambiguous residue $(ref.chain)$(ref.residue); specify insertion code (e.g. $(ref.chain)$(ref.residue)A)"))
        end
    end
    icode_s = ref.icode == ' ' ? "" : String(ref.icode)
    throw(ArgumentError("residue $(ref.chain)$(ref.residue)$(icode_s) not found"))
end

function _find_chain_pos(tbl::ResidueTable, ref)
    idxs = findall((tbl.chain .== ref.chain) .& (tbl.chain_pos .== ref.chain_pos))
    length(idxs) == 1 || throw(ArgumentError("chain position $(ref.chain):$(ref.chain_pos) not found uniquely"))
    return idxs[1]
end

@inline function _range_positions(i::Int, j::Int)
    s = i <= j ? 1 : -1
    return collect(i:s:j)
end

function _resolve_positions_from_string(
    inputs::PreparedMPNNInputs,
    spec::AbstractString;
    numbering::Symbol = :pdb,
    default_chain::Union{Nothing, AbstractString} = nothing,
)
    numbering in (:pdb, :chain, :global) || throw(ArgumentError("numbering must be :pdb, :chain, or :global"))
    tbl = residue_table(inputs)
    dc = isnothing(default_chain) ? (isempty(tbl.chain) ? "A" : tbl.chain[1]) : String(default_chain)

    out = Int[]
    seen = Set{Int}()
    for raw in split(String(spec), ",")
        token = strip(raw)
        isempty(token) && continue

        if numbering == :global
            if occursin("-", token)
                a, b = split(token, "-", limit = 2)
                i, j = parse(Int, strip(a)), parse(Int, strip(b))
                step = i <= j ? 1 : -1
                for p in i:step:j
                    _push_unique!(out, seen, p)
                end
            else
                _push_unique!(out, seen, parse(Int, token))
            end
            continue
        end

        if numbering == :pdb && all(isletter, token)
            chain_name = String(token[1])
            for p in findall(tbl.chain .== chain_name)
                _push_unique!(out, seen, p)
            end
            continue
        end

        if occursin("-", token)
            a, b = split(token, "-", limit = 2)
            if numbering == :pdb
                ra = _parse_pdb_ref(a, dc)
                rb = _parse_pdb_ref(b, ra.chain)
                ra.chain == rb.chain || throw(ArgumentError("PDB ranges must stay within one chain"))
                ia = _find_pdb_pos(tbl, ra)
                ib = _find_pdb_pos(tbl, rb)
                lo, hi = minmax(ia, ib)
                for p in lo:hi
                    tbl.chain[p] == ra.chain || continue
                    _push_unique!(out, seen, p)
                end
            else
                ra = _parse_chain_ref(a, dc)
                rb = _parse_chain_ref(b, ra.chain)
                ra.chain == rb.chain || throw(ArgumentError("chain-position ranges must stay within one chain"))
                step = ra.chain_pos <= rb.chain_pos ? 1 : -1
                for cp in ra.chain_pos:step:rb.chain_pos
                    p = _find_chain_pos(tbl, (chain = ra.chain, chain_pos = cp))
                    _push_unique!(out, seen, p)
                end
            end
            continue
        end

        if numbering == :pdb
            ref = _parse_pdb_ref(token, dc)
            p = _find_pdb_pos(tbl, ref)
            _push_unique!(out, seen, p)
        else
            ref = _parse_chain_ref(token, dc)
            p = _find_chain_pos(tbl, ref)
            _push_unique!(out, seen, p)
        end
    end
    return out
end

function resolve_positions(
    inputs::PreparedMPNNInputs,
    selector;
    numbering::Symbol = :pdb,
    default_chain::Union{Nothing, AbstractString} = nothing,
)
    if selector === nothing
        return Int[]
    elseif selector isa Integer
        if numbering == :global
            return [Int(selector)]
        end
        return _resolve_positions_from_string(inputs, string(Int(selector)); numbering = numbering, default_chain = default_chain)
    elseif selector isa AbstractRange{<:Integer}
        if numbering == :global
            return Int.(collect(selector))
        end
        a = first(selector)
        b = last(selector)
        spec = string(Int(a), "-", Int(b))
        return _resolve_positions_from_string(inputs, spec; numbering = numbering, default_chain = default_chain)
    elseif selector isa AbstractVector{<:Integer}
        if numbering == :global
            return Int.(collect(selector))
        end
        out = Int[]
        for x in selector
            append!(out, resolve_positions(inputs, x; numbering = numbering, default_chain = default_chain))
        end
        return unique(out)
    elseif selector isa PDBNumsSelector
        c = selector.chain
        a = c === nothing ? selector.start : string(c, selector.start)
        b = c === nothing ? selector.stop : string(c, selector.stop)
        return _resolve_positions_from_string(inputs, string(a, "-", b); numbering = :pdb, default_chain = default_chain)
    elseif selector isa ChainNumsSelector
        c = selector.chain === nothing ? (default_chain === nothing ? nothing : String(default_chain)) : selector.chain
        c === nothing && throw(ArgumentError("chainnums requires chain=... unless default_chain is provided"))
        return _resolve_positions_from_string(inputs, string(c, ":", selector.start, "-", c, ":", selector.stop); numbering = :chain, default_chain = c)
    elseif selector isa GlobalNumsSelector
        return _range_positions(selector.start, selector.stop)
    elseif selector isa AbstractString
        return _resolve_positions_from_string(inputs, selector; numbering = numbering, default_chain = default_chain)
    elseif selector isa AbstractVector
        out = Int[]
        for item in selector
            append!(out, resolve_positions(inputs, item; numbering = numbering, default_chain = default_chain))
        end
        return unique(out)
    else
        throw(ArgumentError("unsupported selector type: $(typeof(selector))"))
    end
end

function redesignable_from_subseq(inputs::PreparedMPNNInputs, spec)
    spec === nothing && return Int[]
    tbl = residue_table(inputs)
    L = length(inputs.S)
    aa_chars = collect(AF_ALPHABET)
    native = Vector{Char}(undef, L)
    @inbounds for i in 1:L
        native[i] = aa_chars[Int(inputs.S[i]) + 1]
    end

    chain_blocks = Vector{Tuple{String, Int, Int}}()
    i = 1
    while i <= L
        c = tbl.chain[i]
        j = i
        while j <= L && tbl.chain[j] == c
            j += 1
        end
        push!(chain_blocks, (c, i, j - 1))
        i = j
    end

    function _find_motif_positions(seq::Vector{Char}, motif::String)
        mchars = collect(uppercase(motif))
        m = length(mchars)
        m > 0 || return Int[]
        out = Int[]
        for i0 in 1:(length(seq) - m + 1)
            ok = true
            @inbounds for k in 1:m
                if seq[i0 + k - 1] != mchars[k]
                    ok = false
                    break
                end
            end
            ok && push!(out, i0:(i0 + m - 1)...)
        end
        return out
    end

    out = Int[]
    if spec isa AbstractVector{<:AbstractString}
        motifs = String.(spec)
        for (_, s, e) in chain_blocks
            seq = native[s:e]
            for motif in motifs
                local_hits = _find_motif_positions(seq, motif)
                append!(out, (s - 1) .+ local_hits)
            end
        end
    elseif spec isa AbstractVector
        # Expect tuples: (chain_id, motif_or_motif_array)
        for entry in spec
            entry isa Tuple && length(entry) == 2 || throw(ArgumentError("redesign_subseq tuple entries must be (chain_id, motifs)"))
            chain_id = String(entry[1])
            motifs_raw = entry[2]
            motifs = motifs_raw isa AbstractString ? [String(motifs_raw)] : String.(motifs_raw)
            for (c, s, e) in chain_blocks
                c == chain_id || continue
                seq = native[s:e]
                for motif in motifs
                    local_hits = _find_motif_positions(seq, motif)
                    append!(out, (s - 1) .+ local_hits)
                end
            end
        end
    else
        throw(ArgumentError("redesign_subseq must be Vector{String} or Vector{Tuple{chain, motifs}}"))
    end
    return sort(unique(out))
end

@inline function _as_bias_vec21(v::AbstractVector{<:Real})
    length(v) in (20, 21) || throw(ArgumentError("bias vector must have length 20 or 21"))
    vf = Float32.(collect(v))
    return length(vf) == 21 ? vf : vcat(vf, 0f0)
end

function _aa_indices(spec)
    if spec === nothing
        return Int[]
    elseif spec isa AbstractString
        out = Int[]
        for tok in split(String(spec), ",")
            aa_s = strip(tok)
            isempty(aa_s) && continue
            length(aa_s) == 1 || throw(ArgumentError("amino acid spec must use one-letter codes"))
            aa = uppercase(aa_s[1])
            idx0 = get(AF_AA_ORDER, aa, nothing)
            idx0 === nothing && throw(ArgumentError("unknown amino acid: $aa"))
            idx0 < 20 && push!(out, idx0 + 1)
        end
        return unique(out)
    else
        out = Int[]
        for x in spec
            aa = x isa Char ? uppercase(x) : uppercase(String(x)[1])
            idx0 = get(AF_AA_ORDER, aa, nothing)
            idx0 === nothing && throw(ArgumentError("unknown amino acid: $aa"))
            idx0 < 20 && push!(out, idx0 + 1)
        end
        return unique(out)
    end
end

function build_bias_matrix(
    inputs::PreparedMPNNInputs;
    base_bias::Union{Nothing, AbstractArray{<:Real, 2}} = inputs.bias,
    global_bias::Union{Nothing, AbstractVector{<:Real}} = nothing,
    chain_bias::Union{Nothing, AbstractDict} = nothing,
    position_bias::Union{Nothing, AbstractArray{<:Real, 2}} = nothing,
    exclude_aa = nothing,
    exclude_aa_chain::Union{Nothing, AbstractDict} = nothing,
    exclude_aa_pos::Union{Nothing, AbstractDict} = nothing,
    numbering::Symbol = :pdb,
)
    L = length(inputs.S)
    out = if base_bias === nothing
        zeros(Float32, L, 21)
    else
        bb = Float32.(base_bias)
        size(bb, 1) == L || throw(ArgumentError("base_bias must have L rows"))
        size(bb, 2) in (20, 21) || throw(ArgumentError("base_bias must have 20 or 21 columns"))
        size(bb, 2) == 21 ? copy(bb) : cat(copy(bb), zeros(Float32, L, 1); dims = 2)
    end

    if global_bias !== nothing
        out .+= reshape(_as_bias_vec21(global_bias), 1, :)
    end

    if chain_bias !== nothing
        tbl = residue_table(inputs)
        for (k, v) in pairs(chain_bias)
            c = String(k)
            bias_v = _as_bias_vec21(v)
            idxs = findall(tbl.chain .== c)
            isempty(idxs) && throw(ArgumentError("unknown chain in chain_bias: $c"))
            out[idxs, :] .+= reshape(bias_v, 1, :)
        end
    end

    if position_bias !== nothing
        pb = Float32.(position_bias)
        size(pb, 1) == L || throw(ArgumentError("position_bias must have L rows"))
        size(pb, 2) in (20, 21) || throw(ArgumentError("position_bias must have 20 or 21 columns"))
        out .+= (size(pb, 2) == 21 ? pb : cat(pb, zeros(Float32, L, 1); dims = 2))
    end

    if exclude_aa !== nothing
        aa_idx = _aa_indices(exclude_aa)
        for j in aa_idx
            out[:, j] .-= 1f6
        end
    end

    if exclude_aa_chain !== nothing
        tbl = residue_table(inputs)
        for (k, aa_spec) in pairs(exclude_aa_chain)
            c = String(k)
            idxs = findall(tbl.chain .== c)
            isempty(idxs) && throw(ArgumentError("unknown chain in exclude_aa_chain: $c"))
            for j in _aa_indices(aa_spec)
                out[idxs, j] .-= 1f6
            end
        end
    end

    if exclude_aa_pos !== nothing
        for (sel, aa_spec) in pairs(exclude_aa_pos)
            idxs = resolve_positions(inputs, sel; numbering = numbering)
            for j in _aa_indices(aa_spec)
                out[idxs, j] .-= 1f6
            end
        end
    end

    return out
end

function parse_tied_groups(inputs::PreparedMPNNInputs, tied; numbering::Symbol = :pdb)
    tied === nothing && return Vector{Vector{Int}}()

    groups = Vector{Vector{Int}}()
    if tied isa AbstractString
        for grp in split(String(tied), ';')
            g = Int[]
            for member in split(grp, ',')
                m = strip(member)
                isempty(m) && continue
                append!(g, resolve_positions(inputs, m; numbering = numbering))
            end
            g = unique(g)
            length(g) >= 2 && push!(groups, g)
        end
        return groups
    end

    for grp in tied
        g = Int[]
        append!(g, resolve_positions(inputs, grp; numbering = numbering))
        g = unique(g)
        length(g) >= 2 && push!(groups, g)
    end
    return groups
end

function homooligomer_tie_groups(inputs::PreparedMPNNInputs)
    if !inputs.tied_lengths
        return Vector{Vector{Int}}()
    end
    copies = length(inputs.lengths)
    copies > 0 || return Vector{Vector{Int}}()
    len0 = inputs.lengths[1]
    all(==(len0), inputs.lengths) || throw(ArgumentError("tied-length decoding requires equal chain lengths"))
    groups = Vector{Vector{Int}}(undef, len0)
    for i in 1:len0
        groups[i] = [i + (c - 1) * len0 for c in 1:copies]
    end
    return groups
end

function make_decoding_order(
    inputs::PreparedMPNNInputs;
    fixed_positions::AbstractVector{<:Integer} = inputs.fix_pos,
    tied_groups::AbstractVector{<:AbstractVector{<:Integer}} = homooligomer_tie_groups(inputs),
    rng::AbstractRNG = Random.default_rng(),
)
    L = length(inputs.mask)
    fixed = Set(Int.(fixed_positions))
    for p in fixed
        1 <= p <= L || throw(ArgumentError("fixed position $p out of bounds for length $L"))
    end

    active = [i for i in 1:L if inputs.mask[i] > 0f0 && !(i in fixed)]
    isempty(active) && throw(ArgumentError("no designable positions remain after fixed/mask filtering"))
    active_set = Set(active)
    all_pos = Set(1:L)

    groups = Vector{Vector{Int}}()
    used = Set{Int}()
    for grp_raw in tied_groups
        grp = sort(unique(Int.(collect(grp_raw))))
        grp = [p for p in grp if p in active_set]
        isempty(grp) && continue
        any(p -> p in used, grp) && throw(ArgumentError("tied groups overlap at positions $(intersect(Set(grp), used))"))
        for p in grp
            push!(used, p)
        end
        push!(groups, grp)
    end
    for p in active
        p in used && continue
        push!(groups, [p])
    end

    # Keep non-designable residues in order to define a complete AR rank map.
    non_designable = sort(collect(setdiff(all_pos, active_set)))
    for p in non_designable
        push!(groups, [p])
    end

    randn = rand(rng, Float32, L)
    priority = Float32[]
    for grp in groups
        p = mean(randn[grp])
        if all(x -> x in fixed, grp)
            p -= 2f0
        elseif all(x -> inputs.mask[x] <= 0f0, grp)
            p += 2f0
        end
        push!(priority, p)
    end
    ord = sortperm(priority)
    groups = groups[ord]

    maxw = maximum(length.(groups))
    order = zeros(Int, length(groups), maxw)
    for i in eachindex(groups)
        g = groups[i]
        order[i, 1:length(g)] .= g
    end
    return order
end

function make_design_spec(
    inputs::PreparedMPNNInputs;
    fixed = nothing,
    designable = nothing,
    redesign_subseq = nothing,
    tied = nothing,
    numbering::Symbol = :pdb,
    bias::Union{Nothing, AbstractArray{<:Real, 2}} = nothing,
    global_bias::Union{Nothing, AbstractVector{<:Real}} = nothing,
    chain_bias::Union{Nothing, AbstractDict} = nothing,
    position_bias::Union{Nothing, AbstractArray{<:Real, 2}} = nothing,
    exclude_aa = nothing,
    exclude_aa_chain::Union{Nothing, AbstractDict} = nothing,
    exclude_aa_pos::Union{Nothing, AbstractDict} = nothing,
)
    L = length(inputs.S)

    designable_set = Set{Int}()
    if designable !== nothing
        union!(designable_set, resolve_positions(inputs, designable; numbering = numbering))
    end
    if redesign_subseq !== nothing
        union!(designable_set, redesignable_from_subseq(inputs, redesign_subseq))
    end
    fixed_from_selector = fixed === nothing ? Int[] : resolve_positions(inputs, fixed; numbering = numbering)

    fixed_positions = if !isempty(designable_set)
        [i for i in 1:L if !(i in designable_set)]
    elseif !isempty(fixed_from_selector)
        fixed_from_selector
    else
        copy(inputs.fix_pos)
    end
    if !isempty(fixed_from_selector)
        fixed_positions = vcat(fixed_positions, fixed_from_selector)
    end
    fixed_positions = sort(unique(Int.(fixed_positions)))

    tied_groups = tied === nothing ? homooligomer_tie_groups(inputs) : parse_tied_groups(inputs, tied; numbering = numbering)
    for grp in tied_groups
        if any(p -> p in fixed_positions, grp)
            throw(ArgumentError("tied groups cannot include fixed positions"))
        end
    end

    bias_af = if bias !== nothing
        b = Float32.(bias)
        size(b, 1) == L || throw(ArgumentError("bias must have L rows"))
        size(b, 2) in (20, 21) || throw(ArgumentError("bias must have 20 or 21 columns"))
        size(b, 2) == 21 ? b : cat(b, zeros(Float32, L, 1); dims = 2)
    elseif global_bias !== nothing || chain_bias !== nothing || position_bias !== nothing ||
           exclude_aa !== nothing || exclude_aa_chain !== nothing || exclude_aa_pos !== nothing
        build_bias_matrix(
            inputs;
            base_bias = inputs.bias,
            global_bias = global_bias,
            chain_bias = chain_bias,
            position_bias = position_bias,
            exclude_aa = exclude_aa,
            exclude_aa_chain = exclude_aa_chain,
            exclude_aa_pos = exclude_aa_pos,
            numbering = numbering,
        )
    else
        nothing
    end

    if !isempty(fixed_positions)
        bias_af = bias_af === nothing ? build_bias_matrix(inputs; base_bias = inputs.bias) : copy(bias_af)
        @inbounds for p in fixed_positions
            1 <= p <= L || throw(ArgumentError("fixed position $p out of bounds for length $L"))
            aa_col = Int(inputs.S[p]) + 1
            bias_af[p, 1:20] .= 0f0
            bias_af[p, aa_col] = 1f7
        end
    end

    return DesignSpec(fixed_positions, tied_groups, bias_af)
end
