struct ParsedProtein
    atom_positions::Array{Float32, 3}
    atom_mask::Array{Float32, 2}
    aatype::Vector{Int32}
    residue_index::Vector{Int32}
    insertion_code::Vector{Char}
    b_factors::Array{Float32, 2}
end

struct PrepPosResult
    residue::Vector{Union{Nothing, Int}}
    chain::Vector{Char}
    length::Vector{Int}
    pos::Vector{Int}
end

@inline function _as_chain_char(x)
    x === nothing && return ' '
    x isa Char && return x
    s = String(x)
    isempty(s) && return ' '
    return s[1]
end

@inline function _parse_pdb_label(token::AbstractString, default_chain::Char)
    m = match(r"^([A-Za-z]?)(-?\d+)([A-Za-z]?)$", strip(String(token)))
    m === nothing && throw(ArgumentError("invalid residue token: $token"))
    c = isempty(m.captures[1]) ? default_chain : m.captures[1][1]
    res = parse(Int, m.captures[2])
    ins = isempty(m.captures[3]) ? ' ' : m.captures[3][1]
    return (chain = c, residue = res, icode = ins)
end

@inline function _find_unique_pdb_index(
    residue_arr::AbstractVector{<:Integer},
    chain_arr::AbstractVector{Char},
    icode_arr::AbstractVector{Char},
    ref,
)
    idxs = findall(
        (residue_arr .== ref.residue) .&
        (chain_arr .== ref.chain) .&
        (icode_arr .== ref.icode),
    )
    if length(idxs) != 1
        icode_s = ref.icode == ' ' ? "" : String(ref.icode)
        throw(ArgumentError("position $(ref.chain)$(ref.residue)$(icode_s) not found uniquely"))
    end
    return idxs[1]
end

function prep_pos(
    pos::AbstractString;
    residue,
    chain,
    icode = fill(' ', length(residue)),
    chain_pos = nothing,
    numbering::Symbol = :pdb,
)
    residue_set = Union{Nothing, Int}[]
    chain_set = Char[]
    icode_set = Char[]
    entry_segment = Int[]
    segment_lengths = Int[]
    numbering in (:pdb, :chain) || throw(ArgumentError("numbering must be :pdb or :chain"))

    default_chain = _as_chain_char(chain[1])
    for idx in split(pos, ",")
        token = strip(idx)
        isempty(token) && continue
        seg = length(segment_lengths) + 1

        if occursin("-", token)
            i_str, j_str = split(token, "-", limit = 2)
        else
            i_str, j_str = token, nothing
        end

        if numbering == :pdb && all(isletter, i_str) && j_str === nothing
            c = i_str[1]
            push!(residue_set, nothing)
            push!(chain_set, c)
            push!(icode_set, ' ')
            push!(entry_segment, seg)
            push!(segment_lengths, 0)
            continue
        end

        if numbering == :chain
            i_chain, i_num = if occursin(":", i_str)
                cs, ns = split(i_str, ":", limit = 2)
                _as_chain_char(cs), parse(Int, ns)
            else
                default_chain, parse(Int, i_str)
            end
            j_chain, j_num = if j_str === nothing
                i_chain, i_num
            elseif occursin(":", j_str)
                cs, ns = split(j_str, ":", limit = 2)
                _as_chain_char(cs), parse(Int, ns)
            else
                i_chain, parse(Int, j_str)
            end
            i_chain == j_chain || throw(ArgumentError("chain-position ranges must stay within one chain"))
            step = i_num <= j_num ? 1 : -1
            for r in i_num:step:j_num
                push!(residue_set, r)
                push!(chain_set, i_chain)
                push!(icode_set, ' ')
                push!(entry_segment, seg)
            end
            push!(segment_lengths, abs(j_num - i_num) + 1)
        else
            i_ref = _parse_pdb_label(i_str, default_chain)
            j_ref = j_str === nothing ? i_ref : _parse_pdb_label(j_str, i_ref.chain)
            i_ref.chain == j_ref.chain || throw(ArgumentError("PDB residue ranges must stay within one chain"))

            # Keep range semantics by walking contiguous residues in file order between endpoints.
            residue_arr = Int.(residue)
            chain_arr = _as_chain_char.(chain)
            icode_arr = Char[_as_chain_char(c) for c in icode]
            i_idx = _find_unique_pdb_index(residue_arr, chain_arr, icode_arr, i_ref)
            j_idx = _find_unique_pdb_index(residue_arr, chain_arr, icode_arr, j_ref)
            lo, hi = minmax(i_idx, j_idx)
            for row_idx in lo:hi
                chain_arr[row_idx] == i_ref.chain || continue
                push!(residue_set, residue_arr[row_idx])
                push!(chain_set, chain_arr[row_idx])
                push!(icode_set, icode_arr[row_idx])
                push!(entry_segment, seg)
            end
            push!(segment_lengths, hi - lo + 1)
        end
    end

    residue_arr = Int.(residue)
    chain_arr = _as_chain_char.(chain)
    icode_arr = Char[_as_chain_char(c) for c in icode]
    chain_pos_arr = chain_pos === nothing ? Int.(collect(1:length(residue_arr))) : Int.(chain_pos)

    pos_set = Int[]
    for entry_i in eachindex(residue_set)
        i = residue_set[entry_i]
        c = chain_set[entry_i]
        if i === nothing
            idxs = findall(ch -> ch == c, chain_arr)
            isempty(idxs) && throw(ArgumentError("chain $c not found"))
            append!(pos_set, idxs .- 1)
            segment_lengths[entry_segment[entry_i]] = length(idxs)
        else
            if numbering == :chain
                idxs = findall((chain_arr .== c) .& (chain_pos_arr .== i))
                length(idxs) == 1 || throw(ArgumentError("chain position $i in chain $c not found uniquely"))
                push!(pos_set, idxs[1] - 1)
            else
                icode_here = icode_set[entry_i]
                idxs = findall((residue_arr .== i) .& (chain_arr .== c) .& (icode_arr .== icode_here))
                if length(idxs) != 1
                    idxs = findall((residue_arr .== i) .& (chain_arr .== c))
                end
                length(idxs) == 1 || throw(ArgumentError("position $i in chain $c not found uniquely"))
                push!(pos_set, idxs[1] - 1)
            end
        end
    end

    return PrepPosResult(residue_set, chain_set, segment_lengths, pos_set)
end

const _BatchRecord = NamedTuple{
    (:aatype, :all_atom_positions, :all_atom_mask),
    Tuple{Vector{Int32}, Array{Float32, 3}, Array{Float32, 2}},
}
const _CBRecord = NamedTuple{(:atoms, :mask), Tuple{Array{Float32, 2}, Vector{Float32}}}
const _PDBIndexRecord = NamedTuple{
    (:residue, :chain, :icode, :chain_pos),
    Tuple{Vector{Int32}, Vector{Union{Nothing, String}}, Vector{Char}, Vector{Int32}},
}

struct PreparedPDB{TB, TI, TC}
    batch::TB
    residue_index::Vector{Int32}
    idx::TI
    lengths::Vector{Int}
    cb_feat::TC
end

struct PreparedMPNNInputs{TP<:PreparedPDB}
    X::Array{Float32, 3}
    mask::Vector{Float32}
    S::Vector{Int32}
    residue_idx::Vector{Int32}
    chain_idx::Vector{Int}
    lengths::Vector{Int}
    bias::Matrix{Float32}
    fix_pos::Vector{Int}
    pdb::TP
    tied_lengths::Bool
    len::Int
end

const _AF_ATOM_TYPES = [
    "N", "CA", "C", "CB", "O", "CG", "CG1", "CG2", "OG", "OG1", "SG", "CD",
    "CD1", "CD2", "ND1", "ND2", "OD1", "OD2", "SD", "CE", "CE1", "CE2", "CE3",
    "NE", "NE1", "NE2", "OE1", "OE2", "CH2", "NH1", "NH2", "OH", "CZ", "CZ2",
    "CZ3", "NZ", "OXT",
]

const _AF_ATOM_ORDER = Dict{String, Int}(name => i for (i, name) in enumerate(_AF_ATOM_TYPES))

const _AF_RESTYPE_3TO1 = Dict(
    "ALA" => 'A', "ARG" => 'R', "ASN" => 'N', "ASP" => 'D', "CYS" => 'C',
    "GLN" => 'Q', "GLU" => 'E', "GLY" => 'G', "HIS" => 'H', "ILE" => 'I',
    "LEU" => 'L', "LYS" => 'K', "MET" => 'M', "PHE" => 'F', "PRO" => 'P',
    "SER" => 'S', "THR" => 'T', "TRP" => 'W', "TYR" => 'Y', "VAL" => 'V',
)

const _AF_RESTYPE_ORDER = Dict(
    'A' => 0, 'R' => 1, 'N' => 2, 'D' => 3, 'C' => 4, 'Q' => 5, 'E' => 6, 'G' => 7,
    'H' => 8, 'I' => 9, 'L' => 10, 'K' => 11, 'M' => 12, 'F' => 13, 'P' => 14,
    'S' => 15, 'T' => 16, 'W' => 17, 'Y' => 18, 'V' => 19,
)

const _COLAB_MODRES = Dict(
    "MSE" => "MET", "MLY" => "LYS", "FME" => "MET", "HYP" => "PRO",
    "TPO" => "THR", "CSO" => "CYS", "SEP" => "SER", "M3L" => "LYS",
    "HSK" => "HIS", "SAC" => "SER", "PCA" => "GLU", "DAL" => "ALA",
    "CME" => "CYS", "CSD" => "CYS", "OCS" => "CYS", "DPR" => "PRO",
    "B3K" => "LYS", "ALY" => "LYS", "YCM" => "CYS", "MLZ" => "LYS",
    "4BF" => "TYR", "KCX" => "LYS", "B3E" => "GLU", "B3D" => "ASP",
    "HZP" => "PRO", "CSX" => "CYS", "BAL" => "ALA", "HIC" => "HIS",
    "DBZ" => "ALA", "DCY" => "CYS", "DVA" => "VAL", "NLE" => "LEU",
    "SMC" => "CYS", "AGM" => "ARG", "B3A" => "ALA", "DAS" => "ASP",
    "DLY" => "LYS", "DSN" => "SER", "DTH" => "THR", "GL3" => "GLY",
    "HY3" => "PRO", "LLP" => "LYS", "MGN" => "GLN", "MHS" => "HIS",
    "TRQ" => "TRP", "B3Y" => "TYR", "PHI" => "PHE", "PTR" => "TYR",
    "TYS" => "TYR", "IAS" => "ASP", "GPL" => "LYS", "KYN" => "TRP",
    "SEC" => "CYS",
)

@inline function _field(line::AbstractString, i::Integer, j::Integer)
    i > j && return ""
    n = lastindex(line)
    if i > n
        return ""
    end
    s = max(Int(i), 1)
    e = min(Int(j), n)
    s > e && return ""
    return line[s:e]
end

@inline _strip_field(line::AbstractString, i::Integer, j::Integer) = strip(_field(line, i, j))

@inline function _parse_int_field(line::AbstractString, i::Integer, j::Integer; default::Int = 0)
    s = _strip_field(line, i, j)
    isempty(s) && return default
    v = tryparse(Int, s)
    v === nothing && return default
    return v
end

@inline function _parse_float_field(line::AbstractString, i::Integer, j::Integer; default::Float32 = 0f0)
    s = _strip_field(line, i, j)
    isempty(s) && return default
    v = tryparse(Float32, s)
    v === nothing && return default
    return v
end

function _normalize_chain_filter(chains)
    if chains === nothing
        return nothing
    end
    if chains isa AbstractString
        if occursin(",", chains)
            return [strip(c) for c in split(chains, ",") if !isempty(strip(c))]
        end
        return [String(chains)]
    end
    out = String[]
    for c in chains
        c === nothing && continue
        push!(out, String(c))
    end
    return out
end

function _normalize_model_filter(models)
    models === nothing && return nothing
    if models isa Integer
        return [Int(models)]
    end
    return Int.(collect(models))
end

function pdb_to_string(pdb_file::AbstractString; chains = nothing, models = nothing)
    chain_filter = _normalize_chain_filter(chains)
    model_filter = _normalize_model_filter(models)

    modres = copy(_COLAB_MODRES)
    lines = String[]
    seen = Set{String}()
    model = 1

    old_lines = if occursin('\n', pdb_file)
        split(String(pdb_file), '\n')
    else
        readlines(String(pdb_file))
    end

    for line in old_lines
        if startswith(line, "MODEL")
            model = _parse_int_field(line, 6, lastindex(line); default = model)
        end
        if model_filter === nothing || (model in model_filter)
            if startswith(line, "MODRES")
                k = _field(line, 13, 15)
                v = _field(line, 25, 27)
                if !haskey(modres, k) && haskey(_AF_RESTYPE_3TO1, v)
                    modres[k] = v
                end
            end
            if startswith(line, "HETATM")
                k = _field(line, 18, 20)
                if haskey(modres, k)
                    suffix = lastindex(line) >= 21 ? line[21:end] : ""
                    line = "ATOM  " * _field(line, 7, 17) * modres[k] * suffix
                end
            end
            if startswith(line, "ATOM")
                chain = _field(line, 22, 22)
                if chain_filter === nothing || (chain in chain_filter)
                    atom = _strip_field(line, 13, 16)
                    resi = _field(line, 18, 20)
                    resn = _strip_field(line, 23, 27)
                    if !isempty(resn) && isletter(last(resn))
                        resn = resn[1:(end - 1)]
                        left = _field(line, 1, 26)
                        right = lastindex(line) >= 28 ? line[28:end] : ""
                        line = left * " " * right
                    end
                    key = string(model, "_", chain, "_", resn, "_", resi, "_", atom)
                    if !(key in seen)
                        push!(lines, line)
                        push!(seen, key)
                    end
                end
            end
            if startswith(line, "MODEL") || startswith(line, "TER") || startswith(line, "ENDMDL")
                push!(lines, line)
            end
        end
    end

    return join(lines, "\n")
end

function from_pdb_string(pdb_str::AbstractString; chain_id::Union{Nothing, AbstractString} = nothing)
    lines = split(String(pdb_str), '\n')

    model_ids = Int[]
    for line in lines
        startswith(line, "MODEL") || continue
        push!(model_ids, _parse_int_field(line, 6, lastindex(line); default = 1))
    end
    if !isempty(model_ids) && length(unique(model_ids)) != 1
        throw(ArgumentError("Only single model PDBs are supported. Found $(length(unique(model_ids))) models."))
    end

    chain_target = chain_id === nothing ? nothing : (isempty(chain_id) ? nothing : chain_id[1])

    residue_lookup = Dict{Tuple{Char, Int, Char}, Int}()
    residue_chain = Char[]
    residue_resname = String[]
    residue_resseq = Int32[]
    residue_icode = Char[]
    residue_pos = Matrix{Float32}[]
    residue_mask = Vector{Float32}[]
    residue_b = Vector{Float32}[]

    for line in lines
        startswith(line, "ATOM") || continue
        length(line) >= 54 || continue

        chain = isempty(_field(line, 22, 22)) ? ' ' : _field(line, 22, 22)[1]
        if chain_target !== nothing && chain != chain_target
            continue
        end

        resseq = _parse_int_field(line, 23, 26; default = typemin(Int))
        resseq == typemin(Int) && continue
        icode_s = _field(line, 27, 27)
        icode = isempty(icode_s) ? ' ' : icode_s[1]
        key = (chain, resseq, icode)
        idx = get!(residue_lookup, key) do
            push!(residue_chain, chain)
            push!(residue_resname, _strip_field(line, 18, 20))
            push!(residue_resseq, Int32(resseq))
            push!(residue_icode, icode)
            push!(residue_pos, zeros(Float32, length(_AF_ATOM_TYPES), 3))
            push!(residue_mask, zeros(Float32, length(_AF_ATOM_TYPES)))
            push!(residue_b, zeros(Float32, length(_AF_ATOM_TYPES)))
            return length(residue_chain)
        end

        atom_name = _strip_field(line, 13, 16)
        atom_i = get(_AF_ATOM_ORDER, atom_name, 0)
        atom_i == 0 && continue

        x = _parse_float_field(line, 31, 38)
        y = _parse_float_field(line, 39, 46)
        z = _parse_float_field(line, 47, 54)
        b = _parse_float_field(line, 61, 66)

        residue_pos[idx][atom_i, 1] = x
        residue_pos[idx][atom_i, 2] = y
        residue_pos[idx][atom_i, 3] = z
        residue_mask[idx][atom_i] = 1f0
        residue_b[idx][atom_i] = b
    end

    if chain_target === nothing
        n_chains = length(unique(residue_chain))
        n_chains <= 1 || throw(ArgumentError("Only single chain PDBs are supported when chain_id is not specified. Found $n_chains chains."))
    else
        any(c -> c == chain_target, residue_chain) || throw(ArgumentError("Chain $(chain_target) not found in pdb string"))
    end

    keep = findall(i -> sum(residue_mask[i]) >= 0.5f0, eachindex(residue_mask))
    L = length(keep)

    atom_positions = zeros(Float32, L, length(_AF_ATOM_TYPES), 3)
    atom_mask = zeros(Float32, L, length(_AF_ATOM_TYPES))
    insertion_code = Vector{Char}(undef, L)
    b_factors = zeros(Float32, L, length(_AF_ATOM_TYPES))
    aatype = Vector{Int32}(undef, L)
    residue_index = Vector{Int32}(undef, L)

    for (out_i, src_i) in enumerate(keep)
        res_short = get(_AF_RESTYPE_3TO1, residue_resname[src_i], 'X')
        restype_idx = get(_AF_RESTYPE_ORDER, res_short, 20)
        aatype[out_i] = Int32(restype_idx)
        residue_index[out_i] = residue_resseq[src_i]
        insertion_code[out_i] = residue_icode[src_i]
        atom_positions[out_i, :, :] .= residue_pos[src_i]
        atom_mask[out_i, :] .= residue_mask[src_i]
        b_factors[out_i, :] .= residue_b[src_i]
    end

    return ParsedProtein(atom_positions, atom_mask, aatype, residue_index, insertion_code, b_factors)
end

function _add_cb!(all_atom_positions::Array{Float32, 3}, all_atom_mask::Array{Float32, 2})
    n_idx = _AF_ATOM_ORDER["N"]
    ca_idx = _AF_ATOM_ORDER["CA"]
    c_idx = _AF_ATOM_ORDER["C"]
    cb_idx = _AF_ATOM_ORDER["CB"]

    N = all_atom_positions[:, n_idx, :]
    CA = all_atom_positions[:, ca_idx, :]
    C = all_atom_positions[:, c_idx, :]
    b = CA .- N
    c = C .- CA
    cb_atoms = (-0.58273431f0 .* _rowwise_cross(b, c)) .+ (0.56802827f0 .* b) .- (0.54067466f0 .* c) .+ CA

    cb_mask = all_atom_mask[:, n_idx] .* all_atom_mask[:, ca_idx] .* all_atom_mask[:, c_idx]
    existing = all_atom_mask[:, cb_idx]
    @inbounds for i in axes(all_atom_positions, 1)
        if existing[i] < 0.5f0
            all_atom_positions[i, cb_idx, :] .= cb_atoms[i, :]
        end
        all_atom_mask[i, cb_idx] = (existing[i] + cb_mask[i]) > 0f0 ? 1f0 : 0f0
    end
    return (atoms = copy(all_atom_positions[:, cb_idx, :]), mask = copy(cb_mask))
end

function _scatter_vec(x::AbstractVector{T}, r::AbstractVector{<:Integer}, len::Integer, default::T) where {T}
    len_i = Int(len)
    y = fill(default, len_i)
    @inbounds for src in eachindex(x, r)
        dest = Int(r[src]) + 1
        1 <= dest <= len_i || throw(BoundsError(y, dest))
        y[dest] = x[src]
    end
    return y
end

function _scatter_mat(x::AbstractArray{T, 2}, r::AbstractVector{<:Integer}, len::Integer, default::T) where {T}
    len_i = Int(len)
    y = fill(default, len_i, size(x, 2))
    @inbounds for src in axes(x, 1)
        dest = Int(r[src]) + 1
        1 <= dest <= len_i || throw(BoundsError(y, dest))
        for j in axes(x, 2)
            y[dest, j] = x[src, j]
        end
    end
    return y
end

function _scatter_t3(x::AbstractArray{T, 3}, r::AbstractVector{<:Integer}, len::Integer, default::T) where {T}
    len_i = Int(len)
    y = fill(default, len_i, size(x, 2), size(x, 3))
    @inbounds for src in axes(x, 1)
        dest = Int(r[src]) + 1
        1 <= dest <= len_i || throw(BoundsError(y, dest))
        for j in axes(x, 2), k in axes(x, 3)
            y[dest, j, k] = x[src, j, k]
        end
    end
    return y
end

function _normalize_chain_list(chain)
    if chain isa AbstractString && occursin(",", chain)
        return [strip(c) for c in split(chain, ",") if !isempty(strip(c))]
    elseif chain isa AbstractVector
        return collect(chain)
    else
        return [chain]
    end
end

function _nth_or_scalar(x, i::Integer, default)
    x === nothing && return default
    if x isa AbstractVector
        return x[Int(i)]
    end
    return x
end

function prep_pdb(
    pdb_filename::AbstractString;
    chain = nothing,
    offsets = nothing,
    lengths = nothing,
    ignore_missing = false,
)
    chains = _normalize_chain_list(chain)
    outputs_batch = _BatchRecord[]
    outputs_residue_index = Vector{Vector{Int32}}()
    outputs_cb = _CBRecord[]
    residue_idx_records = Vector{Vector{Int32}}()
    idx_records = _PDBIndexRecord[]
    full_lengths = Int[]
    last = Int32(0)

    for (n, chain_i_raw) in enumerate(chains)
        chain_i = chain_i_raw === nothing ? nothing : String(chain_i_raw)
        pdb_str = pdb_to_string(pdb_filename; chains = chain_i, models = [1])
        protein_obj = from_pdb_string(pdb_str; chain_id = chain_i)

        batch = (
            aatype = copy(protein_obj.aatype),
            all_atom_positions = copy(protein_obj.atom_positions),
            all_atom_mask = copy(protein_obj.atom_mask),
            residue_index = copy(protein_obj.residue_index),
            insertion_code = copy(protein_obj.insertion_code),
            chain_pos = Int32.(collect(1:length(protein_obj.residue_index))),
        )

        cb_feat = _add_cb!(batch.all_atom_positions, batch.all_atom_mask)
        im = _nth_or_scalar(ignore_missing, n, false)

        if im
            keep = findall(batch.all_atom_mask[:, 1] .== 1f0)
            batch = (
                aatype = batch.aatype[keep],
                all_atom_positions = batch.all_atom_positions[keep, :, :],
                all_atom_mask = batch.all_atom_mask[keep, :],
                residue_index = batch.residue_index[keep],
                insertion_code = batch.insertion_code[keep],
                chain_pos = batch.chain_pos[keep],
            )
            residue_index_out = Int32.(batch.residue_index .+ last)
        else
            offset = Int(_nth_or_scalar(offsets, n, 0))
            r = Int.(offset .+ (protein_obj.residue_index .- minimum(protein_obj.residue_index)))
            len = Int(_nth_or_scalar(lengths, n, maximum(r) + 1))

            batch = (
                aatype = _scatter_vec(batch.aatype, r, len, Int32(-1)),
                all_atom_positions = _scatter_t3(batch.all_atom_positions, r, len, 0f0),
                all_atom_mask = _scatter_mat(batch.all_atom_mask, r, len, 0f0),
                residue_index = _scatter_vec(batch.residue_index, r, len, Int32(-1)),
                insertion_code = _scatter_vec(batch.insertion_code, r, len, ' '),
                chain_pos = _scatter_vec(batch.chain_pos, r, len, Int32(-1)),
            )
            residue_index_out = Int32.(collect(0:(len - 1)) .+ last)
        end

        last = residue_index_out[end] + 50
        push!(outputs_batch, (aatype = batch.aatype, all_atom_positions = batch.all_atom_positions, all_atom_mask = batch.all_atom_mask))
        push!(outputs_residue_index, residue_index_out)
        push!(outputs_cb, cb_feat)
        push!(residue_idx_records, batch.residue_index)
        chain_label = chain_i === nothing ? nothing : chain_i
        push!(
            idx_records,
            (
                residue = batch.residue_index,
                chain = fill(chain_label, length(batch.residue_index)),
                icode = batch.insertion_code,
                chain_pos = batch.chain_pos,
            ),
        )
        push!(full_lengths, length(residue_index_out))
    end

    batch_concat = (
        aatype = reduce(vcat, getfield.(outputs_batch, :aatype)),
        all_atom_positions = reduce((a, b) -> cat(a, b; dims = 1), getfield.(outputs_batch, :all_atom_positions)),
        all_atom_mask = reduce(vcat, getfield.(outputs_batch, :all_atom_mask)),
    )
    residue_index_concat = reduce(vcat, outputs_residue_index)
    cb_concat = (
        atoms = reduce(vcat, getfield.(outputs_cb, :atoms)),
        mask = reduce(vcat, getfield.(outputs_cb, :mask)),
    )
    idx = (
        residue = reduce(vcat, residue_idx_records),
        chain = reduce(vcat, getfield.(idx_records, :chain)),
        icode = reduce(vcat, getfield.(idx_records, :icode)),
        chain_pos = reduce(vcat, getfield.(idx_records, :chain_pos)),
    )
    return PreparedPDB(batch_concat, residue_index_concat, idx, full_lengths, cb_concat)
end

function prep_inputs(;
    pdb_filename::AbstractString,
    chain = nothing,
    homooligomer::Bool = false,
    ignore_missing = true,
    fix_pos::Union{Nothing, AbstractVector{<:Integer}, AbstractString} = nothing,
    fix_numbering::Symbol = :pdb,
    inverse::Bool = false,
    rm_aa::Union{Nothing, AbstractString} = nothing,
)
    pdb = prep_pdb(
        pdb_filename;
        chain = chain,
        ignore_missing = ignore_missing,
    )

    atom_idx = (_AF_ATOM_ORDER["N"], _AF_ATOM_ORDER["CA"], _AF_ATOM_ORDER["C"], _AF_ATOM_ORDER["O"])
    lengths = pdb.lengths
    chain_idx = chain_index_from_lengths(lengths)
    L = sum(lengths)

    X = pdb.batch.all_atom_positions[:, collect(atom_idx), :]
    mask = pdb.batch.all_atom_mask[:, _AF_ATOM_ORDER["CA"]]
    S = pdb.batch.aatype
    residue_idx = pdb.residue_index
    fixed_positions = Int[]
    bias = make_bias(S; rm_aa = rm_aa)

    if fix_pos !== nothing
        positions = if fix_pos isa AbstractString
            pos_info = prep_pos(
                String(fix_pos);
                residue = pdb.idx.residue,
                chain = pdb.idx.chain,
                icode = hasproperty(pdb.idx, :icode) ? pdb.idx.icode : fill(' ', length(pdb.idx.residue)),
                chain_pos = hasproperty(pdb.idx, :chain_pos) ? pdb.idx.chain_pos : nothing,
                numbering = fix_numbering,
            )
            Int.(pos_info.pos .+ 1)
        else
            Int.(collect(fix_pos))
        end
        if inverse
            fixed = Set(positions)
            positions = [i for i in 1:L if !(i in fixed)]
        end
        fixed_positions = positions
        !isempty(positions) && (bias = make_bias(S; rm_aa = rm_aa, fix_pos = positions))
    end

    tied_lengths = false
    len = L
    if homooligomer
        all(==(first(lengths)), lengths) || throw(ArgumentError("homooligomer=true requires equal chain lengths"))
        tied_lengths = true
        len = first(lengths)
    end

    return PreparedMPNNInputs(X, mask, S, residue_idx, chain_idx, lengths, bias, fixed_positions, pdb, tied_lengths, len)
end
