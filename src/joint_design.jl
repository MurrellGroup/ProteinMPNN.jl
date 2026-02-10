struct JointPreparedInputs{TP<:PreparedMPNNInputs}
    combined::PreparedMPNNInputs
    inputs::Vector{TP}
    offsets::Vector{Int}
    labels::Vector{String}
end

function combine_prepared_inputs(
    inputs::AbstractVector{<:PreparedMPNNInputs};
    labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    coordinate_shift::Real = 10_000.0,
)
    n = length(inputs)
    n > 0 || throw(ArgumentError("combine_prepared_inputs requires at least one input"))
    lbls = labels === nothing ? ["t$(i)" for i in 1:n] : String.(labels)
    length(lbls) == n || throw(ArgumentError("labels length must match number of inputs"))

    offsets = zeros(Int, n)
    total = 0
    for i in 1:n
        offsets[i] = total
        total += length(inputs[i].S)
    end

    X_parts = Vector{Array{Float32, 3}}(undef, n)
    mask_parts = Vector{Vector{Float32}}(undef, n)
    S_parts = Vector{Vector{Int32}}(undef, n)
    residue_parts = Vector{Vector{Int32}}(undef, n)
    bias_parts = Vector{Matrix{Float32}}(undef, n)
    fix_parts = Vector{Vector{Int}}(undef, n)

    batch_aatype = Vector{Vector{Int32}}(undef, n)
    batch_pos = Vector{Array{Float32, 3}}(undef, n)
    batch_mask = Vector{Array{Float32, 2}}(undef, n)
    pdb_residue = Vector{Vector{Int32}}(undef, n)
    pdb_chain = Vector{Vector{Union{Nothing, String}}}(undef, n)
    pdb_icode = Vector{Vector{Char}}(undef, n)
    pdb_chain_pos = Vector{Vector{Int32}}(undef, n)
    cb_atoms_parts = Vector{Array{Float32, 2}}(undef, n)
    cb_mask_parts = Vector{Vector{Float32}}(undef, n)
    lengths_parts = Vector{Vector{Int}}(undef, n)

    residue_offset = Int32(0)
    shift = Float32(coordinate_shift)
    for i in 1:n
        inp = inputs[i]
        off = offsets[i]

        Xi = Float32.(copy(inp.X))
        Xi[:, :, 1] .+= Float32(i - 1) * shift
        X_parts[i] = Xi
        mask_parts[i] = Float32.(copy(inp.mask))
        S_parts[i] = Int32.(copy(inp.S))
        residue_parts[i] = Int32.(inp.residue_idx .+ residue_offset)
        bias_parts[i] = Float32.(copy(inp.bias))
        fix_parts[i] = Int.(off .+ inp.fix_pos)

        bi = inp.pdb.batch
        posi = Float32.(copy(bi.all_atom_positions))
        posi[:, :, 1] .+= Float32(i - 1) * shift
        batch_aatype[i] = Int32.(copy(bi.aatype))
        batch_pos[i] = posi
        batch_mask[i] = Float32.(copy(bi.all_atom_mask))
        pdb_residue[i] = Int32.(inp.pdb.residue_index .+ residue_offset)

        idx = inp.pdb.idx
        chain_raw = hasproperty(idx, :chain) ? getproperty(idx, :chain) : fill(nothing, length(inp.pdb.residue_index))
        chain_pos_raw = hasproperty(idx, :chain_pos) ? Int32.(getproperty(idx, :chain_pos)) : Int32.(collect(1:length(inp.pdb.residue_index)))
        icode_raw = hasproperty(idx, :icode) ? Char.(getproperty(idx, :icode)) : fill(' ', length(inp.pdb.residue_index))
        residue_raw = hasproperty(idx, :residue) ? Int32.(getproperty(idx, :residue)) : Int32.(inp.pdb.residue_index)

        chain_new = Vector{Union{Nothing, String}}(undef, length(chain_raw))
        for j in eachindex(chain_raw)
            c = chain_raw[j]
            cstr = c === nothing ? lbls[i] : "$(lbls[i]):$(c)"
            chain_new[j] = cstr
        end
        pdb_chain[i] = chain_new
        pdb_icode[i] = icode_raw
        pdb_chain_pos[i] = chain_pos_raw
        pdb_residue[i] = residue_raw

        cbi = inp.pdb.cb_feat
        cbat = Float32.(copy(cbi.atoms))
        cbat[:, 1] .+= Float32(i - 1) * shift
        cb_atoms_parts[i] = cbat
        cb_mask_parts[i] = Float32.(copy(cbi.mask))
        lengths_parts[i] = Int.(copy(inp.lengths))

        residue_offset += Int32(maximum(abs.(inp.residue_idx)) + 1_000)
    end

    lengths_cat = reduce(vcat, lengths_parts)
    chain_idx = chain_index_from_lengths(lengths_cat)
    X = reduce((a, b) -> cat(a, b; dims = 1), X_parts)
    mask = reduce(vcat, mask_parts)
    S = reduce(vcat, S_parts)
    residue_idx = reduce(vcat, residue_parts)
    bias = reduce(vcat, bias_parts)
    fix_pos = sort(unique(reduce(vcat, fix_parts)))

    batch_concat = (
        aatype = reduce(vcat, batch_aatype),
        all_atom_positions = reduce((a, b) -> cat(a, b; dims = 1), batch_pos),
        all_atom_mask = reduce(vcat, batch_mask),
    )
    residue_index_concat = reduce(vcat, residue_parts)
    idx_concat = (
        residue = reduce(vcat, pdb_residue),
        chain = reduce(vcat, pdb_chain),
        icode = reduce(vcat, pdb_icode),
        chain_pos = reduce(vcat, pdb_chain_pos),
    )
    cb_concat = (
        atoms = reduce(vcat, cb_atoms_parts),
        mask = reduce(vcat, cb_mask_parts),
    )
    pdb = PreparedPDB(batch_concat, residue_index_concat, idx_concat, lengths_cat, cb_concat)

    combined = PreparedMPNNInputs(
        X,
        mask,
        S,
        residue_idx,
        chain_idx,
        lengths_cat,
        bias,
        fix_pos,
        pdb,
        false,
        sum(lengths_cat),
    )
    return JointPreparedInputs(combined, collect(inputs), offsets, lbls)
end

function _resolve_joint_tied_groups(
    joint::JointPreparedInputs,
    tied_groups;
    numbering::Symbol = :pdb,
)
    tied_groups === nothing && return Vector{Vector{Int}}()
    out = Vector{Vector{Int}}()
    for grp in tied_groups
        g = Int[]
        for member in grp
            member isa Tuple && length(member) == 2 || throw(ArgumentError("joint tie members must be (target_index, selector) tuples"))
            target = Int(member[1])
            1 <= target <= length(joint.inputs) || throw(ArgumentError("invalid target index in tied group: $target"))
            selector = member[2]
            local_pos = resolve_positions(joint.inputs[target], selector; numbering = numbering)
            append!(g, joint.offsets[target] .+ local_pos)
        end
        g = unique(g)
        length(g) >= 2 && push!(out, g)
    end
    return out
end

function sample_parallel_joint(
    model::ProteinMPNNModel;
    inputs::AbstractVector{<:PreparedMPNNInputs},
    labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    tied_groups = nothing,
    numbering::Symbol = :global,
    kwargs...,
)
    joint = combine_prepared_inputs(inputs; labels = labels)
    tied_global = _resolve_joint_tied_groups(joint, tied_groups; numbering = numbering)

    out = sample_parallel(
        model;
        inputs = joint.combined,
        tied = tied_global,
        numbering = :global,
        kwargs...,
    )

    per_target = Vector{Any}(undef, length(joint.inputs))
    for t in eachindex(joint.inputs)
        inp = joint.inputs[t]
        start = joint.offsets[t] + 1
        stop = joint.offsets[t] + length(inp.S)
        S_t = out.S[:, start:stop, :]
        logits_t = out.logits[:, start:stop, :]
        seq_t = _seq_strings(S_t, inp.lengths, inp.tied_lengths)
        score_t, seqid_t = _score_and_seqid(logits_t, S_t, inp)
        per_target[t] = (
            label = joint.labels[t],
            S = S_t,
            logits = logits_t,
            seq = seq_t,
            score = score_t,
            seqid = seqid_t,
        )
    end

    return (
        combined = out,
        per_target = per_target,
        joint = joint,
    )
end
