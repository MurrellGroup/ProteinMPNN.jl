mutable struct ProteinMPNNModel
    params::ProteinMPNNParams
    family::Symbol
    model_name::String
    weight_path::String
    manifest_path::String
    repo_id::String
    revision::String
    prepared_inputs::Union{Nothing,PreparedMPNNInputs}
end

function _state_matrix32(state::AbstractDict{String, V}, key::AbstractString; transpose::Bool = false) where {V}
    haskey(state, key) || throw(ArgumentError("missing safetensors key: $key"))
    x = state[key]
    ndims(x) == 2 || throw(ArgumentError("expected 2D tensor for key $key"))
    out = Float32.(x)
    transpose && return permutedims(out, (2, 1))
    return out
end

function _state_vector32(state::AbstractDict{String, V}, key::AbstractString) where {V}
    haskey(state, key) || throw(ArgumentError("missing safetensors key: $key"))
    x = state[key]
    ndims(x) == 1 || throw(ArgumentError("expected 1D tensor for key $key"))
    return Float32.(x)
end

function _enc_layer_from_state(state::AbstractDict{String, V}, idx::Integer) where {V}
    p = "encoder_layers.$idx"
    dense = PositionWiseFFParams(
        _state_matrix32(state, "$p.dense.W_in.weight"; transpose = true),
        _state_vector32(state, "$p.dense.W_in.bias"),
        _state_matrix32(state, "$p.dense.W_out.weight"; transpose = true),
        _state_vector32(state, "$p.dense.W_out.bias"),
    )
    return EncLayerParams(
        _state_matrix32(state, "$p.W1.weight"; transpose = true),
        _state_vector32(state, "$p.W1.bias"),
        _state_matrix32(state, "$p.W2.weight"; transpose = true),
        _state_vector32(state, "$p.W2.bias"),
        _state_matrix32(state, "$p.W3.weight"; transpose = true),
        _state_vector32(state, "$p.W3.bias"),
        _state_matrix32(state, "$p.W11.weight"; transpose = true),
        _state_vector32(state, "$p.W11.bias"),
        _state_matrix32(state, "$p.W12.weight"; transpose = true),
        _state_vector32(state, "$p.W12.bias"),
        _state_matrix32(state, "$p.W13.weight"; transpose = true),
        _state_vector32(state, "$p.W13.bias"),
        _state_vector32(state, "$p.norm1.weight"),
        _state_vector32(state, "$p.norm1.bias"),
        _state_vector32(state, "$p.norm2.weight"),
        _state_vector32(state, "$p.norm2.bias"),
        _state_vector32(state, "$p.norm3.weight"),
        _state_vector32(state, "$p.norm3.bias"),
        dense,
    )
end

function _dec_layer_from_state(state::AbstractDict{String, V}, idx::Integer) where {V}
    p = "decoder_layers.$idx"
    dense = PositionWiseFFParams(
        _state_matrix32(state, "$p.dense.W_in.weight"; transpose = true),
        _state_vector32(state, "$p.dense.W_in.bias"),
        _state_matrix32(state, "$p.dense.W_out.weight"; transpose = true),
        _state_vector32(state, "$p.dense.W_out.bias"),
    )
    return DecLayerParams(
        _state_matrix32(state, "$p.W1.weight"; transpose = true),
        _state_vector32(state, "$p.W1.bias"),
        _state_matrix32(state, "$p.W2.weight"; transpose = true),
        _state_vector32(state, "$p.W2.bias"),
        _state_matrix32(state, "$p.W3.weight"; transpose = true),
        _state_vector32(state, "$p.W3.bias"),
        _state_vector32(state, "$p.norm1.weight"),
        _state_vector32(state, "$p.norm1.bias"),
        _state_vector32(state, "$p.norm2.weight"),
        _state_vector32(state, "$p.norm2.bias"),
        dense,
    )
end

function params_from_safetensors_state(
    state::AbstractDict{String, V};
    k_neighbors::Integer = 48,
) where {V}
    edge_projection = EdgeProjectionParams(
        _state_matrix32(state, "features.embeddings.linear.weight"; transpose = true),
        _state_vector32(state, "features.embeddings.linear.bias"),
        _state_matrix32(state, "features.edge_embedding.weight"; transpose = true),
        _state_vector32(state, "features.norm_edges.weight"),
        _state_vector32(state, "features.norm_edges.bias"),
    )

    enc_layers = [_enc_layer_from_state(state, i) for i in 0:2]
    dec_layers = [_dec_layer_from_state(state, i) for i in 0:2]

    return ProteinMPNNParams(
        edge_projection,
        _state_matrix32(state, "W_e.weight"; transpose = true),
        _state_vector32(state, "W_e.bias"),
        _state_matrix32(state, "W_s.weight"; transpose = false),
        enc_layers,
        dec_layers,
        _state_matrix32(state, "W_out.weight"; transpose = true),
        _state_vector32(state, "W_out.bias"),
        Int(k_neighbors),
    )
end

function params_from_safetensors(path::AbstractString; k_neighbors::Integer = 48)
    state = load_safetensors(path)
    return params_from_safetensors_state(state; k_neighbors = k_neighbors)
end

function _manifest_num_edges(manifest_path::AbstractString, family::Symbol, model_name::AbstractString)
    isfile(manifest_path) || return nothing
    manifest = JSON3.read(read(manifest_path, String))
    haskey(manifest, "families") || return nothing
    families = manifest["families"]
    family_folder = _WEIGHT_FAMILY_FOLDERS[family]
    haskey(families, family_folder) || return nothing

    expected_relpath = "$(family_folder)/$(weight_filename(model_name = model_name))"
    family_entry = families[family_folder]
    haskey(family_entry, "checkpoints") || return nothing
    checkpoints = family_entry["checkpoints"]
    for ck in checkpoints
        haskey(ck, "output_safetensors") || continue
        String(ck["output_safetensors"]) == expected_relpath || continue
        haskey(ck, "checkpoint_metadata") || continue
        meta = ck["checkpoint_metadata"]
        haskey(meta, "num_edges") || continue
        num_edges = Int(meta["num_edges"])
        num_edges > 0 || return nothing
        return num_edges
    end
    return nothing
end

function mk_mpnn_model(;
    family::Union{Symbol, AbstractString} = :vanilla,
    model_name::AbstractString = "v_48_020",
    repo_id::AbstractString = DEFAULT_HF_REPO_ID,
    revision::AbstractString = DEFAULT_HF_REVISION,
    auth_token::Union{AbstractString, Nothing} = HuggingFaceApi.get_token(),
    local_files_only::Bool = false,
    k_neighbors::Union{Nothing, Integer} = nothing,
)
    family_key = _normalize_weight_family(family)
    bundle = download_hf_weight_bundle(
        family = family_key,
        model_name = model_name,
        repo_id = repo_id,
        revision = revision,
        auth_token = auth_token,
        local_files_only = local_files_only,
    )

    inferred_k = _manifest_num_edges(bundle.manifest_path, family_key, model_name)
    k = isnothing(k_neighbors) ? (isnothing(inferred_k) ? 48 : inferred_k) : Int(k_neighbors)
    params = params_from_safetensors(bundle.weight_path; k_neighbors = k)

    return ProteinMPNNModel(
        params,
        family_key,
        String(model_name),
        bundle.weight_path,
        bundle.manifest_path,
        repo_id,
        revision,
        nothing,
    )
end

function prep_inputs(model::ProteinMPNNModel; kwargs...)
    prepared = prep_inputs(; kwargs...)
    model.prepared_inputs = prepared
    return prepared
end
