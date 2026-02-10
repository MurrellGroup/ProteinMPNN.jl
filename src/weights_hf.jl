const DEFAULT_HF_REPO_ID = "MurrellLab/ProteinMPNN.jl"
const DEFAULT_HF_REVISION = "main"

const _WEIGHT_FAMILY_FOLDERS = Dict{Symbol, String}(
    :vanilla => "vanilla_model_weights",
    :soluble => "soluble_model_weights",
    :ca => "ca_model_weights",
)

function _normalize_weight_family(family::Union{Symbol, AbstractString})
    key = Symbol(lowercase(String(family)))
    key = key in (:orig, :original) ? :vanilla : key
    haskey(_WEIGHT_FAMILY_FOLDERS, key) || throw(ArgumentError("unknown weight family: $family"))
    return key
end

function weight_filename(; model_name::AbstractString = "v_48_020")
    return "$(model_name).safetensors"
end

function hf_weight_path(;
    family::Union{Symbol, AbstractString} = :vanilla,
    model_name::AbstractString = "v_48_020",
)
    family_key = _normalize_weight_family(family)
    folder = _WEIGHT_FAMILY_FOLDERS[family_key]
    return "$(folder)/$(weight_filename(model_name = model_name))"
end

function list_hf_weight_files(;
    repo_id::AbstractString = DEFAULT_HF_REPO_ID,
    revision::AbstractString = DEFAULT_HF_REVISION,
    auth_token::Union{AbstractString, Nothing} = HuggingFaceApi.get_token(),
)
    files = HuggingFaceApi.list_model_files(repo_id; revision = revision, token = auth_token)
    return filter(f -> endswith(f, ".safetensors"), files)
end

function download_hf_file(
    filename::AbstractString;
    repo_id::AbstractString = DEFAULT_HF_REPO_ID,
    revision::AbstractString = DEFAULT_HF_REVISION,
    auth_token::Union{AbstractString, Nothing} = HuggingFaceApi.get_token(),
    local_files_only::Bool = false,
)
    return HuggingFaceApi.hf_hub_download(
        repo_id,
        filename;
        revision = revision,
        auth_token = auth_token,
        local_files_only = local_files_only,
        cache = true,
    )
end

function download_hf_weights(;
    family::Union{Symbol, AbstractString} = :vanilla,
    model_name::AbstractString = "v_48_020",
    repo_id::AbstractString = DEFAULT_HF_REPO_ID,
    revision::AbstractString = DEFAULT_HF_REVISION,
    auth_token::Union{AbstractString, Nothing} = HuggingFaceApi.get_token(),
    local_files_only::Bool = false,
)
    filename = hf_weight_path(family = family, model_name = model_name)
    return download_hf_file(
        filename;
        repo_id = repo_id,
        revision = revision,
        auth_token = auth_token,
        local_files_only = local_files_only,
    )
end

function download_hf_weight_bundle(;
    family::Union{Symbol, AbstractString} = :vanilla,
    model_name::AbstractString = "v_48_020",
    repo_id::AbstractString = DEFAULT_HF_REPO_ID,
    revision::AbstractString = DEFAULT_HF_REVISION,
    auth_token::Union{AbstractString, Nothing} = HuggingFaceApi.get_token(),
    local_files_only::Bool = false,
)
    weight_path = download_hf_weights(
        family = family,
        model_name = model_name,
        repo_id = repo_id,
        revision = revision,
        auth_token = auth_token,
        local_files_only = local_files_only,
    )

    manifest_path = download_hf_file(
        "manifest.json";
        repo_id = repo_id,
        revision = revision,
        auth_token = auth_token,
        local_files_only = local_files_only,
    )
    license_path = download_hf_file(
        "LICENSE_ProteinMPNN.txt";
        repo_id = repo_id,
        revision = revision,
        auth_token = auth_token,
        local_files_only = local_files_only,
    )

    return (
        weight_path = weight_path,
        manifest_path = manifest_path,
        license_path = license_path,
        family = _normalize_weight_family(family),
        model_name = model_name,
        repo_id = repo_id,
        revision = revision,
    )
end
