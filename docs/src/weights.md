# Weights and Checkpoints

`ProteinMPNN.jl` uses Hugging Face storage for checkpoint distribution.

## Default source

- repo: `MurrellLab/ProteinMPNN.jl`
- revision: `main`

## Weight families

The package recognizes these families:

- `:vanilla` (aliases: `:orig`, `:original`)
- `:soluble`
- `:ca`

## Discover available files

```julia
files = list_hf_weight_files()
```

Returns all `*.safetensors` files in the selected repo/revision.

## Download single checkpoint

```julia
path = download_hf_weights(
    family = :vanilla,
    model_name = "v_48_020",
)
```

## Download checkpoint bundle

```julia
bundle = download_hf_weight_bundle(
    family = :soluble,
    model_name = "v_48_030",
)

bundle.weight_path
bundle.manifest_path
bundle.license_path
```

Bundle download fetches:

- checkpoint safetensors,
- `manifest.json`,
- `LICENSE_ProteinMPNN.txt`.

## Build model directly from checkpoint selection

```julia
model = mk_mpnn_model(
    family = :soluble,
    model_name = "v_48_030",
)
```

`mk_mpnn_model` infers `k_neighbors` from manifest metadata when available.

## Offline usage

If files are already cached by `HuggingFaceApi.jl`:

```julia
model = mk_mpnn_model(local_files_only = true)
```

## Authentication

By default the package uses `HuggingFaceApi.get_token()`. You can override:

```julia
model = mk_mpnn_model(auth_token = "hf_xxx")
```

## Lower-level APIs

- `download_hf_file(...)`: arbitrary file download.
- `params_from_safetensors(path)`: parse tensor state into model params.
- `load_safetensors(path)`: raw tensor dictionary load.
