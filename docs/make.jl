using Pkg
Pkg.activate(@__DIR__)
Pkg.develop(PackageSpec(path = joinpath(@__DIR__, "..")))
Pkg.instantiate()

using Documenter
using ProteinMPNN

makedocs(
    sitename = "ProteinMPNN.jl",
    modules = [ProteinMPNN],
    format = Documenter.HTML(),
    pages = [
        "Home" => "index.md",
        "Getting Started" => "getting_started.md",
        "Weights and Checkpoints" => "weights.md",
        "PDB Parsing and prep_inputs" => "prep_inputs.md",
        "Sampling and Scoring" => "sampling.md",
        "Design Controls" => "design_controls.md",
        "Joint Multi-Target Design" => "joint_design.md",
        "Parity, AD, and GPU" => "parity_and_ad.md",
        "Architecture" => "architecture.md",
        "API Reference" => "api_reference.md",
        "Troubleshooting" => "troubleshooting.md",
    ],
)

# Set repo URL to your remote if you want deploydocs in CI.
# deploydocs(repo = "github.com/MurrellLab/ProteinMPNN.jl.git")
