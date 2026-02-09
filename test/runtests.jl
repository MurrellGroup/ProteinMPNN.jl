using Test
using Random
using ProteinMPNN

@testset "Alphabet Conversion" begin
    af_indices = collect(Int, 0:19)
    af_one_hot = one_hot_aa(af_indices, 21)

    mpnn_one_hot = aa_convert(af_one_hot)
    af_roundtrip = aa_convert(mpnn_one_hot; rev = true)
    @test af_roundtrip ≈ af_one_hot

    mpnn_from_int = aa_convert(af_indices)
    af_from_int_roundtrip = aa_convert(mpnn_from_int; rev = true)
    @test af_from_int_roundtrip ≈ af_one_hot
end

@testset "Input Helpers" begin
    lengths = [2, 3, 1]
    @test chain_index_from_lengths(lengths) == [0, 0, 1, 1, 1, 2]
    @test chain_index_from_lengths(lengths; zero_based = false) == [1, 1, 2, 2, 2, 3]

    native = [0, 1, 2, 3]
    bias_rm = make_bias(native; rm_aa = "C")
    @test all(bias_rm[:, 5] .== -1f6) # C is 5th letter in AF alphabet

    bias_fix = make_bias(native; fix_pos = [2])
    @test bias_fix[2, 2] == 1f7
    @test sum(bias_fix[2, :]) == 1f7
    @test all(bias_fix[[1, 3, 4], :] .== 0f0)
end

@testset "Baseline Fixture" begin
    fixture_path = joinpath(
        pkgdir(ProteinMPNN),
        "reference",
        "baselines",
        "1O91_chainA_seed0_batch2_temp0p1.npz",
    )
    fixture = load_baseline_npz(fixture_path)

    @test haskey(fixture, "inputs_lengths")
    @test haskey(fixture, "inputs_chain_idx")
    @test haskey(fixture, "inputs_bias")
    @test haskey(fixture, "sample_S")

    lengths = vec(Int.(fixture["inputs_lengths"]))
    chain_idx_ref = vec(Int.(fixture["inputs_chain_idx"]))
    @test chain_index_from_lengths(lengths) == chain_idx_ref

    native = vec(Int.(fixture["inputs_S"]))
    @test make_bias(native) ≈ fixture["inputs_bias"]

    sample_s = fixture["sample_S"]
    sample_s_mpnn = aa_convert(sample_s)
    sample_s_roundtrip = aa_convert(sample_s_mpnn; rev = true)
    @test sample_s_roundtrip ≈ sample_s
end
