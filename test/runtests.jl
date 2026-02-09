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

@testset "Graph Utils Parity" begin
    fixture_path = joinpath(
        pkgdir(ProteinMPNN),
        "reference",
        "baselines",
        "1O91_chainA_seed0_batch2_temp0p1.npz",
    )
    fixture = load_baseline_npz(fixture_path)

    X = fixture["inputs_X"]
    mask = vec(Float32.(fixture["inputs_mask"]))
    residue_idx = vec(Int.(fixture["inputs_residue_idx"]))
    chain_idx = vec(Int.(fixture["inputs_chain_idx"]))

    E_idx_ref0 = Int.(fixture["raw_edge_idx"])
    E_idx_jl = edge_index_from_ca(X[:, 2, :], mask; top_k = size(E_idx_ref0, 2))
    @test (E_idx_jl .- 1) == E_idx_ref0

    mask_attend_jl = mask_attend_from_mask(mask, E_idx_jl)
    @test mask_attend_jl ≈ fixture["raw_mask_attend"] atol = 1e-6

    order0 = Int.(fixture["raw_decoding_order0"])
    ar_jl = get_ar_mask(order0)
    @test ar_jl ≈ fixture["raw_ar_mask0"] atol = 1e-6

    ar_masks = autoregressive_masks(mask, E_idx_jl, order0)
    @test ar_masks.ar_mask_attend ≈ fixture["raw_ar_mask_attend0"] atol = 1e-6
    @test ar_masks.mask_bw ≈ fixture["raw_mask_bw0"] atol = 1e-6
    @test ar_masks.mask_fw ≈ fixture["raw_mask_fw0"] atol = 1e-6

    raw = raw_edge_features(X, mask, residue_idx, chain_idx; top_k = size(E_idx_ref0, 2), num_rbf = 16)
    @test (raw.E_idx .- 1) == E_idx_ref0
    @test raw.offset_neighbors == Int.(fixture["raw_offset_neighbors"])
    @test raw.chain_neighbors == Int.(fixture["raw_chain_neighbors"])
    @test raw.positional_buckets == Int.(fixture["raw_positional_bucket"])
    @test maximum(abs.(raw.positional_onehot .- fixture["raw_positional_onehot"])) <= 1e-6
    @test maximum(abs.(raw.rbf_all .- fixture["raw_rbf_all"])) <= 2e-5
end

@testset "NN Ops Parity" begin
    fixture_path = joinpath(
        pkgdir(ProteinMPNN),
        "reference",
        "baselines",
        "1O91_chainA_seed0_batch2_temp0p1.npz",
    )
    fixture = load_baseline_npz(fixture_path)

    pos_onehot = fixture["raw_positional_onehot"]
    rbf_all = fixture["raw_rbf_all"]
    pos_w = fixture["raw_param_pos_w"]
    pos_b = vec(fixture["raw_param_pos_b"])
    edge_w = fixture["raw_param_edge_w"]
    norm_scale = vec(fixture["raw_param_norm_scale"])
    norm_offset = vec(fixture["raw_param_norm_offset"])
    W_e_w = fixture["raw_param_W_e_w"]
    W_e_b = vec(fixture["raw_param_W_e_b"])

    E_positional = linear_lastdim(pos_onehot, pos_w, pos_b)
    @test maximum(abs.(E_positional .- fixture["raw_E_positional"])) <= 2e-5

    E_concat = cat(E_positional, rbf_all; dims = 3)
    @test maximum(abs.(E_concat .- fixture["raw_E_concat"])) <= 2e-5

    E_emb = linear_lastdim(E_concat, edge_w, nothing)
    @test maximum(abs.(E_emb .- fixture["raw_E_emb"])) <= 2e-5

    E_norm = layernorm_lastdim(E_emb, norm_scale, norm_offset; eps = 1e-5)
    @test maximum(abs.(E_norm .- fixture["raw_E_norm"])) <= 2e-5

    h_E0 = linear_lastdim(E_norm, W_e_w, W_e_b)
    @test maximum(abs.(h_E0 .- fixture["raw_h_E0"])) <= 3e-5

    params = EdgeProjectionParams(pos_w, pos_b, edge_w, norm_scale, norm_offset)
    projected = project_edge_embeddings(pos_onehot, rbf_all, params; eps = 1e-5)
    @test maximum(abs.(projected.E_positional .- fixture["raw_E_positional"])) <= 2e-5
    @test maximum(abs.(projected.E_concat .- fixture["raw_E_concat"])) <= 2e-5
    @test maximum(abs.(projected.E_emb .- fixture["raw_E_emb"])) <= 2e-5
    @test maximum(abs.(projected.E_norm .- fixture["raw_E_norm"])) <= 2e-5

    h_E0_block = initial_edge_state(projected.E_norm, W_e_w, W_e_b)
    @test maximum(abs.(h_E0_block .- fixture["raw_h_E0"])) <= 3e-5
end
