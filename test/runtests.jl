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

    pos_info = prep_pos("A10-11,B"; residue = [10, 11, 12, 10, 11], chain = ["A", "A", "A", "B", "B"])
    @test pos_info.pos == [0, 1, 3, 4]
end

@testset "PDB Prep Parity" begin
    fixture_path = joinpath(
        pkgdir(ProteinMPNN),
        "reference",
        "baselines",
        "1O91_chainA_seed0_batch2_temp0p1.npz",
    )
    fixture = load_baseline_npz(fixture_path)
    pdb_path = joinpath(pkgdir(ProteinMPNN), "..", "ColabDesign", "mpnn", "pdb", "1O91.pdb")

    prepped = prep_inputs(
        pdb_filename = pdb_path,
        chain = "A",
        ignore_missing = true,
    )

    @test prepped.lengths == vec(Int.(fixture["inputs_lengths"]))
    @test prepped.S == vec(Int32.(fixture["inputs_S"]))
    @test prepped.residue_idx == vec(Int32.(fixture["inputs_residue_idx"]))
    @test prepped.chain_idx == vec(Int.(fixture["inputs_chain_idx"]))
    @test maximum(abs.(prepped.X .- fixture["inputs_X"])) <= 1e-6
    @test maximum(abs.(prepped.mask .- fixture["inputs_mask"])) <= 1e-6
    @test maximum(abs.(prepped.bias .- fixture["inputs_bias"])) <= 1e-6

    from_pdb = prep_pdb(
        pdb_path;
        chain = "A",
        ignore_missing = true,
    )
    atom_idx = [1, 2, 3, 5]  # N, CA, C, O
    @test maximum(abs.(from_pdb.batch.all_atom_positions[:, atom_idx, :] .- fixture["inputs_X"])) <= 1e-6
    @test maximum(abs.(from_pdb.batch.all_atom_mask[:, 2] .- fixture["inputs_mask"])) <= 1e-6

    r1 = Int(prepped.pdb.idx.residue[1])
    r2 = Int(prepped.pdb.idx.residue[2])
    fixed_vec = prep_inputs(
        pdb_filename = pdb_path,
        chain = "A",
        ignore_missing = true,
        fix_pos = [1, 2],
    )
    fixed_str = prep_inputs(
        pdb_filename = pdb_path,
        chain = "A",
        ignore_missing = true,
        fix_pos = "A$(r1)-$(r2)",
    )
    @test fixed_vec.fix_pos == fixed_str.fix_pos
    @test maximum(abs.(fixed_vec.bias .- fixed_str.bias)) <= 1e-6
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

@testset "Encoder0 Parity" begin
    fixture_path = joinpath(
        pkgdir(ProteinMPNN),
        "reference",
        "baselines",
        "1O91_chainA_seed0_batch2_temp0p1.npz",
    )
    fixture = load_baseline_npz(fixture_path)

    h_V0 = fixture["enc0_h_V0"]
    h_E0 = fixture["enc0_h_E0"]
    E_idx = Int.(fixture["raw_edge_idx"]) .+ 1
    mask_V = vec(Float32.(fixture["inputs_mask"]))
    mask_attend = fixture["raw_mask_attend"]

    dense = PositionWiseFFParams(
        fixture["enc0_param_dense_in_w"],
        vec(fixture["enc0_param_dense_in_b"]),
        fixture["enc0_param_dense_out_w"],
        vec(fixture["enc0_param_dense_out_b"]),
    )

    params = EncLayerParams(
        fixture["enc0_param_W1_w"],
        vec(fixture["enc0_param_W1_b"]),
        fixture["enc0_param_W2_w"],
        vec(fixture["enc0_param_W2_b"]),
        fixture["enc0_param_W3_w"],
        vec(fixture["enc0_param_W3_b"]),
        fixture["enc0_param_W11_w"],
        vec(fixture["enc0_param_W11_b"]),
        fixture["enc0_param_W12_w"],
        vec(fixture["enc0_param_W12_b"]),
        fixture["enc0_param_W13_w"],
        vec(fixture["enc0_param_W13_b"]),
        vec(fixture["enc0_param_norm1_scale"]),
        vec(fixture["enc0_param_norm1_offset"]),
        vec(fixture["enc0_param_norm2_scale"]),
        vec(fixture["enc0_param_norm2_offset"]),
        vec(fixture["enc0_param_norm3_scale"]),
        vec(fixture["enc0_param_norm3_offset"]),
        dense,
    )

    out = enc_layer_forward(h_V0, h_E0, E_idx, mask_V, mask_attend, params; scale = 30.0)
    @test maximum(abs.(out.h_V .- fixture["enc0_h_V1"])) <= 6e-5
    @test maximum(abs.(out.h_E .- fixture["enc0_h_E1"])) <= 8e-5
end

@testset "Encoder Stack Parity" begin
    fixture_path = joinpath(
        pkgdir(ProteinMPNN),
        "reference",
        "baselines",
        "1O91_chainA_seed0_batch2_temp0p1.npz",
    )
    fixture = load_baseline_npz(fixture_path)

    function layer_params(idx::Int)
        dense = PositionWiseFFParams(
            fixture["enc$(idx)_param_dense_in_w"],
            vec(fixture["enc$(idx)_param_dense_in_b"]),
            fixture["enc$(idx)_param_dense_out_w"],
            vec(fixture["enc$(idx)_param_dense_out_b"]),
        )
        return EncLayerParams(
            fixture["enc$(idx)_param_W1_w"],
            vec(fixture["enc$(idx)_param_W1_b"]),
            fixture["enc$(idx)_param_W2_w"],
            vec(fixture["enc$(idx)_param_W2_b"]),
            fixture["enc$(idx)_param_W3_w"],
            vec(fixture["enc$(idx)_param_W3_b"]),
            fixture["enc$(idx)_param_W11_w"],
            vec(fixture["enc$(idx)_param_W11_b"]),
            fixture["enc$(idx)_param_W12_w"],
            vec(fixture["enc$(idx)_param_W12_b"]),
            fixture["enc$(idx)_param_W13_w"],
            vec(fixture["enc$(idx)_param_W13_b"]),
            vec(fixture["enc$(idx)_param_norm1_scale"]),
            vec(fixture["enc$(idx)_param_norm1_offset"]),
            vec(fixture["enc$(idx)_param_norm2_scale"]),
            vec(fixture["enc$(idx)_param_norm2_offset"]),
            vec(fixture["enc$(idx)_param_norm3_scale"]),
            vec(fixture["enc$(idx)_param_norm3_offset"]),
            dense,
        )
    end

    layers = [layer_params(0), layer_params(1), layer_params(2)]
    h_V0 = fixture["enc0_h_V0"]
    h_E0 = fixture["enc0_h_E0"]
    E_idx = Int.(fixture["raw_edge_idx"]) .+ 1
    mask_V = vec(Float32.(fixture["inputs_mask"]))
    mask_attend = fixture["raw_mask_attend"]

    out = encoder_stack_forward(h_V0, h_E0, E_idx, mask_V, mask_attend, layers; scale = 30.0)
    @test maximum(abs.(out.h_V_states[2] .- fixture["enc0_h_V1"])) <= 6e-5
    @test maximum(abs.(out.h_E_states[2] .- fixture["enc0_h_E1"])) <= 8e-5
    @test maximum(abs.(out.h_V_states[3] .- fixture["enc1_h_V1"])) <= 7e-5
    @test maximum(abs.(out.h_E_states[3] .- fixture["enc1_h_E1"])) <= 1e-4
    @test maximum(abs.(out.h_V_states[4] .- fixture["enc2_h_V1"])) <= 8e-5
    @test maximum(abs.(out.h_E_states[4] .- fixture["enc2_h_E1"])) <= 1.2e-4
end

@testset "Decoder Unconditional Parity" begin
    fixture_path = joinpath(
        pkgdir(ProteinMPNN),
        "reference",
        "baselines",
        "1O91_chainA_seed0_batch2_temp0p1.npz",
    )
    fixture = load_baseline_npz(fixture_path)

    function dec_layer_params(idx::Int)
        dense = PositionWiseFFParams(
            fixture["dec$(idx)_param_dense_in_w"],
            vec(fixture["dec$(idx)_param_dense_in_b"]),
            fixture["dec$(idx)_param_dense_out_w"],
            vec(fixture["dec$(idx)_param_dense_out_b"]),
        )
        return DecLayerParams(
            fixture["dec$(idx)_param_W1_w"],
            vec(fixture["dec$(idx)_param_W1_b"]),
            fixture["dec$(idx)_param_W2_w"],
            vec(fixture["dec$(idx)_param_W2_b"]),
            fixture["dec$(idx)_param_W3_w"],
            vec(fixture["dec$(idx)_param_W3_b"]),
            vec(fixture["dec$(idx)_param_norm1_scale"]),
            vec(fixture["dec$(idx)_param_norm1_offset"]),
            vec(fixture["dec$(idx)_param_norm2_scale"]),
            vec(fixture["dec$(idx)_param_norm2_offset"]),
            dense,
        )
    end

    dec_layers = [dec_layer_params(0), dec_layer_params(1), dec_layer_params(2)]
    h_V_enc = fixture["dec_uncond_h_V_enc"]
    h_E_enc = fixture["dec_uncond_h_E_enc"]
    E_idx = Int.(fixture["raw_edge_idx"]) .+ 1
    mask_V = vec(Float32.(fixture["inputs_mask"]))
    W_out_w = fixture["raw_param_W_out_w"]
    W_out_b = vec(fixture["raw_param_W_out_b"])

    out = unconditional_decoder_forward(h_V_enc, h_E_enc, E_idx, mask_V, dec_layers, W_out_w, W_out_b; scale = 30.0)
    @test maximum(abs.(out.h_EX_encoder .- fixture["dec_uncond_h_EX_encoder"])) <= 6e-5
    @test maximum(abs.(out.h_EXV_encoder .- fixture["dec_uncond_h_EXV_encoder"])) <= 8e-5
    @test maximum(abs.(out.h_V_states[2] .- fixture["dec0_h_V1"])) <= 8e-5
    @test maximum(abs.(out.h_V_states[3] .- fixture["dec1_h_V1"])) <= 1e-4
    @test maximum(abs.(out.h_V_states[4] .- fixture["dec2_h_V1"])) <= 1.2e-4
    @test maximum(abs.(out.logits_internal .- fixture["dec_uncond_logits_internal"])) <= 1.5e-4
end

@testset "End-to-End Score Parity" begin
    fixture_path = joinpath(
        pkgdir(ProteinMPNN),
        "reference",
        "baselines",
        "1O91_chainA_seed0_batch2_temp0p1.npz",
    )
    fixture = load_baseline_npz(fixture_path)
    params = params_from_fixture(fixture)

    X = fixture["inputs_X"]
    mask = vec(Float32.(fixture["inputs_mask"]))
    residue_idx = vec(Int.(fixture["inputs_residue_idx"]))
    chain_idx = vec(Int.(fixture["inputs_chain_idx"]))
    S_native = vec(Int.(fixture["inputs_S"]))
    native_order = fixture["native_decoding_order"]

    cond = score_logits(
        params,
        X,
        mask,
        residue_idx,
        chain_idx;
        S = S_native,
        decoding_order = native_order,
    )
    @test maximum(abs.(cond.logits .- fixture["native_logits"])) <= 2.5e-4

    L = length(mask)
    uncond = score_logits(
        params,
        X,
        mask,
        residue_idx,
        chain_idx;
        S = S_native,
        ar_mask = zeros(Float32, L, L),
    )
    @test maximum(abs.(uncond.logits .- fixture["unconditional_logits"])) <= 2.5e-4
end

@testset "Controlled Sampling Parity" begin
    fixture_path = joinpath(
        pkgdir(ProteinMPNN),
        "reference",
        "baselines",
        "1O91_chainA_seed0_batch2_temp0p1.npz",
    )
    fixture = load_baseline_npz(fixture_path)
    params = params_from_fixture(fixture)

    X = fixture["inputs_X"]
    mask = vec(Float32.(fixture["inputs_mask"]))
    residue_idx = vec(Int.(fixture["inputs_residue_idx"]))
    chain_idx = vec(Int.(fixture["inputs_chain_idx"]))

    order = Int.(fixture["sample_ctrl_order"]) .+ 1
    order_m = ndims(order) == 1 ? reshape(order, :, 1) : order
    bias_internal = fixture["sample_ctrl_bias_internal"]
    gumbel = fixture["sample_ctrl_gumbel"]

    out = sample_with_gumbel(
        params,
        X,
        mask,
        residue_idx,
        chain_idx;
        decoding_order = order,
        temperature = 0.1,
        bias = bias_internal,
        gumbel_noise = gumbel,
    )

    @test maximum(abs.(out.S .- fixture["sample_ctrl_S_internal"])) <= 1e-6
    @test maximum(abs.(out.logits_internal .- fixture["sample_ctrl_logits_internal"])) <= 1.6e-4
    @test maximum(abs.(aa_convert(out.logits_internal; rev = true) .- fixture["sample_ctrl_logits_af"])) <= 1.6e-4
end

@testset "High-Level sample_parallel" begin
    fixture_path = joinpath(
        pkgdir(ProteinMPNN),
        "reference",
        "baselines",
        "1O91_chainA_seed0_batch2_temp0p1.npz",
    )
    fixture = load_baseline_npz(fixture_path)
    params = params_from_fixture(fixture)
    model = ProteinMPNNModel(params, :vanilla, "fixture", "", "", "", "", nothing)

    pdb_path = joinpath(pkgdir(ProteinMPNN), "..", "ColabDesign", "mpnn", "pdb", "1O91.pdb")
    prepared = prep_inputs(model; pdb_filename = pdb_path, chain = "A", ignore_missing = true)
    @test model.prepared_inputs === prepared

    order = Int.(fixture["sample_ctrl_order"]) .+ 1
    order_m = ndims(order) == 1 ? reshape(order, :, 1) : order
    gumbel = Float32.(fixture["sample_ctrl_gumbel"])
    bias_af = aa_convert(Float32.(fixture["sample_ctrl_bias_internal"]); rev = true)

    out = sample_parallel(
        model;
        batch = 1,
        temperature = 0.1,
        decoding_order = order_m,
        gumbel_noise = reshape(gumbel, 1, size(gumbel, 1), size(gumbel, 2), size(gumbel, 3)),
        bias = bias_af,
    )

    @test out.decoding_order[1, :, :] == order_m
    @test maximum(abs.(out.S[1, :, :] .- aa_convert(fixture["sample_ctrl_S_internal"]; rev = true))) <= 1e-6
    @test maximum(abs.(out.logits[1, :, :] .- fixture["sample_ctrl_logits_af"])) <= 1.6e-4
    @test length(out.seq) == 1
    @test out.seq[1] isa String
    @test size(out.score) == (1,)
    @test size(out.seqid) == (1,)
end

@testset "High-Level score/get_logits" begin
    fixture_path = joinpath(
        pkgdir(ProteinMPNN),
        "reference",
        "baselines",
        "1O91_chainA_seed0_batch2_temp0p1.npz",
    )
    fixture = load_baseline_npz(fixture_path)
    params = params_from_fixture(fixture)
    model = ProteinMPNNModel(params, :vanilla, "fixture", "", "", "", "", nothing)

    pdb_path = joinpath(pkgdir(ProteinMPNN), "..", "ColabDesign", "mpnn", "pdb", "1O91.pdb")
    prep_inputs(model; pdb_filename = pdb_path, chain = "A", ignore_missing = true)

    native = score(
        model;
        S = vec(Int.(fixture["inputs_S"])),
        decoding_order = fixture["native_decoding_order"],
    )
    @test maximum(abs.(native.logits .- fixture["native_logits"])) <= 2.5e-4
    @test abs(native.score - Float32(fixture["native_score"])) <= 2e-5
    @test abs(native.seqid - Float32(fixture["native_seqid"])) <= 1e-6

    uncond_logits = get_unconditional_logits(model)
    @test maximum(abs.(uncond_logits .- fixture["unconditional_logits"])) <= 2.5e-4
end
