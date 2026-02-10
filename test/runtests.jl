using Test
using Random
using Zygote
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
    @test_throws ArgumentError sample_parallel(model; batch = 1, temperature = 0.0)
    @test_throws ArgumentError sample_parallel(model; batch = 1, temperature = NaN)
end

@testset "External AA Selector API" begin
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

    order = Int.(fixture["sample_ctrl_order"]) .+ 1
    order_m = ndims(order) == 1 ? reshape(order, :, 1) : order
    gumbel_zeros = zeros(Float32, 1, size(order_m, 1), size(order_m, 2), 21)

    # Two-argument callback API: (position, logits_af) -> AA choice.
    seen_positions = Int[]
    selector_basic = (pos, logits_af) -> begin
        push!(seen_positions, pos)
        return AF_ALPHABET[argmax(view(logits_af, 1:20))]
    end
    out_default = sample_parallel(
        model;
        inputs = prepared,
        batch = 1,
        temperature = 0.1,
        decoding_order = order_m,
        gumbel_noise = gumbel_zeros,
        rng = MersenneTwister(123),
    )
    out_basic = sample_parallel(
        model;
        inputs = prepared,
        batch = 1,
        temperature = 0.1,
        decoding_order = order_m,
        gumbel_noise = gumbel_zeros,
        aa_selector = selector_basic,
        rng = MersenneTwister(123),
    )
    @test !isempty(seen_positions)
    @test out_basic.seq[1] == out_default.seq[1]
    @test maximum(abs.(out_basic.logits .- out_default.logits)) <= 1f-6

    # Context callback API: (ctx::SamplingStepContext) -> AA choice.
    selector_ctx = ctx -> begin
        @test ctx isa SamplingStepContext
        @test ctx.position == ctx.positions[1]
        @test length(ctx.logits_af) == 21
        @test size(ctx.logits_mpnn_per_position, 2) == 21
        return 'G'
    end
    out_ctx = sample_parallel(
        model;
        inputs = prepared,
        batch = 1,
        temperature = 0.1,
        decoding_order = order_m,
        gumbel_noise = gumbel_zeros,
        aa_selector = selector_ctx,
        rng = MersenneTwister(321),
    )
    gly_col = ProteinMPNN.AF_AA_ORDER['G'] + 1
    @inbounds for i in eachindex(prepared.mask)
        prepared.mask[i] > 0f0 || continue
        @test argmax(view(out_ctx.S, 1, i, 1:20)) == gly_col
    end

    bad_selector = (pos, logits_af) -> 0
    @test_throws ArgumentError sample_parallel(
        model;
        inputs = prepared,
        batch = 1,
        temperature = 0.1,
        decoding_order = order_m,
        gumbel_noise = gumbel_zeros,
        aa_selector = bad_selector,
        rng = MersenneTwister(0),
    )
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

@testset "Design Controls UX" begin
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

    tbl = residue_table(prepared)
    @test length(tbl.chain) == length(prepared.S)
    @test resolve_positions(prepared, "A:1-3"; numbering = :chain) == [1, 2, 3]
    @test resolve_positions(prepared, 1:3; numbering = :chain, default_chain = "A") == [1, 2, 3]
    @test resolve_positions(prepared, globalnums(1, 3)) == [1, 2, 3]
    @test resolve_positions(prepared, chainnums(1, 3; chain = "A")) == [1, 2, 3]
    @test_throws ArgumentError chainnums("100A", "112"; chain = "A")
    r1 = Int(prepared.pdb.idx.residue[1])
    i1 = Char(prepared.pdb.idx.icode[1])
    token1 = i1 == ' ' ? "A$(r1)" : "A$(r1)$(i1)"
    @test resolve_positions(prepared, token1; numbering = :pdb) == [1]
    @test resolve_positions(prepared, pdbnums(string(r1), string(r1); chain = "A")) == [1]

    aa_chars = collect(AF_ALPHABET)
    motif = join(aa_chars[Int(prepared.S[i]) + 1] for i in 1:3)
    sub_pos = redesignable_from_subseq(prepared, [motif])
    @test sub_pos == [1, 2, 3]
    sub_pos_chain = redesignable_from_subseq(prepared, [("A", [motif])])
    @test sub_pos_chain == [1, 2, 3]

    spec = make_design_spec(
        prepared;
        fixed = [1],
        redesign_subseq = [motif],
        tied = [[2, 3]],
        numbering = :global,
        global_bias = fill(0.05f0, 20),
        exclude_aa = "C",
    )
    @test 1 in spec.fixed_positions
    @test length(spec.tied_groups) == 1
    @test sort(spec.tied_groups[1]) == [2, 3]
    c_col = ProteinMPNN.AF_AA_ORDER['C'] + 1
    @test minimum(spec.bias_af[:, c_col]) < -1f5

    order = make_decoding_order(
        prepared;
        fixed_positions = spec.fixed_positions,
        tied_groups = spec.tied_groups,
        rng = MersenneTwister(0),
    )
    @test maximum(order) == length(prepared.S)
    @test size(order, 2) >= 2
    tied_row = findfirst(i -> sort(filter(>(0), vec(order[i, :]))) == [2, 3], axes(order, 1))
    @test tied_row !== nothing

    out = sample_parallel(
        model;
        inputs = prepared,
        batch = 1,
        design = spec,
        temperature = 0.1,
        rng = MersenneTwister(1),
    )
    s = out.S[1, :, :]
    @test argmax(view(s, 1, 1:20)) == Int(prepared.S[1]) + 1
    @test argmax(view(s, 2, 1:20)) == argmax(view(s, 3, 1:20))
end

@testset "Joint Cross-Target Ties" begin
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
    inp1 = prep_inputs(; pdb_filename = pdb_path, chain = "A", ignore_missing = true)
    inp2 = prep_inputs(; pdb_filename = pdb_path, chain = "A", ignore_missing = true)

    out = sample_parallel_joint(
        model;
        inputs = [inp1, inp2],
        labels = ["state1", "state2"],
        tied_groups = [[(1, 1), (2, 1)]],
        batch = 1,
        temperature = 0.1,
        rng = MersenneTwister(2),
    )
    s1 = out.per_target[1].S[1, :, :]
    s2 = out.per_target[2].S[1, :, :]
    @test argmax(view(s1, 1, 1:20)) == argmax(view(s2, 1, 1:20))
end

@testset "Julia Regression (No Python Runtime)" begin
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

    # Case A: deterministic single-sample regression snapshot.
    outA = sample_parallel(model; inputs = prepared, batch = 1, temperature = 0.1, rng = MersenneTwister(2026))
    @test outA.seq[1] == "EKEAFLANLTTANPAVGTPIKFDSVTYNSGNVYDPATGIFTCKTPGLYEFSWNLNVYGGDLTVNLYLNDTALKTSSATNISGTLSSVSGSLTVELKVGDKVYLKIPSASANGLYASANTKSYFSGKLLKAL"
    @test isapprox(outA.score[1], 0.772455f0; atol = 5f-6)
    @test isapprox(outA.seqid[1], 0.41984734f0; atol = 5f-7)
    @test isapprox(sum(abs.(outA.logits[1, :, 1:20])), 2883.0664f0; atol = 5f-3)

    # Case B: rescore should preserve sampled sequence and only introduce tiny numeric changes.
    outB0 = sample_parallel(model; inputs = prepared, batch = 1, temperature = 0.1, rescore = false, rng = MersenneTwister(2027))
    outB1 = sample_parallel(model; inputs = prepared, batch = 1, temperature = 0.1, rescore = true, rng = MersenneTwister(2027))
    @test outB0.seq[1] == outB1.seq[1]
    @test abs(outB0.score[1] - outB1.score[1]) <= 1f-6
    @test maximum(abs.(outB0.logits .- outB1.logits)) <= 1f-5

    # Case C: scoring via sequence string and one-hot tensor should be equivalent.
    sc_seq = score(model; inputs = prepared, seq = outA.seq[1], rng = MersenneTwister(11))
    sc_S = score(model; inputs = prepared, S = outA.S[1, :, :], rng = MersenneTwister(11))
    @test abs(sc_seq.score - sc_S.score) <= 1f-7
    @test abs(sc_seq.seqid - sc_S.seqid) <= 1f-7
    @test maximum(abs.(sc_seq.logits .- sc_S.logits)) <= 1f-7

    # Case D: equivalent controls via kwargs vs prebuilt DesignSpec should match exactly.
    ctrl = (; fixed = chainnums(1, 3; chain = "A"), tied = [[10, 20]], numbering = :chain, exclude_aa = "C")
    outD1 = sample_parallel(model; inputs = prepared, batch = 1, temperature = 0.1, rng = MersenneTwister(99), ctrl...)
    spec = make_design_spec(prepared; ctrl...)
    outD2 = sample_parallel(model; inputs = prepared, batch = 1, temperature = 0.1, rng = MersenneTwister(99), design = spec)
    @test outD1.seq[1] == outD2.seq[1]
    @test abs(outD1.score[1] - outD2.score[1]) <= 1f-7
    @test maximum(abs.(outD1.logits .- outD2.logits)) <= 1f-7

    # Case E: joint API with a single target should agree with standard sampling.
    outE1 = sample_parallel(model; inputs = prepared, batch = 1, temperature = 0.1, rng = MersenneTwister(313))
    outE2 = sample_parallel_joint(model; inputs = [prepared], labels = ["x"], batch = 1, temperature = 0.1, rng = MersenneTwister(313))
    @test outE1.seq[1] == outE2.per_target[1].seq[1]
    @test abs(outE1.score[1] - outE2.per_target[1].score[1]) <= 1f-7
    @test maximum(abs.(outE1.logits .- outE2.per_target[1].logits)) <= 1f-7
end

@testset "Zygote Forward Parity vs Fast Path" begin
    fixture_path = joinpath(
        pkgdir(ProteinMPNN),
        "reference",
        "baselines",
        "1O91_chainA_seed0_batch2_temp0p1.npz",
    )
    fixture = load_baseline_npz(fixture_path)

    mask_V = vec(Float32.(fixture["inputs_mask"]))
    mask_attend = Float32.(fixture["raw_mask_attend"])
    E_idx = Int.(fixture["raw_edge_idx"]) .+ 1

    enc_dense = PositionWiseFFParams(
        Float32.(fixture["enc0_param_dense_in_w"]),
        Float32.(vec(fixture["enc0_param_dense_in_b"])),
        Float32.(fixture["enc0_param_dense_out_w"]),
        Float32.(vec(fixture["enc0_param_dense_out_b"])),
    )
    enc_params = EncLayerParams(
        Float32.(fixture["enc0_param_W1_w"]),
        Float32.(vec(fixture["enc0_param_W1_b"])),
        Float32.(fixture["enc0_param_W2_w"]),
        Float32.(vec(fixture["enc0_param_W2_b"])),
        Float32.(fixture["enc0_param_W3_w"]),
        Float32.(vec(fixture["enc0_param_W3_b"])),
        Float32.(fixture["enc0_param_W11_w"]),
        Float32.(vec(fixture["enc0_param_W11_b"])),
        Float32.(fixture["enc0_param_W12_w"]),
        Float32.(vec(fixture["enc0_param_W12_b"])),
        Float32.(fixture["enc0_param_W13_w"]),
        Float32.(vec(fixture["enc0_param_W13_b"])),
        Float32.(vec(fixture["enc0_param_norm1_scale"])),
        Float32.(vec(fixture["enc0_param_norm1_offset"])),
        Float32.(vec(fixture["enc0_param_norm2_scale"])),
        Float32.(vec(fixture["enc0_param_norm2_offset"])),
        Float32.(vec(fixture["enc0_param_norm3_scale"])),
        Float32.(vec(fixture["enc0_param_norm3_offset"])),
        enc_dense,
    )
    enc_fast = enc_layer_forward(
        Float32.(fixture["enc0_h_V0"]),
        Float32.(fixture["enc0_h_E0"]),
        E_idx,
        mask_V,
        mask_attend,
        enc_params;
        scale = 30.0f0,
    )
    enc_ad = enc_layer_forward_zygote(
        Float32.(fixture["enc0_h_V0"]),
        Float32.(fixture["enc0_h_E0"]),
        E_idx,
        mask_V,
        mask_attend,
        enc_params;
        scale = 30.0f0,
    )
    @test maximum(abs.(enc_fast.h_V .- enc_ad.h_V)) <= 2e-6
    @test maximum(abs.(enc_fast.h_E .- enc_ad.h_E)) <= 3e-6

    dec_dense = PositionWiseFFParams(
        Float32.(fixture["dec0_param_dense_in_w"]),
        Float32.(vec(fixture["dec0_param_dense_in_b"])),
        Float32.(fixture["dec0_param_dense_out_w"]),
        Float32.(vec(fixture["dec0_param_dense_out_b"])),
    )
    dec_params = DecLayerParams(
        Float32.(fixture["dec0_param_W1_w"]),
        Float32.(vec(fixture["dec0_param_W1_b"])),
        Float32.(fixture["dec0_param_W2_w"]),
        Float32.(vec(fixture["dec0_param_W2_b"])),
        Float32.(fixture["dec0_param_W3_w"]),
        Float32.(vec(fixture["dec0_param_W3_b"])),
        Float32.(vec(fixture["dec0_param_norm1_scale"])),
        Float32.(vec(fixture["dec0_param_norm1_offset"])),
        Float32.(vec(fixture["dec0_param_norm2_scale"])),
        Float32.(vec(fixture["dec0_param_norm2_offset"])),
        dec_dense,
    )
    dec_fast = dec_layer_forward(
        Float32.(fixture["dec0_h_V0"]),
        Float32.(fixture["dec_uncond_h_EXV_encoder"]),
        mask_V,
        dec_params;
        scale = 30.0f0,
    )
    dec_ad = dec_layer_forward_zygote(
        Float32.(fixture["dec0_h_V0"]),
        Float32.(fixture["dec_uncond_h_EXV_encoder"]),
        mask_V,
        dec_params;
        scale = 30.0f0,
    )
    @test maximum(abs.(dec_fast .- dec_ad)) <= 2e-6

    Random.seed!(123)
    max_enc_h_V = 0f0
    max_enc_h_E = 0f0
    max_dec_h_V = 0f0
    for _ in 1:5
        L = rand(12:40)
        K = rand(4:min(12, L))
        D = 128
        h_V = randn(Float32, L, D)
        h_E = randn(Float32, L, K, D)
        E_idx_rand = rand(1:L, L, K)
        mask_V_rand = Float32.(rand(Float32, L) .> 0.1f0)
        mask_attend_rand = Float32.(rand(Float32, L, K) .> 0.2f0)

        enc_dense_rand = PositionWiseFFParams(
            randn(Float32, D, 4D),
            randn(Float32, 4D),
            randn(Float32, 4D, D),
            randn(Float32, D),
        )
        enc_rand = EncLayerParams(
            randn(Float32, 3D, D),
            randn(Float32, D),
            randn(Float32, D, D),
            randn(Float32, D),
            randn(Float32, D, D),
            randn(Float32, D),
            randn(Float32, 3D, D),
            randn(Float32, D),
            randn(Float32, D, D),
            randn(Float32, D),
            randn(Float32, D, D),
            randn(Float32, D),
            randn(Float32, D),
            randn(Float32, D),
            randn(Float32, D),
            randn(Float32, D),
            randn(Float32, D),
            randn(Float32, D),
            enc_dense_rand,
        )
        enc_fast_rand = enc_layer_forward(
            h_V,
            h_E,
            E_idx_rand,
            mask_V_rand,
            mask_attend_rand,
            enc_rand;
            scale = 30.0f0,
        )
        enc_ad_rand = enc_layer_forward_zygote(
            h_V,
            h_E,
            E_idx_rand,
            mask_V_rand,
            mask_attend_rand,
            enc_rand;
            scale = 30.0f0,
        )
        max_enc_h_V = max(max_enc_h_V, maximum(abs.(enc_fast_rand.h_V .- enc_ad_rand.h_V)))
        max_enc_h_E = max(max_enc_h_E, maximum(abs.(enc_fast_rand.h_E .- enc_ad_rand.h_E)))

        dec_dense_rand = PositionWiseFFParams(
            randn(Float32, D, 4D),
            randn(Float32, 4D),
            randn(Float32, 4D, D),
            randn(Float32, D),
        )
        dec_rand = DecLayerParams(
            randn(Float32, 2D, D),
            randn(Float32, D),
            randn(Float32, D, D),
            randn(Float32, D),
            randn(Float32, D, D),
            randn(Float32, D),
            randn(Float32, D),
            randn(Float32, D),
            randn(Float32, D),
            randn(Float32, D),
            dec_dense_rand,
        )
        h_V_dec = randn(Float32, L, D)
        h_E_dec = randn(Float32, L, K, D)
        dec_fast_rand = dec_layer_forward(h_V_dec, h_E_dec, mask_V_rand, dec_rand; scale = 30.0f0)
        dec_ad_rand = dec_layer_forward_zygote(h_V_dec, h_E_dec, mask_V_rand, dec_rand; scale = 30.0f0)
        max_dec_h_V = max(max_dec_h_V, maximum(abs.(dec_fast_rand .- dec_ad_rand)))
    end
    @test max_enc_h_V <= 3e-6
    @test max_enc_h_E <= 6e-6
    @test max_dec_h_V <= 3e-6
end

@testset "Zygote CUDA Smoke (Optional)" begin
    cuda_pkg = Base.find_package("CUDA")
    if cuda_pkg === nothing
        @test true
    else
        @eval import CUDA
        if !CUDA.functional()
            @test true
        else
            CUDA.allowscalar(false)
            try
                Random.seed!(7)
                L, K, D = 12, 6, 32
                h_V = CUDA.cu(randn(Float32, L, D))
                h_E = CUDA.cu(randn(Float32, L, K, D))
                E_idx = CUDA.cu(Int32.(rand(1:L, L, K)))
                mask_V = CUDA.cu(Float32.(rand(Float32, L) .> 0.1f0))
                mask_attend = CUDA.cu(Float32.(rand(Float32, L, K) .> 0.2f0))

                enc_dense = PositionWiseFFParams(
                    CUDA.cu(randn(Float32, D, 4D)),
                    CUDA.cu(randn(Float32, 4D)),
                    CUDA.cu(randn(Float32, 4D, D)),
                    CUDA.cu(randn(Float32, D)),
                )
                enc_params = EncLayerParams(
                    CUDA.cu(randn(Float32, 3D, D)),
                    CUDA.cu(randn(Float32, D)),
                    CUDA.cu(randn(Float32, D, D)),
                    CUDA.cu(randn(Float32, D)),
                    CUDA.cu(randn(Float32, D, D)),
                    CUDA.cu(randn(Float32, D)),
                    CUDA.cu(randn(Float32, 3D, D)),
                    CUDA.cu(randn(Float32, D)),
                    CUDA.cu(randn(Float32, D, D)),
                    CUDA.cu(randn(Float32, D)),
                    CUDA.cu(randn(Float32, D, D)),
                    CUDA.cu(randn(Float32, D)),
                    CUDA.cu(randn(Float32, D)),
                    CUDA.cu(randn(Float32, D)),
                    CUDA.cu(randn(Float32, D)),
                    CUDA.cu(randn(Float32, D)),
                    CUDA.cu(randn(Float32, D)),
                    CUDA.cu(randn(Float32, D)),
                    enc_dense,
                )
                enc_out = enc_layer_forward_zygote(h_V, h_E, E_idx, mask_V, mask_attend, enc_params; scale = 30.0f0)
                @test size(enc_out.h_V) == (L, D)
                @test size(enc_out.h_E) == (L, K, D)

                h_E_dec = CUDA.cu(randn(Float32, L, K, D))
                dec_dense = PositionWiseFFParams(
                    CUDA.cu(randn(Float32, D, 4D)),
                    CUDA.cu(randn(Float32, 4D)),
                    CUDA.cu(randn(Float32, 4D, D)),
                    CUDA.cu(randn(Float32, D)),
                )
                dec_params = DecLayerParams(
                    CUDA.cu(randn(Float32, 2D, D)),
                    CUDA.cu(randn(Float32, D)),
                    CUDA.cu(randn(Float32, D, D)),
                    CUDA.cu(randn(Float32, D)),
                    CUDA.cu(randn(Float32, D, D)),
                    CUDA.cu(randn(Float32, D)),
                    CUDA.cu(randn(Float32, D)),
                    CUDA.cu(randn(Float32, D)),
                    CUDA.cu(randn(Float32, D)),
                    CUDA.cu(randn(Float32, D)),
                    dec_dense,
                )
                dec_out = dec_layer_forward_zygote(h_V, h_E_dec, mask_V, dec_params; scale = 30.0f0)
                @test size(dec_out) == (L, D)

                loss_dec_W1(W1) = sum(dec_layer_forward_zygote(
                    h_V,
                    h_E_dec,
                    mask_V,
                    DecLayerParams(
                        W1,
                        dec_params.W1_b,
                        dec_params.W2_w,
                        dec_params.W2_b,
                        dec_params.W3_w,
                        dec_params.W3_b,
                        dec_params.norm1_scale,
                        dec_params.norm1_offset,
                        dec_params.norm2_scale,
                        dec_params.norm2_offset,
                        dec_params.dense,
                    );
                    scale = 30.0f0,
                ))
                grad_W1 = Zygote.gradient(loss_dec_W1, dec_params.W1_w)[1]
                @test size(grad_W1) == size(dec_params.W1_w)
            finally
                CUDA.allowscalar(true)
            end
        end
    end
end

@testset "Zygote Backward Parity (JAX Reference)" begin
    fixture_path = joinpath(
        pkgdir(ProteinMPNN),
        "reference",
        "baselines",
        "1O91_chainA_seed0_batch2_temp0p1.npz",
    )
    grad_path = joinpath(
        pkgdir(ProteinMPNN),
        "reference",
        "baselines",
        "1O91_chainA_gradients_jax.npz",
    )
    fixture = load_baseline_npz(fixture_path)
    grad_ref = load_baseline_npz(grad_path)
    max_abs_err(x, y) = maximum(abs.(x .- y))
    rel_scale(y) = maximum(abs.(y))

    mask_V = vec(Float32.(fixture["inputs_mask"]))

    dec_dense = PositionWiseFFParams(
        Float32.(fixture["dec0_param_dense_in_w"]),
        Float32.(vec(fixture["dec0_param_dense_in_b"])),
        Float32.(fixture["dec0_param_dense_out_w"]),
        Float32.(vec(fixture["dec0_param_dense_out_b"])),
    )
    dec_base = DecLayerParams(
        Float32.(fixture["dec0_param_W1_w"]),
        Float32.(vec(fixture["dec0_param_W1_b"])),
        Float32.(fixture["dec0_param_W2_w"]),
        Float32.(vec(fixture["dec0_param_W2_b"])),
        Float32.(fixture["dec0_param_W3_w"]),
        Float32.(vec(fixture["dec0_param_W3_b"])),
        Float32.(vec(fixture["dec0_param_norm1_scale"])),
        Float32.(vec(fixture["dec0_param_norm1_offset"])),
        Float32.(vec(fixture["dec0_param_norm2_scale"])),
        Float32.(vec(fixture["dec0_param_norm2_offset"])),
        dec_dense,
    )
    h_V_dec = Float32.(fixture["dec0_h_V0"])
    h_E_dec = Float32.(fixture["dec_uncond_h_EXV_encoder"])

    loss_dec_W1(W1) = sum(dec_layer_forward_zygote(
        h_V_dec,
        h_E_dec,
        mask_V,
        DecLayerParams(
            W1,
            dec_base.W1_b,
            dec_base.W2_w,
            dec_base.W2_b,
            dec_base.W3_w,
            dec_base.W3_b,
            dec_base.norm1_scale,
            dec_base.norm1_offset,
            dec_base.norm2_scale,
            dec_base.norm2_offset,
            dec_base.dense,
        );
        scale = 30.0f0,
    ))
    grad_dec_W1 = Zygote.gradient(loss_dec_W1, dec_base.W1_w)[1]
    grad_dec_W1_ref = Float32.(grad_ref["grad_dec0_W1_w"])
    @test max_abs_err(grad_dec_W1, grad_dec_W1_ref) <= 4e-4 + 1e-5 * rel_scale(grad_dec_W1_ref)

    loss_dec_dense_out(Wdense) = sum(dec_layer_forward_zygote(
        h_V_dec,
        h_E_dec,
        mask_V,
        DecLayerParams(
            dec_base.W1_w,
            dec_base.W1_b,
            dec_base.W2_w,
            dec_base.W2_b,
            dec_base.W3_w,
            dec_base.W3_b,
            dec_base.norm1_scale,
            dec_base.norm1_offset,
            dec_base.norm2_scale,
            dec_base.norm2_offset,
            PositionWiseFFParams(
                dec_base.dense.W_in_w,
                dec_base.dense.W_in_b,
                Wdense,
                dec_base.dense.W_out_b,
            ),
        );
        scale = 30.0f0,
    ))
    grad_dec_dense_out = Zygote.gradient(loss_dec_dense_out, dec_base.dense.W_out_w)[1]
    grad_dec_dense_out_ref = Float32.(grad_ref["grad_dec0_dense_out_w"])
    @test max_abs_err(grad_dec_dense_out, grad_dec_dense_out_ref) <= 1e-4 + 1e-5 * rel_scale(grad_dec_dense_out_ref)

    enc_dense = PositionWiseFFParams(
        Float32.(fixture["enc0_param_dense_in_w"]),
        Float32.(vec(fixture["enc0_param_dense_in_b"])),
        Float32.(fixture["enc0_param_dense_out_w"]),
        Float32.(vec(fixture["enc0_param_dense_out_b"])),
    )
    enc_base = EncLayerParams(
        Float32.(fixture["enc0_param_W1_w"]),
        Float32.(vec(fixture["enc0_param_W1_b"])),
        Float32.(fixture["enc0_param_W2_w"]),
        Float32.(vec(fixture["enc0_param_W2_b"])),
        Float32.(fixture["enc0_param_W3_w"]),
        Float32.(vec(fixture["enc0_param_W3_b"])),
        Float32.(fixture["enc0_param_W11_w"]),
        Float32.(vec(fixture["enc0_param_W11_b"])),
        Float32.(fixture["enc0_param_W12_w"]),
        Float32.(vec(fixture["enc0_param_W12_b"])),
        Float32.(fixture["enc0_param_W13_w"]),
        Float32.(vec(fixture["enc0_param_W13_b"])),
        Float32.(vec(fixture["enc0_param_norm1_scale"])),
        Float32.(vec(fixture["enc0_param_norm1_offset"])),
        Float32.(vec(fixture["enc0_param_norm2_scale"])),
        Float32.(vec(fixture["enc0_param_norm2_offset"])),
        Float32.(vec(fixture["enc0_param_norm3_scale"])),
        Float32.(vec(fixture["enc0_param_norm3_offset"])),
        enc_dense,
    )
    h_V_enc = Float32.(fixture["enc0_h_V0"])
    h_E_enc = Float32.(fixture["enc0_h_E0"])
    E_idx = Int.(fixture["raw_edge_idx"]) .+ 1
    mask_attend = Float32.(fixture["raw_mask_attend"])

    loss_enc_W1(W1) = begin
        p = EncLayerParams(
            W1,
            enc_base.W1_b,
            enc_base.W2_w,
            enc_base.W2_b,
            enc_base.W3_w,
            enc_base.W3_b,
            enc_base.W11_w,
            enc_base.W11_b,
            enc_base.W12_w,
            enc_base.W12_b,
            enc_base.W13_w,
            enc_base.W13_b,
            enc_base.norm1_scale,
            enc_base.norm1_offset,
            enc_base.norm2_scale,
            enc_base.norm2_offset,
            enc_base.norm3_scale,
            enc_base.norm3_offset,
            enc_base.dense,
        )
        out = enc_layer_forward_zygote(h_V_enc, h_E_enc, E_idx, mask_V, mask_attend, p; scale = 30.0f0)
        return sum(out.h_V) + sum(out.h_E)
    end
    grad_enc_W1 = Zygote.gradient(loss_enc_W1, enc_base.W1_w)[1]
    grad_enc_W1_ref = Float32.(grad_ref["grad_enc0_W1_w"])
    @test max_abs_err(grad_enc_W1, grad_enc_W1_ref) <= 1e-2 + 2e-5 * rel_scale(grad_enc_W1_ref)

    loss_enc_W13(W13) = begin
        p = EncLayerParams(
            enc_base.W1_w,
            enc_base.W1_b,
            enc_base.W2_w,
            enc_base.W2_b,
            enc_base.W3_w,
            enc_base.W3_b,
            enc_base.W11_w,
            enc_base.W11_b,
            enc_base.W12_w,
            enc_base.W12_b,
            W13,
            enc_base.W13_b,
            enc_base.norm1_scale,
            enc_base.norm1_offset,
            enc_base.norm2_scale,
            enc_base.norm2_offset,
            enc_base.norm3_scale,
            enc_base.norm3_offset,
            enc_base.dense,
        )
        out = enc_layer_forward_zygote(h_V_enc, h_E_enc, E_idx, mask_V, mask_attend, p; scale = 30.0f0)
        return sum(out.h_V) + sum(out.h_E)
    end
    grad_enc_W13 = Zygote.gradient(loss_enc_W13, enc_base.W13_w)[1]
    grad_enc_W13_ref = Float32.(grad_ref["grad_enc0_W13_w"])
    @test max_abs_err(grad_enc_W13, grad_enc_W13_ref) <= 1e-2 + 2e-5 * rel_scale(grad_enc_W13_ref)
end
