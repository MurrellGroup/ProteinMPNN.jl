#!/usr/bin/env julia

using Statistics
using ProteinMPNN

function _median_ms(values::Vector{Float64})
    isempty(values) && return NaN
    return median(values)
end

function _mean_ms(values::Vector{Float64})
    isempty(values) && return NaN
    return mean(values)
end

function run_benchmarks(; reps::Int = 6, batch::Int = 10, temperature::Float32 = 0.1f0)
    fixture_path = joinpath(pkgdir(ProteinMPNN), "reference", "baselines", "1O91_chainA_seed0_batch2_temp0p1.npz")
    fixture = load_baseline_npz(fixture_path)
    params = params_from_fixture(fixture)
    model = ProteinMPNNModel(params, :vanilla, "fixture", "", "", "", "", nothing)

    pdb_path = joinpath(pkgdir(ProteinMPNN), "..", "ColabDesign", "mpnn", "pdb", "1O91.pdb")

    # Warmup
    prep_inputs(model; pdb_filename = pdb_path, chain = "A", ignore_missing = true)
    sample_parallel(model; batch = batch, temperature = temperature)
    score(model; S = model.prepared_inputs.S)

    tprep = Float64[]
    tsamp = Float64[]
    tscore = Float64[]
    for _ in 1:reps
        t0 = time_ns()
        prep_inputs(model; pdb_filename = pdb_path, chain = "A", ignore_missing = true)
        push!(tprep, (time_ns() - t0) / 1e6)

        t0 = time_ns()
        sample_parallel(model; batch = batch, temperature = temperature)
        push!(tsamp, (time_ns() - t0) / 1e6)

        t0 = time_ns()
        score(model; S = model.prepared_inputs.S)
        push!(tscore, (time_ns() - t0) / 1e6)
    end

    println("prep_inputs_ms median=", _median_ms(tprep), " mean=", _mean_ms(tprep), " all=", tprep)
    println("sample_parallel_ms median=", _median_ms(tsamp), " mean=", _mean_ms(tsamp), " all=", tsamp)
    println("score_ms median=", _median_ms(tscore), " mean=", _mean_ms(tscore), " all=", tscore)
end

function _arg_value(args::Vector{String}, key::String, default::Int)
    for a in args
        startswith(a, key * "=") || continue
        return parse(Int, split(a, "=", limit = 2)[2])
    end
    return default
end

reps = _arg_value(ARGS, "--reps", 6)
batch = _arg_value(ARGS, "--batch", 10)
run_benchmarks(; reps = reps, batch = batch, temperature = 0.1f0)
