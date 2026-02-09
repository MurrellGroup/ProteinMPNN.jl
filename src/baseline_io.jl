function load_baseline_npz(path::AbstractString)
    isfile(path) || throw(ArgumentError("baseline file not found: $path"))
    return NPZ.npzread(path)
end
