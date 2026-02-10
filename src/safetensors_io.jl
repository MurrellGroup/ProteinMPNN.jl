function load_safetensors(path::AbstractString)
    isfile(path) || throw(ArgumentError("safetensors file not found: $path"))
    return SafeTensors.load_safetensors(path)
end
