module ProteinMPNN

using NPZ
using HuggingFaceApi
using JSON3
using SafeTensors
using Random
using LinearAlgebra: mul!
using SpecialFunctions: erf
using Statistics: mean
using Zygote: @ignore_derivatives

export AF_ALPHABET, MPNN_ALPHABET
export one_hot_aa, aa_convert, chain_index_from_lengths, make_bias, load_baseline_npz
export ParsedProtein, PrepPosResult, PreparedPDB, PreparedMPNNInputs
export ResidueTable, residue_table, resolve_positions
export AbstractNumberSelector, PDBNumsSelector, ChainNumsSelector, GlobalNumsSelector
export pdbnums, chainnums, globalnums, redesignable_from_subseq
export DesignSpec, build_bias_matrix, parse_tied_groups, homooligomer_tie_groups
export make_decoding_order, make_design_spec
export JointPreparedInputs, combine_prepared_inputs, sample_parallel_joint
export pdb_to_string, from_pdb_string, prep_pdb, prep_pos, prep_inputs
export DEFAULT_HF_REPO_ID, DEFAULT_HF_REVISION
export weight_filename, hf_weight_path, list_hf_weight_files
export download_hf_file, download_hf_weights, download_hf_weight_bundle
export load_safetensors
export gather_2d_by_neighbors, get_ar_mask, pairwise_distances, edge_index_from_ca
export mask_attend_from_mask, autoregressive_masks
export backbone_atoms_with_cb, rbf_encode, positional_buckets, positional_onehot, raw_edge_features
export linear_lastdim, layernorm_lastdim
export EdgeProjectionParams, project_edge_embeddings, initial_edge_state
export PositionWiseFFParams, EncLayerParams, gelu_exact, gather_nodes_by_edge, cat_neighbors_nodes
export positionwise_ff, enc_layer_forward, encoder_stack_forward
export DecLayerParams, dec_layer_forward, unconditional_decoder_forward
export ProteinMPNNParams, params_from_fixture, embed_tokens, score_logits
export params_from_safetensors_state, params_from_safetensors
export linear_lastdim_zygote, layernorm_lastdim_zygote
export gather_nodes_by_edge_zygote, cat_neighbors_nodes_zygote
export positionwise_ff_zygote, enc_layer_forward_zygote, encoder_stack_forward_zygote
export dec_layer_forward_zygote
export encode_structure, decode_zygote, score_logits_zygote
export ProteinMPNNModel, mk_mpnn_model
export SamplingStepContext
export sample_with_gumbel
export sample_parallel
export score, get_logits, get_unconditional_logits
export to_gpu, to_cpu
export gumbel_noise_gpu, gumbel_argmax_onehot_gpu, jacobi_sample_gpu

include("alphabet.jl")
include("inputs.jl")
include("pdb_prep.jl")
include("design_controls.jl")
include("baseline_io.jl")
include("weights_hf.jl")
include("safetensors_io.jl")
include("graph_utils.jl")
include("features.jl")
include("nn_ops.jl")
include("model_blocks.jl")
include("encoder.jl")
include("decoder.jl")
include("model.jl")
include("model_api.jl")
include("ad_zygote.jl")
include("sampling.jl")
include("joint_design.jl")

# Stub functions for GPU extension (loaded when CUDA is available)
function to_gpu end
function to_cpu end
function gumbel_noise_gpu end
function gumbel_argmax_onehot_gpu end
function jacobi_sample_gpu end

end # module ProteinMPNN
