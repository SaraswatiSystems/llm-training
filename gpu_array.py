"""
GpuArray — Float32 tensor living on GPU device memory.

Wraps a CUDA device pointer with shape/size metadata.
All GPU memory is allocated once and reused, eliminating
per-operation cudaMalloc/cudaFree overhead.

Usage:
    from gpu_array import GpuArray, gpu

    # Create from numpy
    a = GpuArray.from_numpy(np_array)

    # GPU operations (data stays on GPU)
    c = gpu.matmul(a, b)
    c = gpu.gelu(a)
    c = gpu.add(a, b)

    # Get result back to CPU
    result = c.to_numpy()
"""

import ctypes
import os
import array as _array_mod
import numpy as np

# Load CUDA shared library
_c_float_p = ctypes.POINTER(ctypes.c_float)
_c_int_p = ctypes.POINTER(ctypes.c_int)
_c_void_p = ctypes.c_void_p

_so_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cuda", "tensor_ops_cuda.so")
_lib = ctypes.CDLL(_so_path)

# --- Memory management bindings ---
_lib.cuda_malloc.restype = _c_void_p
_lib.cuda_malloc.argtypes = [ctypes.c_size_t]
_lib.cuda_free.restype = None
_lib.cuda_free.argtypes = [_c_void_p]
_lib.cuda_memcpy_h2d.restype = None
_lib.cuda_memcpy_h2d.argtypes = [_c_void_p, _c_void_p, ctypes.c_size_t]
_lib.cuda_memcpy_d2h.restype = None
_lib.cuda_memcpy_d2h.argtypes = [_c_void_p, _c_void_p, ctypes.c_size_t]
_lib.cuda_memcpy_d2d.restype = None
_lib.cuda_memcpy_d2d.argtypes = [_c_void_p, _c_void_p, ctypes.c_size_t]
_lib.cuda_memset_dev.restype = None
_lib.cuda_memset_dev.argtypes = [_c_void_p, ctypes.c_int, ctypes.c_size_t]
_lib.cuda_sync.restype = None
_lib.cuda_sync.argtypes = []
_lib.cuda_create_stream.restype = None
_lib.cuda_create_stream.argtypes = []
_lib.cuda_get_stream.restype = ctypes.c_void_p
_lib.cuda_get_stream.argtypes = []
_lib.cuda_create_stream2.restype = None
_lib.cuda_create_stream2.argtypes = []
_lib.cuda_stream2_sync.restype = None
_lib.cuda_stream2_sync.argtypes = []
_lib.cuda_record_event.restype = None
_lib.cuda_record_event.argtypes = []
_lib.cuda_stream2_wait_event.restype = None
_lib.cuda_stream2_wait_event.argtypes = []
_lib.cuda_create_pipe_events.restype = None
_lib.cuda_create_pipe_events.argtypes = [ctypes.c_int]
_lib.cuda_init_pipe_events.restype = None
_lib.cuda_init_pipe_events.argtypes = []
_lib.cuda_record_event_stream2.restype = None
_lib.cuda_record_event_stream2.argtypes = [ctypes.c_int]
_lib.cuda_stream1_wait_pipe_event.restype = None
_lib.cuda_stream1_wait_pipe_event.argtypes = [ctypes.c_int]
_lib.cuda_graph_begin_capture.restype = None
_lib.cuda_graph_begin_capture.argtypes = []
_lib.cuda_graph_end_capture.restype = None
_lib.cuda_graph_end_capture.argtypes = []
_lib.cuda_graph_launch.restype = None
_lib.cuda_graph_launch.argtypes = []
_lib.cuda_graph_destroy.restype = None
_lib.cuda_graph_destroy.argtypes = []
_lib.cuda_graph_is_captured.restype = ctypes.c_int
_lib.cuda_graph_is_captured.argtypes = []
_lib.cuda_host_alloc.restype = _c_void_p
_lib.cuda_host_alloc.argtypes = [ctypes.c_size_t]
_lib.cuda_host_free.restype = None
_lib.cuda_host_free.argtypes = [_c_void_p]

# --- Device-pointer operation bindings ---
# Element-wise
_lib.cuda_add_dev.restype = None
_lib.cuda_add_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p, ctypes.c_int]
_lib.cuda_add_inplace_dev.restype = None
_lib.cuda_add_inplace_dev.argtypes = [_c_void_p, _c_void_p, ctypes.c_int]
_lib.cuda_add_bias_dev.restype = None
_lib.cuda_add_bias_dev.argtypes = [_c_void_p, _c_void_p, ctypes.c_int, ctypes.c_int]
_lib.cuda_mul_dev.restype = None
_lib.cuda_mul_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p, ctypes.c_int]
_lib.cuda_scale_dev.restype = None
_lib.cuda_scale_dev.argtypes = [_c_void_p, ctypes.c_float, ctypes.c_int]
_lib.cuda_sub_dev.restype = None
_lib.cuda_sub_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p, ctypes.c_int]

# Activations
_lib.cuda_gelu_dev.restype = None
_lib.cuda_gelu_dev.argtypes = [_c_void_p, _c_void_p, ctypes.c_int]
_lib.cuda_gelu_backward_dev.restype = None
_lib.cuda_gelu_backward_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p, ctypes.c_int]
_lib.cuda_softmax_dev.restype = None
_lib.cuda_softmax_dev.argtypes = [_c_void_p, _c_void_p, ctypes.c_int, ctypes.c_int]
_lib.cuda_sigmoid_dev.restype = None
_lib.cuda_sigmoid_dev.argtypes = [_c_void_p, _c_void_p, ctypes.c_int]

# Layer norm
_lib.cuda_layer_norm_forward_dev.restype = None
_lib.cuda_layer_norm_forward_dev.argtypes = [
    _c_void_p, _c_void_p, _c_void_p, _c_void_p,
    _c_void_p, _c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_float]
_lib.cuda_layer_norm_backward_dev.restype = None
_lib.cuda_layer_norm_backward_dev.argtypes = [
    _c_void_p, _c_void_p, _c_void_p, _c_void_p, _c_void_p,
    _c_void_p, _c_void_p, _c_void_p,
    ctypes.c_int, ctypes.c_int]

_lib.cuda_layer_norm_backward_residual_dev.restype = None
_lib.cuda_layer_norm_backward_residual_dev.argtypes = [
    _c_void_p, _c_void_p, _c_void_p, _c_void_p, _c_void_p,
    _c_void_p, _c_void_p, _c_void_p, _c_void_p,
    ctypes.c_int, ctypes.c_int]

# Cross entropy
_lib.cuda_cross_entropy_forward_dev.restype = ctypes.c_float
_lib.cuda_cross_entropy_forward_dev.argtypes = [
    _c_void_p, _c_void_p, _c_void_p, _c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int]  # N, V, n_valid

# Async cross entropy (no D2H sync — loss stays on GPU, read later)
_lib.cuda_cross_entropy_forward_dev_async.restype = None
_lib.cuda_cross_entropy_forward_dev_async.argtypes = [
    _c_void_p, _c_void_p, _c_void_p, _c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int]  # N, V, n_valid
_lib.cuda_read_last_loss.restype = ctypes.c_float
_lib.cuda_read_last_loss.argtypes = []

# Matmul
_lib.cuda_matmul_2d_dev.restype = None
_lib.cuda_matmul_2d_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                     ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.cuda_matmul_2d_nt_dev.restype = None
_lib.cuda_matmul_2d_nt_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                        ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.cuda_matmul_2d_tn_dev.restype = None
_lib.cuda_matmul_2d_tn_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                        ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.cuda_matmul_2d_tn_acc_dev.restype = None
_lib.cuda_matmul_2d_tn_acc_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                            ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.cuda_matmul_batched_dev.restype = None
_lib.cuda_matmul_batched_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                          ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.cuda_matmul_batched_nt_dev.restype = None
_lib.cuda_matmul_batched_nt_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                             ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.cuda_matmul_batched_tn_dev.restype = None
_lib.cuda_matmul_batched_tn_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                             ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
# Scaled batched matmuls (fuses matmul + scale into one cuBLAS call)
_lib.cuda_matmul_batched_nt_scaled_dev.restype = None
_lib.cuda_matmul_batched_nt_scaled_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                                     ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                                     ctypes.c_float]
_lib.cuda_matmul_batched_scaled_dev.restype = None
_lib.cuda_matmul_batched_scaled_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                                  ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                                  ctypes.c_float]
_lib.cuda_matmul_batched_tn_scaled_dev.restype = None
_lib.cuda_matmul_batched_tn_scaled_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                                     ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                                     ctypes.c_float]

# Embedding
_lib.cuda_embedding_gather_dev.restype = None
_lib.cuda_embedding_gather_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                            ctypes.c_int, ctypes.c_int]
_lib.cuda_embedding_scatter_add_dev.restype = None
_lib.cuda_embedding_scatter_add_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                                 ctypes.c_int, ctypes.c_int]
_lib.cuda_pos_embedding_add_dev.restype = None
_lib.cuda_pos_embedding_add_dev.argtypes = [_c_void_p, _c_void_p,
                                             ctypes.c_int, ctypes.c_int, ctypes.c_int]

# Masking
_lib.cuda_masked_fill_dev.restype = None
_lib.cuda_masked_fill_dev.argtypes = [_c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float]
# Fused causal mask + softmax
_lib.cuda_causal_softmax_dev.restype = None
_lib.cuda_causal_softmax_dev.argtypes = [_c_void_p, _c_void_p, ctypes.c_int, ctypes.c_int]

# Dropout
_lib.cuda_dropout_forward_dev.restype = None
_lib.cuda_dropout_forward_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                           ctypes.c_float, ctypes.c_ulonglong, ctypes.c_int]

# Reductions
_lib.cuda_sum_squares_dev.restype = ctypes.c_float
_lib.cuda_sum_squares_dev.argtypes = [_c_void_p, ctypes.c_int]
_lib.cuda_sum_axis01_dev.restype = None
_lib.cuda_sum_axis01_dev.argtypes = [_c_void_p, _c_void_p, ctypes.c_int, ctypes.c_int]
_lib.cuda_softmax_backward_dev.restype = None
_lib.cuda_softmax_backward_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                            ctypes.c_int, ctypes.c_int]

# AdamW
_lib.cuda_adamw_update_dev.restype = None
_lib.cuda_adamw_update_dev.argtypes = [
    _c_void_p, _c_void_p, _c_void_p, _c_void_p,
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int]

# Fused residual add + layer norm forward
_lib.cuda_fused_residual_layernorm_dev.restype = None
_lib.cuda_fused_residual_layernorm_dev.argtypes = [
    _c_void_p, _c_void_p,  # x, residual
    _c_void_p, _c_void_p,  # gamma, beta
    _c_void_p, _c_void_p,  # out, residual_out
    _c_void_p, _c_void_p,  # mean, rstd
    ctypes.c_int, ctypes.c_int, ctypes.c_float]  # outer, D, eps

# Sum over batch: (B, S, D) → accumulate into (S, D)
_lib.cuda_sum_over_batch_acc_dev.restype = None
_lib.cuda_sum_over_batch_acc_dev.argtypes = [_c_void_p, _c_void_p,
                                              ctypes.c_int, ctypes.c_int, ctypes.c_int]

# Gradient pre-scale used by the three cuda_fused_adamw_step* calls (1.0 = off)
_lib.cuda_set_grad_prescale.restype = None
_lib.cuda_set_grad_prescale.argtypes = [ctypes.c_float]
_lib.cuda_get_grad_prescale.restype = ctypes.c_float
_lib.cuda_get_grad_prescale.argtypes = []

# Fused multi-tensor AdamW (clip + update + zero_grad + optional FP16 cast in 2 kernels)
_lib.cuda_fused_adamw_step.restype = ctypes.c_float
_lib.cuda_fused_adamw_step.argtypes = [
    _c_void_p, _c_void_p, _c_void_p, _c_void_p,  # param_ptrs, grad_ptrs, m_ptrs, v_ptrs
    _c_void_p, ctypes.c_int, ctypes.c_int,         # offsets, n_params, total_elems
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,  # lr, beta1, beta2, eps
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,  # wd, bc1, bc2, max_norm
    _c_void_p, ctypes.c_int]  # fp16_ptrs, has_fp16

# Async fused AdamW: queues kernels, no D2H sync (returns immediately)
_lib.cuda_fused_adamw_step_async.restype = None
_lib.cuda_fused_adamw_step_async.argtypes = [
    _c_void_p, _c_void_p, _c_void_p, _c_void_p,  # param_ptrs, grad_ptrs, m_ptrs, v_ptrs
    _c_void_p, ctypes.c_int, ctypes.c_int,         # offsets, n_params, total_elems
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,  # lr, beta1, beta2, eps
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,  # wd, bc1, bc2, max_norm
    _c_void_p, ctypes.c_int]  # fp16_ptrs, has_fp16

# Read deferred grad norm (after stream sync)
_lib.cuda_read_last_grad_norm.restype = ctypes.c_float
_lib.cuda_read_last_grad_norm.argtypes = []

# Per-param direct optimizer (no binary search, perfect coalescing)
_lib.cuda_adamw_direct_step.restype = ctypes.c_float
_lib.cuda_adamw_direct_step.argtypes = [
    ctypes.POINTER(_c_void_p), ctypes.POINTER(_c_void_p),  # h_param_ptrs, h_grad_ptrs
    ctypes.POINTER(_c_void_p), ctypes.POINTER(_c_void_p),  # h_m_ptrs, h_v_ptrs
    ctypes.POINTER(ctypes.c_int), ctypes.c_int,            # h_sizes, n_params
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,  # lr, beta1, beta2, eps
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,  # wd, bc1, bc2, max_norm
    ctypes.POINTER(_c_void_p)]  # h_fp16_ptrs

# Per-layer-group optimizer step on stream2 (pipelined backward)
_lib.cuda_adamw_group_stream2.restype = None
_lib.cuda_adamw_group_stream2.argtypes = [
    _c_void_p, _c_void_p, _c_void_p, _c_void_p,  # param_ptrs, grad_ptrs, m_ptrs, v_ptrs
    _c_void_p, ctypes.c_int, ctypes.c_int,         # offsets, n_params, total_elems
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,  # lr, beta1, beta2, eps
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,  # wd, bc1, bc2, grad_scale
    _c_void_p, ctypes.c_int]  # fp16_ptrs, has_fp16

# FP16 m/v variant of fused AdamW (halved optimizer state VRAM)
_lib.cuda_fused_adamw_step_fp16mv.restype = ctypes.c_float
_lib.cuda_fused_adamw_step_fp16mv.argtypes = [
    _c_void_p, _c_void_p, _c_void_p, _c_void_p,  # param_ptrs, grad_ptrs, m_ptrs, v_ptrs
    _c_void_p, ctypes.c_int, ctypes.c_int,         # offsets, n_params, total_elems
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,  # lr, beta1, beta2, eps
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,  # wd, bc1, bc2, max_norm
    _c_void_p, ctypes.c_int]  # fp16_ptrs, has_fp16

# BF16 m/v variant with stochastic rounding. Same args as the FP16
# variant plus a trailing `step` (1-based) that keys the SR hash.
_lib.cuda_fused_adamw_step_bf16mv.restype = ctypes.c_float
_lib.cuda_fused_adamw_step_bf16mv.argtypes = [
    _c_void_p, _c_void_p, _c_void_p, _c_void_p,  # param_ptrs, grad_ptrs, m_ptrs, v_ptrs
    _c_void_p, ctypes.c_int, ctypes.c_int,         # offsets, n_params, total_elems
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,  # lr, beta1, beta2, eps
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,  # wd, bc1, bc2, max_norm
    _c_void_p, ctypes.c_int, ctypes.c_int]  # fp16_ptrs, has_fp16, step

# FP16 m/v variant for stream2 (pipelined path)
_lib.cuda_adamw_group_stream2_fp16mv.restype = None
_lib.cuda_adamw_group_stream2_fp16mv.argtypes = [
    _c_void_p, _c_void_p, _c_void_p, _c_void_p,
    _c_void_p, ctypes.c_int, ctypes.c_int,
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
    _c_void_p, ctypes.c_int]

# Pipelined gradient norm accumulator
_lib.cuda_pipeline_norm_reset.restype = None
_lib.cuda_pipeline_norm_reset.argtypes = []
_lib.cuda_pipeline_norm_accumulate.restype = None
_lib.cuda_pipeline_norm_accumulate.argtypes = [
    _c_void_p, _c_void_p,  # grad_ptrs, offsets
    ctypes.c_int, ctypes.c_int]  # n_params, total_elems
_lib.cuda_pipeline_norm_read.restype = ctypes.c_float
_lib.cuda_pipeline_norm_read.argtypes = []

# Fused split_qkv + transpose and transpose + concat_qkv
_lib.cuda_split_qkv_transpose_dev.restype = None
_lib.cuda_split_qkv_transpose_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p, _c_void_p,
                                                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.cuda_split_qkv_transpose_fp16_dev.restype = None
_lib.cuda_split_qkv_transpose_fp16_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p, _c_void_p,
                                                     ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.cuda_fused_bias_split_qkv_fp16_dev.restype = None
_lib.cuda_fused_bias_split_qkv_fp16_dev.argtypes = [_c_void_p, _c_void_p,
                                                      _c_void_p, _c_void_p, _c_void_p,
                                                      _c_void_p, _c_void_p, _c_void_p,
                                                      ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.cuda_transpose_concat_qkv_dev.restype = None
_lib.cuda_transpose_concat_qkv_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p, _c_void_p,
                                                  ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]

# GPU info
_lib.cuda_last_error.restype = ctypes.c_int
_lib.cuda_last_error.argtypes = [ctypes.c_char_p, ctypes.c_int]

_lib.cuda_mem_free.restype = ctypes.c_size_t
_lib.cuda_mem_free.argtypes = []
_lib.cuda_mem_total.restype = ctypes.c_size_t
_lib.cuda_mem_total.argtypes = []

# Mixed precision (FP16)
_lib.cuda_cast_fp32_to_fp16_dev.restype = None
_lib.cuda_cast_fp32_to_fp16_dev.argtypes = [_c_void_p, _c_void_p, ctypes.c_int]
_lib.cuda_cast_fp32_to_bf16_dev.restype = None
_lib.cuda_cast_fp32_to_bf16_dev.argtypes = [_c_void_p, _c_void_p, ctypes.c_int]
_lib.cuda_cast_bf16_to_fp32_dev.restype = None
_lib.cuda_cast_bf16_to_fp32_dev.argtypes = [_c_void_p, _c_void_p, ctypes.c_int]
_lib.cuda_cast_fp16_to_fp32_dev.restype = None
_lib.cuda_cast_fp16_to_fp32_dev.argtypes = [_c_void_p, _c_void_p, ctypes.c_int]
_lib.cuda_matmul_2d_fp16_dev.restype = None
_lib.cuda_matmul_2d_fp16_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                          ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.cuda_matmul_2d_fp16_nt_dev.restype = None
_lib.cuda_matmul_2d_fp16_nt_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                              ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.cuda_matmul_2d_fp16_tn_dev.restype = None
_lib.cuda_matmul_2d_fp16_tn_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                              ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.cuda_matmul_2d_fp16_tn_acc_dev.restype = None
_lib.cuda_matmul_2d_fp16_tn_acc_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                                  ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.cuda_matmul_batched_fp16_dev.restype = None
_lib.cuda_matmul_batched_fp16_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                               ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.cuda_set_math_mode.restype = None
_lib.cuda_set_math_mode.argtypes = [ctypes.c_int]
_lib.cuda_scale_loss_dev.restype = None
_lib.cuda_scale_loss_dev.argtypes = [_c_void_p, ctypes.c_float, ctypes.c_int]
_lib.cuda_check_inf_nan_dev.restype = ctypes.c_int
_lib.cuda_check_inf_nan_dev.argtypes = [_c_void_p, ctypes.c_int]

# Mixed-precision matmul: FP32 activation + FP16 pre-cast weight → FP32 output
_lib.cuda_matmul_2d_fp16mix_dev.restype = None
_lib.cuda_matmul_2d_fp16mix_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                              ctypes.c_int, ctypes.c_int, ctypes.c_int]
# LM-head backward: gradient operand cast as half(A * scale), alpha = 1/scale
# (LM-head power-of-two gradient scale). scale is a power of two.
_lib.cuda_matmul_2d_fp16mix_scaled_dev.restype = None
_lib.cuda_matmul_2d_fp16mix_scaled_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                                     ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                                     ctypes.c_float]
_lib.cuda_matmul_2d_fp16_tn_acc_scaled_dev.restype = None
_lib.cuda_matmul_2d_fp16_tn_acc_scaled_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                                         ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                                         ctypes.c_float]
_lib.cuda_matmul_2d_fp16mix_nt_dev.restype = None
_lib.cuda_matmul_2d_fp16mix_nt_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                                 ctypes.c_int, ctypes.c_int, ctypes.c_int]

# cuBLASLt epilogue fusion: matmul + bias (+ GELU) in one kernel
_lib.cuda_matmul_bias_fp16mix_dev.restype = None
_lib.cuda_matmul_bias_fp16mix_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p, _c_void_p,
                                               ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.cuda_matmul_bias_fp16native_dev.restype = None
_lib.cuda_matmul_bias_fp16native_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p, _c_void_p,
                                                  ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.cuda_matmul_bias_fp16out_dev.restype = None
_lib.cuda_matmul_bias_fp16out_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p, _c_void_p,
                                               ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.cuda_matmul_fp16out_dev.restype = None
_lib.cuda_matmul_fp16out_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                          ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.cuda_matmul_bias_gelu_fp16out_dev.restype = None
_lib.cuda_matmul_bias_gelu_fp16out_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p, _c_void_p,
                                                     _c_void_p,
                                                     ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.cuda_wmma_matmul_dev.restype = None
_lib.cuda_wmma_matmul_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                       ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.cuda_matmul_bias_gelu_fp16mix_dev.restype = None
_lib.cuda_matmul_bias_gelu_fp16mix_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p, _c_void_p,
                                                     _c_void_p,
                                                     ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.cuda_matmul_bias_fp16mix_nt_dev.restype = None
_lib.cuda_matmul_bias_fp16mix_nt_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p, _c_void_p,
                                                   ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.cuda_matmul_dgelu_fp16mix_nt_dev.restype = None
_lib.cuda_matmul_dgelu_fp16mix_nt_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p, _c_void_p,
                                                    ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.cuda_matmul_tn_acc_bgrad_dev.restype = None
_lib.cuda_matmul_tn_acc_bgrad_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p, _c_void_p,
                                                ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.cuda_ffn_backward_dev.restype = None
_lib.cuda_ffn_backward_dev.argtypes = [
    _c_void_p, _c_void_p, _c_void_p, _c_void_p,  # grad_2d, x_2d, hidden, hidden_pre
    _c_void_p, _c_void_p,  # W2_fp16, W1_fp16
    _c_void_p, _c_void_p, _c_void_p, _c_void_p,  # dW2, db2, dW1, db1
    _c_void_p, _c_void_p,  # d_hidden_pre_buf, grad_x_buf
    ctypes.c_int, ctypes.c_int, ctypes.c_int]  # BS, D, d_ff

_lib.cuda_attention_forward_dev.restype = None
_lib.cuda_attention_forward_dev.argtypes = [
    _c_void_p,  # x_2d
    _c_void_p, _c_void_p,  # W_qkv_fp16, b_qkv
    _c_void_p, _c_void_p,  # W_o_fp16, b_o
    _c_void_p, _c_void_p, _c_void_p, _c_void_p,  # qkv_2d, Q, K, V
    _c_void_p, _c_void_p, _c_void_p,  # probs, merged, output
    _c_void_p, _c_void_p,  # scores_buf, attn_out_buf
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # B, S, H, dk
    ctypes.c_float,  # scale
    _c_void_p]  # doc_ids (NULL = standard causal)

_lib.cuda_attention_backward_dev.restype = None
_lib.cuda_attention_backward_dev.argtypes = [
    _c_void_p, _c_void_p, _c_void_p,  # grad_2d, x_2d, merged_2d
    _c_void_p, _c_void_p,  # W_o_fp16, W_qkv_fp16
    _c_void_p, _c_void_p, _c_void_p, _c_void_p,  # probs, Q_3d, K_3d, V_3d
    _c_void_p, _c_void_p, _c_void_p, _c_void_p,  # dW_o, db_o, dW_qkv, db_qkv
    _c_void_p,  # grad_x_buf
    _c_void_p, _c_void_p,  # d_merged_buf, d_attn_out_buf
    _c_void_p, _c_void_p, _c_void_p, _c_void_p, _c_void_p,  # dV, dP, dQ, dK, dqkv
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # B, S, H, dk
    ctypes.c_float]  # scale

_lib.cuda_ffn_backward_fp16cache_dev.restype = None
_lib.cuda_ffn_backward_fp16cache_dev.argtypes = [
    _c_void_p, _c_void_p, _c_void_p, _c_void_p,  # grad_2d, x_2d, hidden, hidden_pre
    _c_void_p, _c_void_p,  # W2_fp16, W1_fp16
    _c_void_p, _c_void_p, _c_void_p, _c_void_p,  # dW2, db2, dW1, db1
    _c_void_p, _c_void_p,  # d_hidden_pre_buf, grad_x_buf
    ctypes.c_int, ctypes.c_int, ctypes.c_int,  # BS, D, d_ff
    _c_void_p, _c_void_p]  # x_2d_h_opt (nullable), hidden_h_opt (nullable)

_lib.cuda_attention_backward_fp16cache_dev.restype = None
_lib.cuda_attention_backward_fp16cache_dev.argtypes = [
    _c_void_p, _c_void_p, _c_void_p,  # grad_2d, x_2d, merged_2d
    _c_void_p, _c_void_p,  # W_o_fp16, W_qkv_fp16
    _c_void_p, _c_void_p, _c_void_p, _c_void_p,  # probs, Q_3d, K_3d, V_3d
    _c_void_p, _c_void_p, _c_void_p, _c_void_p,  # dW_o, db_o, dW_qkv, db_qkv
    _c_void_p,  # grad_x_buf
    _c_void_p, _c_void_p,  # d_merged_buf, d_attn_out_buf
    _c_void_p, _c_void_p, _c_void_p, _c_void_p, _c_void_p,  # dV, dP, dQ, dK, dqkv
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # B, S, H, dk
    ctypes.c_float,  # scale
    _c_void_p, _c_void_p]  # x_2d_h_opt (nullable), merged_2d_h_opt (nullable)

_lib.cuda_ffn_forward_dev.restype = None
_lib.cuda_ffn_forward_dev.argtypes = [
    _c_void_p,  # normed_2d
    _c_void_p, _c_void_p,  # W1_fp16, b1
    _c_void_p, _c_void_p,  # W2_fp16, b2
    _c_void_p, _c_void_p, _c_void_p,  # output, hidden, hidden_pre
    ctypes.c_int, ctypes.c_int, ctypes.c_int]  # BS, D, d_ff

# FFN forward with FP16 hidden cache (casts hidden→FP16, uses fp16native for step 2)
_lib.cuda_ffn_forward_fp16hcache_dev.restype = None
_lib.cuda_ffn_forward_fp16hcache_dev.argtypes = [
    _c_void_p,  # normed_2d (FP32)
    _c_void_p, _c_void_p,  # W1_fp16, b1
    _c_void_p, _c_void_p,  # W2_fp16, b2
    _c_void_p, _c_void_p, _c_void_p,  # output, hidden, hidden_pre
    ctypes.c_int, ctypes.c_int, ctypes.c_int,  # BS, D, d_ff
    _c_void_p]  # hidden_h_out (FP16 buffer)

# FFN forward with FP16 input + FP16 hidden cache
_lib.cuda_ffn_forward_fp16in_fp16hcache_dev.restype = None
_lib.cuda_ffn_forward_fp16in_fp16hcache_dev.argtypes = [
    _c_void_p,  # normed_2d_h (FP16)
    _c_void_p, _c_void_p,  # W1_fp16, b1
    _c_void_p, _c_void_p,  # W2_fp16, b2
    _c_void_p, _c_void_p, _c_void_p,  # output, hidden, hidden_pre
    ctypes.c_int, ctypes.c_int, ctypes.c_int,  # BS, D, d_ff
    _c_void_p]  # hidden_h_out (FP16 buffer)

# FFN forward with FULL FP16 cache (hidden + hidden_pre both cached as FP16)
_lib.cuda_ffn_forward_fp16fullcache_dev.restype = None
_lib.cuda_ffn_forward_fp16fullcache_dev.argtypes = [
    _c_void_p,  # normed_2d (FP32)
    _c_void_p, _c_void_p,  # W1_fp16, b1
    _c_void_p, _c_void_p,  # W2_fp16, b2
    _c_void_p, _c_void_p, _c_void_p,  # output, hidden, hidden_pre
    ctypes.c_int, ctypes.c_int, ctypes.c_int,  # BS, D, d_ff
    _c_void_p, _c_void_p]  # hidden_h_out, hidden_pre_h_out (FP16 buffers)

# FFN forward with FP16 input + FULL FP16 cache
_lib.cuda_ffn_forward_fp16in_fp16fullcache_dev.restype = None
_lib.cuda_ffn_forward_fp16in_fp16fullcache_dev.argtypes = [
    _c_void_p,  # normed_2d_h (FP16)
    _c_void_p, _c_void_p,  # W1_fp16, b1
    _c_void_p, _c_void_p,  # W2_fp16, b2
    _c_void_p, _c_void_p, _c_void_p,  # output, hidden, hidden_pre
    ctypes.c_int, ctypes.c_int, ctypes.c_int,  # BS, D, d_ff
    _c_void_p, _c_void_p]  # hidden_h_out, hidden_pre_h_out (FP16 buffers)

# FFN backward with FULL FP16 cache (hidden_h + hidden_pre_h both FP16)
_lib.cuda_ffn_backward_fp16fullcache_dev.restype = None
_lib.cuda_ffn_backward_fp16fullcache_dev.argtypes = [
    _c_void_p, _c_void_p,  # grad_2d, x_2d
    _c_void_p, _c_void_p,  # hidden_h (FP16), hidden_pre_h (FP16)
    _c_void_p, _c_void_p,  # W2_fp16, W1_fp16
    _c_void_p, _c_void_p, _c_void_p, _c_void_p,  # dW2, db2, dW1, db1
    _c_void_p, _c_void_p,  # d_hidden_pre_buf, grad_x_buf
    ctypes.c_int, ctypes.c_int, ctypes.c_int,  # BS, D, d_ff
    _c_void_p,  # x_2d_h_opt (nullable)
    _c_void_p]  # hidden_pre_aux_buf (FP32 DGELU AUX scratch, must not alias d_hidden_pre_buf)

# cuBLASLt autotuner enable
_lib.cuda_enable_autotune.restype = None
_lib.cuda_enable_autotune.argtypes = []

# FP16-output LayerNorm (compute FP32, dual output: FP32 + FP16)
_lib.cuda_layer_norm_forward_fp16out_dev.restype = None
_lib.cuda_layer_norm_forward_fp16out_dev.argtypes = [
    _c_void_p, _c_void_p, _c_void_p,  # x, gamma, beta
    _c_void_p, _c_void_p,  # out (FP32), out_h (FP16)
    _c_void_p, _c_void_p,  # mean, rstd
    ctypes.c_int, ctypes.c_int, ctypes.c_float]  # outer, D, eps

_lib.cuda_fused_residual_layernorm_fp16out_dev.restype = None
_lib.cuda_fused_residual_layernorm_fp16out_dev.argtypes = [
    _c_void_p, _c_void_p,  # x, residual
    _c_void_p, _c_void_p,  # gamma, beta
    _c_void_p, _c_void_p, _c_void_p,  # out (FP32), out_h (FP16), residual_out
    _c_void_p, _c_void_p,  # mean, rstd
    ctypes.c_int, ctypes.c_int, ctypes.c_float]  # outer, D, eps

# FP16-native attention/FFN forward (input already FP16 from LN)
_lib.cuda_attention_forward_fp16in_dev.restype = None
_lib.cuda_attention_forward_fp16in_dev.argtypes = [
    _c_void_p,  # x_2d_h (FP16)
    _c_void_p, _c_void_p,  # W_qkv_fp16, b_qkv
    _c_void_p, _c_void_p,  # W_o_fp16, b_o
    _c_void_p, _c_void_p, _c_void_p, _c_void_p,  # qkv_2d, Q, K, V
    _c_void_p, _c_void_p, _c_void_p,  # probs, merged, output
    _c_void_p, _c_void_p,  # scores_buf, attn_out_buf
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # B, S, H, dk
    ctypes.c_float,  # scale
    _c_void_p]  # doc_ids

_lib.cuda_ffn_forward_fp16in_dev.restype = None
_lib.cuda_ffn_forward_fp16in_dev.argtypes = [
    _c_void_p,  # normed_2d_h (FP16)
    _c_void_p, _c_void_p,  # W1_fp16, b1
    _c_void_p, _c_void_p,  # W2_fp16, b2
    _c_void_p, _c_void_p, _c_void_p,  # output, hidden, hidden_pre
    ctypes.c_int, ctypes.c_int, ctypes.c_int]  # BS, D, d_ff

# Fused LM head + cross-entropy (no logits materialization)
_lib.cuda_fused_lm_head_ce_dev.restype = ctypes.c_float
_lib.cuda_fused_lm_head_ce_dev.argtypes = [
    _c_void_p, _c_void_p, _c_void_p,  # x, W_h, bias
    _c_void_p, _c_void_p,  # targets, grad_x
    ctypes.c_int, ctypes.c_int, ctypes.c_int]  # BS, D, V

# INT8 quantization + matmul
_lib.cuda_quantize_weight_int8_dev.restype = None
_lib.cuda_quantize_weight_int8_dev.argtypes = [
    _c_void_p, _c_void_p,  # d_weight, d_out
    ctypes.POINTER(ctypes.c_float),  # h_scale
    ctypes.c_int]  # n

_lib.cuda_matmul_int8mix_bias_dev.restype = None
_lib.cuda_matmul_int8mix_bias_dev.argtypes = [
    _c_void_p, _c_void_p,  # d_A, d_B_int8
    ctypes.c_float, _c_void_p,  # scale_B, d_bias
    _c_void_p,  # d_C
    ctypes.c_int, ctypes.c_int, ctypes.c_int]  # M, K, N

# QKV split/concat (for packed QKV projection)
_lib.cuda_split_qkv_dev.restype = None
_lib.cuda_split_qkv_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p, _c_void_p,
                                     ctypes.c_int, ctypes.c_int]
_lib.cuda_concat_qkv_dev.restype = None
_lib.cuda_concat_qkv_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p, _c_void_p,
                                      ctypes.c_int, ctypes.c_int]

# Fused bias + GELU
_lib.cuda_fused_bias_gelu_dev.restype = None
_lib.cuda_fused_bias_gelu_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                           ctypes.c_int, ctypes.c_int]
_lib.cuda_fused_bias_gelu_backward_dev.restype = None
_lib.cuda_fused_bias_gelu_backward_dev.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                                     _c_void_p, ctypes.c_int, ctypes.c_int]

# 4D Transpose (attention head reshape)
_lib.cuda_transpose_0213_dev.restype = None
_lib.cuda_transpose_0213_dev.argtypes = [_c_void_p, _c_void_p,
                                          ctypes.c_int, ctypes.c_int,
                                          ctypes.c_int, ctypes.c_int]

# Flash Attention (tiled SRAM-resident, online softmax)
_lib.cuda_flash_attention_forward_dev.restype = None
_lib.cuda_flash_attention_forward_dev.argtypes = [
    _c_void_p, _c_void_p, _c_void_p,  # Q, K, V
    _c_void_p, _c_void_p, _c_void_p,  # O, L, M
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float]  # BH, S, dk, scale

# WMMA Flash Attention (tensor core 16×16×16 + SRAM-resident)
_lib.cuda_wmma_flash_attention_forward_dev.restype = None
_lib.cuda_wmma_flash_attention_forward_dev.argtypes = [
    _c_void_p, _c_void_p, _c_void_p,  # Q, K, V
    _c_void_p, _c_void_p, _c_void_p,  # O, L, M
    _c_void_p,                         # doc_ids (NULL if no packing)
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,  # BH, S, dk, scale
    ctypes.c_int]  # n_heads

_lib.cuda_flash_attention_backward_dev.restype = None
_lib.cuda_flash_attention_backward_dev.argtypes = [
    _c_void_p, _c_void_p, _c_void_p,  # Q, K, V
    _c_void_p, _c_void_p,              # O, dO
    _c_void_p, _c_void_p,              # L, M
    _c_void_p, _c_void_p, _c_void_p,  # dQ, dK, dV
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float]  # BH, S, dk, scale

# WMMA Flash Attention Backward (tensor core 16×16×16)
_lib.cuda_wmma_flash_attention_backward_dev.restype = None
_lib.cuda_wmma_flash_attention_backward_dev.argtypes = [
    _c_void_p, _c_void_p, _c_void_p,  # Q, K, V
    _c_void_p, _c_void_p,              # O, dO
    _c_void_p, _c_void_p,              # L, M
    _c_void_p, _c_void_p, _c_void_p,  # dQ, dK, dV
    _c_void_p,                         # doc_ids (NULL if no packing)
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,  # BH, S, dk, scale
    ctypes.c_int]  # n_heads

# WMMA flash attention backward with FP16 Q/K/V inputs
_lib.cuda_wmma_flash_attention_backward_fp16qkv_dev.restype = None
_lib.cuda_wmma_flash_attention_backward_fp16qkv_dev.argtypes = [
    _c_void_p, _c_void_p, _c_void_p,  # Q_h, K_h, V_h (FP16)
    _c_void_p, _c_void_p,              # O (FP32), dO (FP32)
    _c_void_p, _c_void_p,              # L, M
    _c_void_p, _c_void_p, _c_void_p,  # dQ, dK, dV
    _c_void_p,                         # doc_ids (NULL if no packing)
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,  # BH, S, dk, scale
    ctypes.c_int]  # n_heads


# ============================================================
# VRAM Pool — reuse GPU allocations, eliminate cudaMalloc overhead
# ============================================================

class VRAMPool:
    """Size-bucketed free-list pool for GPU memory.

    All GpuArray alloc/free goes through this pool. Freed blocks are
    kept in size-bucketed lists and recycled on next alloc of the same
    bucket size. Eliminates ~27ms/step of cudaMalloc/cudaFree overhead.
    """

    def __init__(self):
        self._free = {}        # bucket_size -> [ptr, ptr, ...]
        self._alloc_size = {}  # ptr -> bucket_size
        self._hits = 0
        self._misses = 0

    @staticmethod
    def _bucket(nbytes):
        """Round up to bucketed size.

        Small (<= 1MB): power-of-2 buckets for high reuse.
        Large (> 1MB): round up to next 1MB boundary to avoid
        massive waste from power-of-2 (e.g. 19.6MB -> 20MB not 32MB).
        """
        if nbytes <= 256:
            return 256
        _1MB = 1 << 20
        if nbytes > _1MB:
            return ((nbytes + _1MB - 1) // _1MB) * _1MB
        n = nbytes - 1
        n |= n >> 1; n |= n >> 2; n |= n >> 4
        n |= n >> 8; n |= n >> 16; n |= n >> 32
        return n + 1

    def malloc(self, nbytes):
        """Allocate from pool (or fallback to cudaMalloc)."""
        bkt = self._bucket(nbytes)
        lst = self._free.get(bkt)
        if lst:
            ptr = lst.pop()
            self._hits += 1
            return ptr
        self._misses += 1
        ptr = _lib.cuda_malloc(bkt)
        if not ptr:
            # Must raise BEFORE touching _alloc_size: storing _alloc_size[None]
            # poisons the pool -- a later free(None) appends None to the free
            # list, and every subsequent malloc of this bucket then returns None
            # as a "hit" with the stats looking perfectly healthy.
            free_gb = _lib.cuda_mem_free() / (1024 ** 3)
            raise MemoryError(
                f"cudaMalloc({bkt} bytes = {bkt / 1024**2:.1f} MiB) failed; "
                f"{free_gb:.2f} GB reported free. Reduce batch size, enable "
                f"--recompute, or free another process holding VRAM.")
        self._alloc_size[ptr] = bkt
        return ptr

    def free(self, ptr):
        """Return to pool instead of cudaFree."""
        bkt = self._alloc_size.get(ptr)
        if bkt is None:
            _lib.cuda_free(ptr)
            return
        if bkt not in self._free:
            self._free[bkt] = []
        self._free[bkt].append(ptr)

    def drain(self):
        """Actually free everything back to CUDA."""
        for bkt, ptrs in self._free.items():
            for p in ptrs:
                _lib.cuda_free(p)
                del self._alloc_size[p]
            ptrs.clear()
        self._free.clear()

    def stats(self):
        total = self._hits + self._misses
        rate = (self._hits / total * 100) if total else 0
        held = sum(len(v) for v in self._free.values())
        held_bytes = sum(bkt * len(v) for bkt, v in self._free.items())
        return (f"Pool: {self._hits} hits, {self._misses} misses "
                f"({rate:.0f}% reuse), {held} blocks held "
                f"({held_bytes/1e6:.1f} MB)")


# Global pool — all GpuArray alloc/free goes through this
_pool = VRAMPool()

# FP16 tensor-core matmul flag — when True, matmul/matmul_nt/matmul_tn_acc
# use FP16 compute with FP32 accumulate (4x faster on RTX 3090)
_fp16_matmul = True  # FP16 tensor-core matmuls — always on for RTX 3090

def set_fp16_matmul(enabled):
    """Enable/disable FP16 tensor-core matmuls globally."""
    global _fp16_matmul
    _fp16_matmul = enabled

# CUTLASS backend — optional alternative to cuBLAS for 2D FP16 matmuls
_matmul_backend = "cublas"  # "cublas" or "cutlass"
_cutlass_lib = None

def set_matmul_backend(backend):
    """Set matmul backend: 'cublas' (default) or 'cutlass'.
    CUTLASS provides 15-38% faster matmuls with custom epilogues.
    All existing cuBLAS and WMMA paths are preserved and remain default."""
    global _matmul_backend, _cutlass_lib
    assert backend in ("cublas", "cutlass"), f"Unknown backend: {backend}"
    if backend == "cutlass" and _cutlass_lib is None:
        so = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cuda", "cutlass_gemm.so")
        _cutlass_lib = ctypes.CDLL(so)
        _cutlass_lib.cutlass_set_stream.argtypes = [_c_void_p]
        _cutlass_lib.cutlass_gemm_nn.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                                   ctypes.c_int, ctypes.c_int, ctypes.c_int]
        _cutlass_lib.cutlass_gemm_nt.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                                   ctypes.c_int, ctypes.c_int, ctypes.c_int]
        _cutlass_lib.cutlass_gemm_nt_bias.argtypes = [_c_void_p, _c_void_p, _c_void_p, _c_void_p,
                                                       ctypes.c_int, ctypes.c_int, ctypes.c_int]
        _cutlass_lib.cutlass_gemm_nn_bias_gelu.argtypes = [_c_void_p, _c_void_p, _c_void_p, _c_void_p,
                                                            ctypes.c_int, ctypes.c_int, ctypes.c_int]
        _cutlass_lib.cutlass_gemm_tn_acc.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                                      ctypes.c_int, ctypes.c_int, ctypes.c_int]
        # Mixed-precision wrappers: FP32 A + FP16 B, internal static workspace cast
        _cutlass_lib.cutlass_gemm_nn_mix.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                                      ctypes.c_int, ctypes.c_int, ctypes.c_int]
        _cutlass_lib.cutlass_gemm_nt_mix.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                                      ctypes.c_int, ctypes.c_int, ctypes.c_int]
        _cutlass_lib.cutlass_gemm_nt_bias_mix.argtypes = [_c_void_p, _c_void_p, _c_void_p, _c_void_p,
                                                           ctypes.c_int, ctypes.c_int, ctypes.c_int]
        _cutlass_lib.cutlass_gemm_tn_acc_mix.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                                          ctypes.c_int, ctypes.c_int, ctypes.c_int]
        # EVT fused: D = A @ B + bias + residual (single kernel)
        _cutlass_lib.cutlass_gemm_nn_bias_residual.argtypes = [
            _c_void_p, _c_void_p, _c_void_p, _c_void_p, _c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int]
        _cutlass_lib.cutlass_gemm_nn_bias_residual_mix.argtypes = [
            _c_void_p, _c_void_p, _c_void_p, _c_void_p, _c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int]
        _cutlass_lib.cutlass_set_stream(_lib.cuda_get_stream())
    _matmul_backend = backend


class GpuArray:
    """Float32 array stored in GPU device memory."""

    __slots__ = ('ptr', 'shape', 'size', 'nbytes', '_own', '_parent')

    def __init__(self, ptr, shape, own=True, parent=None):
        self.ptr = ptr  # c_void_p value (integer)
        self.shape = tuple(shape)
        self.size = 1
        for s in self.shape:
            self.size *= s
        self.nbytes = self.size * 4  # float32
        self._own = own
        self._parent = parent  # keep reference to parent to prevent GC

    @staticmethod
    def from_torch(tensor):
        """Wrap a PyTorch CUDA tensor as GpuArray (zero-copy, GpuArray does NOT own memory)."""
        assert tensor.is_cuda and tensor.is_contiguous()
        return GpuArray(tensor.data_ptr(), tuple(tensor.shape), own=False, parent=tensor)

    @staticmethod
    def from_numpy(arr):
        """Copy numpy array to GPU."""
        arr32 = np.ascontiguousarray(arr, dtype=np.float32)
        nbytes = arr32.nbytes
        ptr = _pool.malloc(nbytes)
        _lib.cuda_memcpy_h2d(ptr, arr32.ctypes.data, nbytes)
        return GpuArray(ptr, arr32.shape)

    @staticmethod
    def zeros(shape):
        """Allocate zero-filled GPU array."""
        size = 1
        for s in shape:
            size *= s
        nbytes = size * 4
        ptr = _pool.malloc(nbytes)
        _lib.cuda_memset_dev(ptr, 0, nbytes)
        return GpuArray(ptr, shape)

    @staticmethod
    def empty(shape):
        """Allocate uninitialized GPU array."""
        size = 1
        for s in shape:
            size *= s
        nbytes = size * 4
        ptr = _pool.malloc(nbytes)
        return GpuArray(ptr, shape)

    @staticmethod
    def empty_fp16(n_halfs):
        """Allocate uninitialized FP16 GPU buffer (n_halfs elements × 2 bytes).
        Returns a GpuArrayFP16 for FP16 activation data."""
        nbytes = n_halfs * 2
        ptr = _pool.malloc(nbytes)
        return GpuArrayFP16(ptr, (n_halfs,))

    @staticmethod
    def from_numpy_int32(arr):
        """Copy int32 numpy array to GPU (for token IDs)."""
        arr32 = np.ascontiguousarray(arr, dtype=np.int32)
        nbytes = arr32.nbytes
        ptr = _pool.malloc(nbytes)
        _lib.cuda_memcpy_h2d(ptr, arr32.ctypes.data, nbytes)
        return GpuArray(ptr, arr32.shape)

    @staticmethod
    def from_flat_int32(data):
        """Copy int32 data to GPU without numpy. Accepts list, tuple, or array.array('i')."""
        if not isinstance(data, _array_mod.array):
            data = _array_mod.array('i', data)
        n = len(data)
        nbytes = n * 4
        ptr = _pool.malloc(nbytes)
        _lib.cuda_memcpy_h2d(ptr, data.buffer_info()[0], nbytes)
        return GpuArray(ptr, (n,))

    def to_numpy(self, dtype=np.float64):
        """Copy GPU data back to CPU."""
        arr32 = np.empty(self.shape, dtype=np.float32)
        _lib.cuda_memcpy_d2h(arr32.ctypes.data, self.ptr, self.nbytes)
        if dtype == np.float32:
            return arr32
        return arr32.astype(dtype)

    def zero_(self):
        """Zero out this array in-place."""
        _lib.cuda_memset_dev(self.ptr, 0, self.nbytes)
        return self

    def copy_from(self, other):
        """Copy data from another GpuArray (same size)."""
        _lib.cuda_memcpy_d2d(self.ptr, other.ptr, self.nbytes)
        return self

    def clone(self):
        """Create a copy of this array."""
        new = GpuArray.empty(self.shape)
        _lib.cuda_memcpy_d2d(new.ptr, self.ptr, self.nbytes)
        return new

    def reshape(self, *new_shape):
        """Return a view with different shape (same underlying memory).
        The view keeps a reference to the parent to prevent premature GC."""
        new_size = 1
        for s in new_shape:
            new_size *= s
        assert new_size == self.size, f"Cannot reshape {self.shape} to {new_shape}"
        # Keep reference to the ultimate owner (follow parent chain)
        root = self._parent if self._parent is not None else self
        return GpuArray(self.ptr, new_shape, own=False, parent=root)

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def T(self):
        """Logical transpose marker (2D only). Does NOT rearrange memory."""
        assert self.ndim == 2
        return _TransposedGpuArray(self)

    def free(self):
        if self._own and self.ptr:
            _pool.free(self.ptr)
            self.ptr = None

    def __del__(self):
        try:
            self.free()
        except Exception:
            pass

    @property
    def __cuda_array_interface__(self):
        """CUDA Array Interface v3 — enables zero-copy torch.as_tensor()."""
        return {
            'shape': self.shape,
            'typestr': '<f4',  # float32, little-endian
            'data': (self.ptr, False),
            'version': 3,
            'strides': None,
        }

    def to_torch(self):
        """Zero-copy wrap as PyTorch CUDA tensor (shares same device memory)."""
        import torch
        return torch.as_tensor(self, device='cuda')

    def to_fp16(self, free_self=True):
        """Cast to FP16 GpuArrayFP16. Optionally frees original FP32 array."""
        fp16 = GpuArrayFP16.from_fp32(self)
        if free_self:
            self.free()
        return fp16

    def __repr__(self):
        return f"GpuArray(shape={self.shape}, ptr={self.ptr})"


class GpuArrayFP16:
    """FP16 (half-precision) array on GPU. Used for pre-cast weight storage.

    Stores weights as FP16 permanently to avoid per-matmul FP32→FP16 casts.
    Only the FP32 master copy (in optimizer) is updated; this FP16 copy is
    refreshed once per optimizer step via update_from_fp32().
    """

    __slots__ = ('ptr', 'shape', 'size', 'nbytes', '_parent')

    def __init__(self, ptr, shape):
        self.ptr = ptr
        self.shape = tuple(shape)
        self.size = 1
        for s in self.shape:
            self.size *= s
        self.nbytes = self.size * 2  # float16 = 2 bytes
        self._parent = None

    @staticmethod
    def zeros(shape):
        """Allocate zero-filled FP16 GPU array."""
        size = 1
        for s in shape:
            size *= s
        nbytes = size * 2
        ptr = _pool.malloc(nbytes)
        _lib.cuda_memset_dev(ptr, 0, nbytes)
        return GpuArrayFP16(ptr, shape)

    @staticmethod
    def from_fp32(gpu_arr):
        """Create FP16 copy of an FP32 GpuArray."""
        nbytes = gpu_arr.size * 2
        ptr = _pool.malloc(nbytes)
        _lib.cuda_cast_fp32_to_fp16_dev(gpu_arr.ptr, ptr, gpu_arr.size)
        return GpuArrayFP16(ptr, gpu_arr.shape)

    def update_from_fp32(self, gpu_arr):
        """Update this FP16 array from FP32 master (in-place cast)."""
        _lib.cuda_cast_fp32_to_fp16_dev(gpu_arr.ptr, self.ptr, gpu_arr.size)

    def to_fp32(self, free_self=True):
        """Cast to FP32 GpuArray. Optionally frees original FP16 array."""
        ptr = _pool.malloc(self.size * 4)
        _lib.cuda_cast_fp16_to_fp32_dev(self.ptr, ptr, self.size)
        result = GpuArray(ptr, self.shape)
        if free_self:
            self.free()
        return result

    def reshape(self, *new_shape):
        """Return a view with different shape (same underlying memory)."""
        new_size = 1
        for s in new_shape:
            new_size *= s
        assert new_size == self.size, f"reshape size mismatch: {self.size} vs {new_size}"
        view = GpuArrayFP16(self.ptr, new_shape)
        view._parent = self  # prevent GC of parent
        return view

    @property
    def T(self):
        """Logical transpose marker (2D only)."""
        assert len(self.shape) == 2
        return _TransposedGpuArrayFP16(self)

    def free(self):
        if self.ptr and self._parent is None:
            _pool.free(self.ptr)
        self.ptr = None

    def __del__(self):
        try:
            self.free()
        except Exception:
            pass

    def to_numpy(self, dtype=None):
        """Copy FP16 GPU data to CPU as numpy array via FP32 cast on GPU."""
        fp32 = self.to_fp32(free_self=False)
        result = fp32.to_numpy()
        fp32.free()
        if dtype is not None and result.dtype != dtype:
            result = result.astype(dtype)
        return result

    @property
    def __cuda_array_interface__(self):
        """CUDA Array Interface v3 — enables zero-copy torch.as_tensor()."""
        return {
            'shape': self.shape,
            'typestr': '<f2',  # float16, little-endian
            'data': (self.ptr, False),
            'version': 3,
            'strides': None,
        }

    def to_torch(self):
        """Zero-copy wrap as PyTorch CUDA FP16 tensor."""
        import torch
        return torch.as_tensor(self, device='cuda')

    def __repr__(self):
        return f"GpuArrayFP16(shape={self.shape}, ptr={self.ptr})"


class GpuArrayBF16:
    """BF16 (bfloat16) array on GPU. Used for Adam m/v moment buffers.

    Same 2 bytes/element as FP16 but with FP32's 8-bit exponent, so Adam's v
    cannot underflow to zero the way it does in FP16 (FP16 Adam moments diverge).
    The coarse 8-bit mantissa is handled by stochastic rounding *inside the
    optimizer kernel*, not here: the casts below are one-off (checkpoint
    load/save, tests) where round-to-nearest is fine.

    No __cuda_array_interface__: CAI has no portable bfloat16 typestr, so
    zero-copy torch interop is deliberately not offered. Use to_fp32() first.
    """

    __slots__ = ('ptr', 'shape', 'size', 'nbytes', '_parent')

    def __init__(self, ptr, shape):
        self.ptr = ptr
        self.shape = tuple(shape)
        self.size = 1
        for s in self.shape:
            self.size *= s
        self.nbytes = self.size * 2  # bfloat16 = 2 bytes
        self._parent = None

    @staticmethod
    def zeros(shape):
        """Allocate zero-filled BF16 GPU array."""
        size = 1
        for s in shape:
            size *= s
        nbytes = size * 2
        ptr = _pool.malloc(nbytes)
        _lib.cuda_memset_dev(ptr, 0, nbytes)
        return GpuArrayBF16(ptr, shape)

    @staticmethod
    def from_fp32(gpu_arr):
        """Create BF16 copy of an FP32 GpuArray."""
        nbytes = gpu_arr.size * 2
        ptr = _pool.malloc(nbytes)
        _lib.cuda_cast_fp32_to_bf16_dev(gpu_arr.ptr, ptr, gpu_arr.size)
        return GpuArrayBF16(ptr, gpu_arr.shape)

    def update_from_fp32(self, gpu_arr):
        """Update this BF16 array from an FP32 source (in-place cast)."""
        _lib.cuda_cast_fp32_to_bf16_dev(gpu_arr.ptr, self.ptr, gpu_arr.size)

    def to_fp32(self, free_self=True):
        """Cast to FP32 GpuArray. Optionally frees original BF16 array."""
        ptr = _pool.malloc(self.size * 4)
        _lib.cuda_cast_bf16_to_fp32_dev(self.ptr, ptr, self.size)
        result = GpuArray(ptr, self.shape)
        if free_self:
            self.free()
        return result

    def reshape(self, *new_shape):
        """Return a view with different shape (same underlying memory)."""
        new_size = 1
        for s in new_shape:
            new_size *= s
        assert new_size == self.size, f"reshape size mismatch: {self.size} vs {new_size}"
        view = GpuArrayBF16(self.ptr, new_shape)
        view._parent = self  # prevent GC of parent
        return view

    def free(self):
        if self.ptr and self._parent is None:
            _pool.free(self.ptr)
        self.ptr = None

    def __del__(self):
        try:
            self.free()
        except Exception:
            pass

    def to_numpy(self, dtype=None):
        """Copy BF16 GPU data to CPU as numpy array via FP32 cast on GPU."""
        fp32 = self.to_fp32(free_self=False)
        result = fp32.to_numpy()
        fp32.free()
        if dtype is not None and result.dtype != dtype:
            result = result.astype(dtype)
        return result

    def __repr__(self):
        return f"GpuArrayBF16(shape={self.shape}, ptr={self.ptr})"


class _TransposedGpuArrayFP16:
    """Marker for transposed FP16 matmul."""
    def __init__(self, arr):
        self.arr = arr
        self.shape = (arr.shape[1], arr.shape[0])


class _TransposedGpuArray:
    """Marker for transposed matmul. Not a real GPU array."""
    def __init__(self, arr):
        self.arr = arr
        self.shape = (arr.shape[1], arr.shape[0])


# ============================================================
# High-level GPU operations (data stays on device)
# ============================================================

_triton_enabled = False
_triton_ops = None

def enable_triton():
    """Triton matmul backend: an experiment that is not part of this release.

    It measured +1-2% at best and was dropped. The dispatch hooks below stay
    inert because _triton_enabled is never set."""
    raise RuntimeError("The Triton matmul backend is not included in this release.")


class GpuOps:
    """Stateless GPU operation dispatcher. All inputs/outputs are GpuArray."""

    @staticmethod
    def matmul(a, b):
        """C = A @ B. Supports 2D and batched. Uses FP16 tensor cores when _fp16_matmul is True.
        If b is GpuArrayFP16, uses mixed-precision path (skips weight cast)."""
        if isinstance(b, _TransposedGpuArray):
            return GpuOps.matmul_nt(a, b.arr)
        if isinstance(b, _TransposedGpuArrayFP16):
            return GpuOps.matmul_nt(a, b.arr)
        if isinstance(a, _TransposedGpuArray):
            return GpuOps.matmul_tn(a.arr, b)

        if a.ndim == 2 and len(b.shape) == 2:
            M, K = a.shape
            K2, N = b.shape
            assert K == K2
            out = GpuArray.empty((M, N))
            if _matmul_backend == "cutlass" and _fp16_matmul:
                if isinstance(b, GpuArrayFP16):
                    # A(FP32) @ B(FP16) — cast A internally via static workspace
                    _cutlass_lib.cutlass_gemm_nn_mix(a.ptr, b.ptr, out.ptr, M, K, N)
                else:
                    # Both FP32 — cast both via static workspace
                    a16 = GpuArrayFP16.from_fp32(a)
                    b16 = GpuArrayFP16.from_fp32(b)
                    _cutlass_lib.cutlass_gemm_nn(a16.ptr, b16.ptr, out.ptr, M, K, N)
                    a16.free(); b16.free()
            elif isinstance(b, GpuArrayFP16):
                # Mixed: A(FP32) @ B(FP16) — only cast A
                _lib.cuda_matmul_2d_fp16mix_dev(a.ptr, b.ptr, out.ptr, M, K, N)
            elif _fp16_matmul:
                _lib.cuda_matmul_2d_fp16_dev(a.ptr, b.ptr, out.ptr, M, K, N)
            else:
                _lib.cuda_matmul_2d_dev(a.ptr, b.ptr, out.ptr, M, K, N)
            return out

        if a.ndim == 3 and len(b.shape) == 3:
            batch, M, K = a.shape
            _, K2, N = b.shape
            assert K == K2 and a.shape[0] == b.shape[0]
            out = GpuArray.empty((batch, M, N))
            if _fp16_matmul:
                _lib.cuda_matmul_batched_fp16_dev(a.ptr, b.ptr, out.ptr, batch, M, K, N)
            else:
                _lib.cuda_matmul_batched_dev(a.ptr, b.ptr, out.ptr, batch, M, K, N)
            return out

        if a.ndim == 4 and len(b.shape) == 4:
            s = a.shape
            batch = s[0] * s[1]
            M, K = s[2], s[3]
            N = b.shape[3]
            a3 = a.reshape(batch, M, K)
            b3 = b.reshape(batch, b.shape[2], N)
            c3 = GpuOps.matmul(a3, b3)
            return c3.reshape(s[0], s[1], M, N)

        raise ValueError(f"Unsupported matmul shapes: {a.shape} @ {b.shape}")

    @staticmethod
    def matmul_nt(a, b):
        """C = A @ B^T. A is (M,K), B stored as (N,K), result (M,N).
        If b is GpuArrayFP16, uses mixed-precision path (skips weight cast)."""
        # Note: Triton not used here — FP32 grad input requires cast, negating speedup.
        if a.ndim == 2:
            M, K = a.shape
            N = b.shape[0]
            out = GpuArray.empty((M, N))
            if _matmul_backend == "cutlass" and _fp16_matmul:
                if isinstance(b, GpuArrayFP16):
                    _cutlass_lib.cutlass_gemm_nt_mix(a.ptr, b.ptr, out.ptr, M, K, N)
                else:
                    a16 = GpuArrayFP16.from_fp32(a)
                    b16 = GpuArrayFP16.from_fp32(b)
                    _cutlass_lib.cutlass_gemm_nt(a16.ptr, b16.ptr, out.ptr, M, K, N)
                    a16.free(); b16.free()
            elif isinstance(b, GpuArrayFP16):
                # Mixed: A(FP32) @ B(FP16)^T — only cast A
                _lib.cuda_matmul_2d_fp16mix_nt_dev(a.ptr, b.ptr, out.ptr, M, K, N)
            elif _fp16_matmul:
                _lib.cuda_matmul_2d_fp16_nt_dev(a.ptr, b.ptr, out.ptr, M, K, N)
            else:
                _lib.cuda_matmul_2d_nt_dev(a.ptr, b.ptr, out.ptr, M, K, N)
            return out
        if a.ndim == 3:
            batch, M, K = a.shape
            N = b.shape[1]
            out = GpuArray.empty((batch, M, N))
            _lib.cuda_matmul_batched_nt_dev(a.ptr, b.ptr, out.ptr, batch, M, K, N)
            return out
        if a.ndim == 4:
            s = a.shape
            batch = s[0] * s[1]
            M, K = s[2], s[3]
            N = b.shape[2]
            a3 = a.reshape(batch, M, K)
            b3 = b.reshape(batch, N, K)
            out = GpuArray.empty((batch, M, N))
            _lib.cuda_matmul_batched_nt_dev(a3.ptr, b3.ptr, out.ptr, batch, M, K, N)
            return out.reshape(s[0], s[1], M, N)
        raise ValueError(f"matmul_nt unsupported: {a.shape}")

    @staticmethod
    def matmul_tn(a, b):
        """C = A^T @ B. A stored as (K,M), B is (K,N), result (M,N)."""
        if a.ndim == 2:
            K, M = a.shape
            N = b.shape[1]
            out = GpuArray.empty((M, N))
            if _fp16_matmul:
                _lib.cuda_matmul_2d_fp16_tn_dev(a.ptr, b.ptr, out.ptr, M, K, N)
            else:
                _lib.cuda_matmul_2d_tn_dev(a.ptr, b.ptr, out.ptr, M, K, N)
            return out
        if a.ndim == 3:
            batch, K, M = a.shape
            N = b.shape[2]
            out = GpuArray.empty((batch, M, N))
            _lib.cuda_matmul_batched_tn_dev(a.ptr, b.ptr, out.ptr, batch, M, K, N)
            return out
        if a.ndim == 4:
            s = a.shape
            batch = s[0] * s[1]
            K, M = s[2], s[3]
            N = b.shape[3]
            a3 = a.reshape(batch, K, M)
            b3 = b.reshape(batch, K, N)
            out = GpuArray.empty((batch, M, N))
            _lib.cuda_matmul_batched_tn_dev(a3.ptr, b3.ptr, out.ptr, batch, M, K, N)
            return out.reshape(s[0], s[1], M, N)
        raise ValueError(f"matmul_tn unsupported: {a.shape}")

    @staticmethod
    def matmul_tn_acc(a, b, c):
        """C += A^T @ B. Accumulates into existing C."""
        if a.ndim == 2:
            K, M = a.shape
            N = b.shape[1]
            if _matmul_backend == "cutlass" and _fp16_matmul:
                # Both A and B are FP32 activations/grads — cast via static workspace
                _cutlass_lib.cutlass_gemm_tn_acc_mix(a.ptr, b.ptr, c.ptr, M, K, N)
                return c
            if _fp16_matmul:
                _lib.cuda_matmul_2d_fp16_tn_acc_dev(a.ptr, b.ptr, c.ptr, M, K, N)
            else:
                _lib.cuda_matmul_2d_tn_acc_dev(a.ptr, b.ptr, c.ptr, M, K, N)
            return c
        raise ValueError(f"matmul_tn_acc unsupported: {a.shape}")

    @staticmethod
    def matmul_grad_scaled(a, b_fp16, scale):
        """C = A @ B for a small-magnitude FP32 gradient A and a pre-cast FP16
        weight B: A is cast as half(A * scale) and the GEMM alpha is 1/scale.

        scale must be a power of two with |A| * scale inside the FP16 range
        (LM-head backward: |grad_logits| <= 1/(B*S*accum), scale <= B*S*accum).
        Like matmul() with an FP16 B, this is an FP16 GEMM whatever
        _fp16_matmul says. Always cuBLAS (no CUTLASS variant). A B that is not
        FP16 takes the unscaled matmul()."""
        if not isinstance(b_fp16, GpuArrayFP16):
            return GpuOps.matmul(a, b_fp16)
        M, K = a.shape
        K2, N = b_fp16.shape
        assert K == K2
        out = GpuArray.empty((M, N))
        _lib.cuda_matmul_2d_fp16mix_scaled_dev(a.ptr, b_fp16.ptr, out.ptr, M, K, N,
                                               float(scale))
        return out

    @staticmethod
    def matmul_tn_acc_grad_scaled(a, b, c, scale):
        """C += A^T @ B with the gradient operand A cast as half(A * scale)
        and alpha = 1/scale; B is cast unscaled. scale as in
        matmul_grad_scaled. With _fp16_matmul=False this is the plain FP32
        accumulate and scale is ignored. Always cuBLAS (no CUTLASS variant)."""
        if a.ndim == 2:
            K, M = a.shape
            N = b.shape[1]
            if _fp16_matmul:
                _lib.cuda_matmul_2d_fp16_tn_acc_scaled_dev(a.ptr, b.ptr, c.ptr, M, K, N,
                                                           float(scale))
            else:
                _lib.cuda_matmul_2d_tn_acc_dev(a.ptr, b.ptr, c.ptr, M, K, N)
            return c
        raise ValueError(f"matmul_tn_acc_grad_scaled unsupported: {a.shape}")

    @staticmethod
    def matmul_tn_acc_bgrad(a, b, c, bgrad):
        """C += A^T @ B, bgrad = sum(B, axis=0). Fused via cuBLASLt BGRADB epilogue."""
        K, M = a.shape
        N = b.shape[1]
        _lib.cuda_matmul_tn_acc_bgrad_dev(a.ptr, b.ptr, c.ptr, bgrad.ptr, M, K, N)
        return c

    @staticmethod
    def matmul_nt_scaled(a, b, alpha):
        """C = alpha * (A @ B^T). Batched 3D only. Fuses matmul + scale."""
        batch, M, K = a.shape
        N = b.shape[1]
        out = GpuArray.empty((batch, M, N))
        _lib.cuda_matmul_batched_nt_scaled_dev(a.ptr, b.ptr, out.ptr, batch, M, K, N, alpha)
        return out

    @staticmethod
    def matmul_scaled(a, b, alpha):
        """C = alpha * (A @ B). Batched 3D only. Fuses matmul + scale."""
        batch, M, K = a.shape
        N = b.shape[2]
        out = GpuArray.empty((batch, M, N))
        _lib.cuda_matmul_batched_scaled_dev(a.ptr, b.ptr, out.ptr, batch, M, K, N, alpha)
        return out

    @staticmethod
    def matmul_tn_scaled(a, b, alpha):
        """C = alpha * (A^T @ B). Batched 3D only. Fuses matmul + scale."""
        batch, K, M = a.shape
        N = b.shape[2]
        out = GpuArray.empty((batch, M, N))
        _lib.cuda_matmul_batched_tn_scaled_dev(a.ptr, b.ptr, out.ptr, batch, M, K, N, alpha)
        return out

    @staticmethod
    def add(a, b):
        """Element-wise add, returns new GpuArray."""
        out = GpuArray.empty(a.shape)
        _lib.cuda_add_dev(a.ptr, b.ptr, out.ptr, a.size)
        return out

    @staticmethod
    def add_(a, b):
        """In-place add: a += b."""
        _lib.cuda_add_inplace_dev(a.ptr, b.ptr, a.size)
        return a

    @staticmethod
    def add_bias(x, bias):
        """Add bias to each row: x[i,:] += bias[:]."""
        rows = x.size // bias.size
        _lib.cuda_add_bias_dev(x.ptr, bias.ptr, rows, bias.size)
        return x

    @staticmethod
    def mul(a, b):
        """Element-wise multiply."""
        out = GpuArray.empty(a.shape)
        _lib.cuda_mul_dev(a.ptr, b.ptr, out.ptr, a.size)
        return out

    @staticmethod
    def scale(x, s):
        """In-place scale: x *= s."""
        _lib.cuda_scale_dev(x.ptr, s, x.size)
        return x

    @staticmethod
    def sub(a, b):
        """Element-wise subtract."""
        out = GpuArray.empty(a.shape)
        _lib.cuda_sub_dev(a.ptr, b.ptr, out.ptr, a.size)
        return out

    @staticmethod
    def gelu(x):
        out = GpuArray.empty(x.shape)
        _lib.cuda_gelu_dev(x.ptr, out.ptr, x.size)
        return out

    @staticmethod
    def gelu_backward(x, grad):
        out = GpuArray.empty(x.shape)
        _lib.cuda_gelu_backward_dev(x.ptr, grad.ptr, out.ptr, x.size)
        return out

    @staticmethod
    def softmax(x):
        """Softmax along last dim."""
        cols = x.shape[-1]
        rows = x.size // cols
        out = GpuArray.empty(x.shape)
        _lib.cuda_softmax_dev(x.ptr, out.ptr, rows, cols)
        return out

    @staticmethod
    def causal_softmax(scores, S):
        """Fused causal mask + softmax. scores: (BH*S, S) → probs: (BH*S, S).
        Applies causal mask and softmax in one pass without intermediate VRAM write."""
        total_rows = scores.shape[0]
        probs = GpuArray.empty(scores.shape)
        _lib.cuda_causal_softmax_dev(scores.ptr, probs.ptr, total_rows, S)
        return probs

    @staticmethod
    def softmax_backward(grad, probs):
        """Softmax backward: d_scores = probs * (grad - dot(grad, probs))."""
        cols = grad.shape[-1]
        rows = grad.size // cols
        out = GpuArray.empty(grad.shape)
        _lib.cuda_softmax_backward_dev(grad.ptr, probs.ptr, out.ptr, rows, cols)
        return out

    @staticmethod
    def layer_norm_forward(x, gamma, beta, eps=1e-5):
        """Returns (out, mean, rstd)."""
        D = x.shape[-1]
        outer = x.size // D
        out = GpuArray.empty(x.shape)
        mean = GpuArray.empty((outer,))
        rstd = GpuArray.empty((outer,))
        _lib.cuda_layer_norm_forward_dev(
            x.ptr, gamma.ptr, beta.ptr, out.ptr,
            mean.ptr, rstd.ptr, outer, D, eps)
        return out, mean, rstd

    @staticmethod
    def layer_norm_forward_fp16out(x, gamma, beta, eps=1e-5):
        """LayerNorm with dual output: FP32 (for backward) + FP16 (for matmul).
        Returns (out, out_h, mean, rstd).
        out is GpuArray FP32, out_h is GpuArrayFP16."""
        D = x.shape[-1]
        outer = x.size // D
        out = GpuArray.empty(x.shape)
        out_h = GpuArray.empty_fp16(outer * D)
        mean = GpuArray.empty((outer,))
        rstd = GpuArray.empty((outer,))
        _lib.cuda_layer_norm_forward_fp16out_dev(
            x.ptr, gamma.ptr, beta.ptr, out.ptr, out_h.ptr,
            mean.ptr, rstd.ptr, outer, D, eps)
        return out, out_h, mean, rstd

    @staticmethod
    def layer_norm_backward(grad_out, x, gamma, mean, rstd):
        """Returns (grad_x, grad_gamma, grad_beta)."""
        D = grad_out.shape[-1]
        outer = grad_out.size // D
        grad_x = GpuArray.empty(grad_out.shape)
        grad_gamma = GpuArray.zeros((D,))
        grad_beta = GpuArray.zeros((D,))
        _lib.cuda_layer_norm_backward_dev(
            grad_out.ptr, x.ptr, gamma.ptr, mean.ptr, rstd.ptr,
            grad_x.ptr, grad_gamma.ptr, grad_beta.ptr, outer, D)
        return grad_x, grad_gamma, grad_beta

    @staticmethod
    def layer_norm_backward_acc(grad_out, x, gamma, mean, rstd, d_gamma, d_beta):
        """Like layer_norm_backward but accumulates grad_gamma/grad_beta into existing buffers.
        Avoids temp allocation + add_inplace + free for each LN layer."""
        D = grad_out.shape[-1]
        outer = grad_out.size // D
        grad_x = GpuArray.empty(grad_out.shape)
        _lib.cuda_layer_norm_backward_dev(
            grad_out.ptr, x.ptr, gamma.ptr, mean.ptr, rstd.ptr,
            grad_x.ptr, d_gamma.ptr, d_beta.ptr, outer, D)
        return grad_x

    @staticmethod
    def layer_norm_backward_acc_residual(grad_out, x, gamma, mean, rstd,
                                          d_gamma, d_beta, grad_residual):
        """Fused LN backward + residual gradient add.
        Computes grad_x = LN_backward(grad_out) AND grad_residual += grad_x in one kernel.
        Eliminates a separate add_ kernel launch."""
        D = grad_out.shape[-1]
        outer = grad_out.size // D
        grad_x = GpuArray.empty(grad_out.shape)
        _lib.cuda_layer_norm_backward_residual_dev(
            grad_out.ptr, x.ptr, gamma.ptr, mean.ptr, rstd.ptr,
            grad_x.ptr, d_gamma.ptr, d_beta.ptr, grad_residual.ptr, outer, D)
        return grad_x

    @staticmethod
    def _ce_n_valid(N, n_valid):
        """Divisor of the cross-entropy mean: N unless the caller counted ignored rows."""
        if n_valid is None:
            return N
        n_valid = int(n_valid)
        if not 0 <= n_valid <= N:
            raise ValueError("cross_entropy: n_valid=%d is outside 0..N=%d" % (n_valid, N))
        return n_valid

    @staticmethod
    def cross_entropy(logits, targets, n_valid=None):
        """Returns (loss_scalar, grad_logits). logits: (N,V), targets: (N,) int32 on GPU.

        A row with target < 0 is ignored (loss 0, zero gradient row). The
        caller then passes n_valid = number of rows with target >= 0, counted
        on the host; loss and gradient are means over n_valid. Without
        ignored rows leave n_valid=None (= N)."""
        N, V = logits.shape
        n_valid = GpuOps._ce_n_valid(N, n_valid)
        grad = GpuArray.empty(logits.shape)
        loss_buf = GpuArray.empty((N,))
        loss = _lib.cuda_cross_entropy_forward_dev(
            logits.ptr, targets.ptr, grad.ptr, loss_buf.ptr, N, V, n_valid)
        loss_buf.free()
        return float(loss), grad

    @staticmethod
    def cross_entropy_async(logits, targets, n_valid=None):
        """Async CE: returns only grad. Loss stays on GPU — read with read_last_loss() after sync.
        Eliminates D2H sync barrier between forward and backward passes.
        n_valid: as in cross_entropy."""
        N, V = logits.shape
        n_valid = GpuOps._ce_n_valid(N, n_valid)
        grad = GpuArray.empty(logits.shape)
        loss_buf = GpuArray.empty((N,))
        _lib.cuda_cross_entropy_forward_dev_async(
            logits.ptr, targets.ptr, grad.ptr, loss_buf.ptr, N, V, n_valid)
        loss_buf.free()
        return grad

    @staticmethod
    def read_last_loss():
        """Read loss from last cross_entropy_async call. Must be called after sync()."""
        return float(_lib.cuda_read_last_loss())

    @staticmethod
    def read_last_grad_norm():
        """Read grad norm from last optimizer step. Must be called after sync()."""
        return float(_lib.cuda_read_last_grad_norm())

    @staticmethod
    def fused_lm_head_ce(x_2d, W_fp16, bias, targets, D, V):
        """Fused LM head + cross-entropy: logits = x @ W^T + bias → CE loss + grad_x.
        Never materializes the (BS, V) logits tensor.
        x_2d: (BS, D), W_fp16: GpuArrayFP16 (V, D), bias: (V,), targets: (BS,) int32.
        Returns (loss_scalar, grad_x: GpuArray (BS, D)).

        No ignore index here: a target < 0 raises ValueError (use
        cross_entropy(..., n_valid=) for packed-document targets)."""
        BS = x_2d.shape[0]
        _tg = np.empty((BS,), dtype=np.int32)
        _lib.cuda_memcpy_d2h(_tg.ctypes.data, targets.ptr, BS * 4)
        if int(_tg.min()) < 0:
            raise ValueError("fused_lm_head_ce: negative (ignored) targets are not supported")
        grad_x = GpuArray.empty((BS, D))
        loss = _lib.cuda_fused_lm_head_ce_dev(
            x_2d.ptr, W_fp16.ptr, bias.ptr, targets.ptr, grad_x.ptr,
            BS, D, V)
        return float(loss), grad_x

    @staticmethod
    def embedding_gather(weight, ids, batch_seq, d_model):
        """out[i] = weight[ids[i]]."""
        out = GpuArray.empty((batch_seq, d_model))
        _lib.cuda_embedding_gather_dev(weight.ptr, ids.ptr, out.ptr, batch_seq, d_model)
        return out

    @staticmethod
    def embedding_scatter_add(grad_weight, ids, grad_out, batch_seq, d_model):
        """grad_weight[ids[i]] += grad_out[i]."""
        _lib.cuda_embedding_scatter_add_dev(
            grad_weight.ptr, ids.ptr, grad_out.ptr, batch_seq, d_model)

    @staticmethod
    def pos_embedding_add(x, pos_weight, B, S, D):
        """x[b,s,:] += pos_weight[s,:]."""
        _lib.cuda_pos_embedding_add_dev(x.ptr, pos_weight.ptr, B, S, D)
        return x

    @staticmethod
    def masked_fill(x, S):
        """Apply causal mask to batched (total_rows, S) scores.
        Each block of S rows gets its own causal mask: x[i,j] = -1e9 where j > (i%S)."""
        total_rows = x.size // S
        _lib.cuda_masked_fill_dev(x.ptr, total_rows, S, -1e9)
        return x

    @staticmethod
    def dropout(x, rate, seed):
        """Returns (out, mask)."""
        out = GpuArray.empty(x.shape)
        mask = GpuArray.empty(x.shape)
        _lib.cuda_dropout_forward_dev(x.ptr, out.ptr, mask.ptr, rate, seed, x.size)
        return out, mask

    @staticmethod
    def sum_squares(x):
        """Sum of all x_i^2 (for gradient norm)."""
        return float(_lib.cuda_sum_squares_dev(x.ptr, x.size))

    @staticmethod
    def sum_axis01(x, D):
        """Sum over all dims except last: (..., D) -> (D,). Returns new zeroed+accumulated buffer."""
        BS = x.size // D
        out = GpuArray.zeros((D,))
        _lib.cuda_sum_axis01_dev(x.ptr, out.ptr, BS, D)
        return out

    @staticmethod
    def sum_axis01_acc(x, dst, D):
        """Sum over all dims except last, accumulate into existing dst buffer.
        dst must already be properly initialized (e.g. zeroed by optimizer)."""
        BS = x.size // D
        _lib.cuda_sum_axis01_dev(x.ptr, dst.ptr, BS, D)

    @staticmethod
    def sum_over_batch_acc(src, dst, B, S, D):
        """Sum (B,S,D) over batch dim, accumulate into first S*D of dst."""
        _lib.cuda_sum_over_batch_acc_dev(src.ptr, dst.ptr, B, S, D)

    @staticmethod
    def fused_residual_layernorm(x, residual, gamma, beta, eps=1e-5):
        """Fused: residual_out = x + residual; out = LN(residual_out).
        Returns (out, residual_out, mean, rstd)."""
        D = x.shape[-1]
        outer = x.size // D
        out = GpuArray.empty(x.shape)
        residual_out = GpuArray.empty(x.shape)
        mean = GpuArray.empty((outer,))
        rstd = GpuArray.empty((outer,))
        _lib.cuda_fused_residual_layernorm_dev(
            x.ptr, residual.ptr, gamma.ptr, beta.ptr,
            out.ptr, residual_out.ptr, mean.ptr, rstd.ptr,
            outer, D, eps)
        return out, residual_out, mean, rstd

    @staticmethod
    def fused_residual_layernorm_fp16out(x, residual, gamma, beta, eps=1e-5):
        """Fused: residual_out = x + residual; out = LN(residual_out).
        Dual output: FP32 (for backward) + FP16 (for matmul).
        Returns (out, out_h, residual_out, mean, rstd)."""
        D = x.shape[-1]
        outer = x.size // D
        out = GpuArray.empty(x.shape)
        out_h = GpuArray.empty_fp16(outer * D)
        residual_out = GpuArray.empty(x.shape)
        mean = GpuArray.empty((outer,))
        rstd = GpuArray.empty((outer,))
        _lib.cuda_fused_residual_layernorm_fp16out_dev(
            x.ptr, residual.ptr, gamma.ptr, beta.ptr,
            out.ptr, out_h.ptr, residual_out.ptr, mean.ptr, rstd.ptr,
            outer, D, eps)
        return out, out_h, residual_out, mean, rstd

    @staticmethod
    def adamw_update(param, grad, m, v, lr, beta1, beta2, eps, wd, bc1, bc2):
        """Fused AdamW update on GPU."""
        _lib.cuda_adamw_update_dev(
            param.ptr, grad.ptr, m.ptr, v.ptr,
            lr, beta1, beta2, eps, wd, bc1, bc2, param.size)

    @staticmethod
    def transpose_0213(x, B, dim1, dim2, dim3):
        """Transpose axes 1,2: (B, dim1, dim2, dim3) → (B, dim2, dim1, dim3).
        Used for attention head reshape: (B,S,H,dk) ↔ (B,H,S,dk)."""
        out = GpuArray.empty((B, dim2, dim1, dim3))
        _lib.cuda_transpose_0213_dev(x.ptr, out.ptr, B, dim1, dim2, dim3)
        return out

    @staticmethod
    def matmul_fp16(a, b):
        """FP16 matmul using tensor cores. Takes FP32 in/out, computes in FP16."""
        if a.ndim == 2 and b.ndim == 2:
            M, K = a.shape
            K2, N = b.shape
            assert K == K2
            out = GpuArray.empty((M, N))
            _lib.cuda_matmul_2d_fp16_dev(a.ptr, b.ptr, out.ptr, M, K, N)
            return out

        if a.ndim == 3 and b.ndim == 3:
            batch, M, K = a.shape
            _, K2, N = b.shape
            assert K == K2
            out = GpuArray.empty((batch, M, N))
            _lib.cuda_matmul_batched_fp16_dev(a.ptr, b.ptr, out.ptr, batch, M, K, N)
            return out

        if a.ndim == 4 and b.ndim == 4:
            s = a.shape
            batch = s[0] * s[1]
            M, K = s[2], s[3]
            N = b.shape[3]
            a3 = a.reshape(batch, M, K)
            b3 = b.reshape(batch, b.shape[2], N)
            out = GpuArray.empty((batch, M, N))
            _lib.cuda_matmul_batched_fp16_dev(a3.ptr, b3.ptr, out.ptr, batch, M, K, N)
            return out.reshape(s[0], s[1], M, N)

        raise ValueError(f"matmul_fp16 unsupported: {a.shape} @ {b.shape}")

    @staticmethod
    def scale_loss(grad, scale):
        """Scale gradient for mixed precision loss scaling."""
        _lib.cuda_scale_loss_dev(grad.ptr, scale, grad.size)
        return grad

    @staticmethod
    def has_inf_nan(x):
        """Check if any element is inf or nan."""
        return bool(_lib.cuda_check_inf_nan_dev(x.ptr, x.size))

    @staticmethod
    def set_math_mode(mode):
        """Set cuBLAS math mode: 0=default, 1=TF32, 2=pedantic."""
        _lib.cuda_set_math_mode(mode)

    @staticmethod
    def flash_attention_forward(Q, K, V, BH, S, dk, scale):
        """Flash attention forward: Q,K,V (BH,S,dk) → O (BH,S,dk), L (BH,S), M (BH,S).
        Tiled SRAM-resident computation with online softmax.
        Causal mask applied automatically. No S×S matrix ever touches VRAM."""
        O = GpuArray.empty((BH, S, dk))
        L = GpuArray.empty((BH, S))
        M = GpuArray.empty((BH, S))
        _lib.cuda_flash_attention_forward_dev(
            Q.ptr, K.ptr, V.ptr, O.ptr, L.ptr, M.ptr,
            BH, S, dk, scale)
        return O, L, M

    @staticmethod
    def wmma_flash_attention_forward(Q, K, V, BH, S, dk, scale, doc_ids=None, n_heads=1):
        """WMMA flash attention forward: tensor core 16×16×16 matmuls + SRAM-resident.
        Same interface as flash_attention_forward but uses tensor cores for Q@K^T and P@V.
        Requires dk=64 (4 WMMA tiles). Causal mask + online softmax in FP32.
        doc_ids: optional GpuArray (B*S,) int32 for packed sequence masking."""
        O = GpuArray.empty((BH, S, dk))
        L = GpuArray.empty((BH, S))
        M = GpuArray.empty((BH, S))
        doc_ptr = doc_ids.ptr if doc_ids is not None else None
        _lib.cuda_wmma_flash_attention_forward_dev(
            Q.ptr, K.ptr, V.ptr, O.ptr, L.ptr, M.ptr,
            doc_ptr, BH, S, dk, scale, n_heads)
        return O, L, M

    @staticmethod
    def flash_attention_backward(Q, K, V, O, dO, L, M, BH, S, dk, scale):
        """Flash attention backward: recomputes attention tiles in SRAM.
        Returns (dQ, dK, dV). No S×S matrix materialized."""
        dQ = GpuArray.zeros((BH, S, dk))
        dK = GpuArray.zeros((BH, S, dk))
        dV = GpuArray.zeros((BH, S, dk))
        _lib.cuda_flash_attention_backward_dev(
            Q.ptr, K.ptr, V.ptr, O.ptr, dO.ptr, L.ptr, M.ptr,
            dQ.ptr, dK.ptr, dV.ptr, BH, S, dk, scale)
        return dQ, dK, dV

    @staticmethod
    def wmma_flash_attention_backward(Q, K, V, O, dO, L, M, BH, S, dk, scale, doc_ids=None, n_heads=1):
        """WMMA flash attention backward: tensor core 16×16×16 matmuls + SRAM-resident.
        Same interface as flash_attention_backward but uses tensor cores for all matmuls.
        doc_ids: optional GpuArray (B*S,) int32 for packed sequence masking."""
        dQ = GpuArray.zeros((BH, S, dk))
        dK = GpuArray.zeros((BH, S, dk))
        dV = GpuArray.zeros((BH, S, dk))
        doc_ptr = doc_ids.ptr if doc_ids is not None else None
        _lib.cuda_wmma_flash_attention_backward_dev(
            Q.ptr, K.ptr, V.ptr, O.ptr, dO.ptr, L.ptr, M.ptr,
            dQ.ptr, dK.ptr, dV.ptr, doc_ptr, BH, S, dk, scale, n_heads)
        return dQ, dK, dV

    @staticmethod
    def wmma_flash_attention_backward_fp16qkv(Q_h, K_h, V_h, O, dO, L, M, BH, S, dk, scale, doc_ids=None, n_heads=1):
        """WMMA flash attention backward with FP16 Q/K/V inputs.
        Reads Q/K/V directly as FP16, skipping 3 restore casts per layer.
        K/V tile loads are direct half→half copies (50% bandwidth savings)."""
        dQ = GpuArray.zeros((BH, S, dk))
        dK = GpuArray.zeros((BH, S, dk))
        dV = GpuArray.zeros((BH, S, dk))
        doc_ptr = doc_ids.ptr if doc_ids is not None else None
        _lib.cuda_wmma_flash_attention_backward_fp16qkv_dev(
            Q_h.ptr, K_h.ptr, V_h.ptr, O.ptr, dO.ptr, L.ptr, M.ptr,
            dQ.ptr, dK.ptr, dV.ptr, doc_ptr, BH, S, dk, scale, n_heads)
        return dQ, dK, dV

    @staticmethod
    def split_qkv(qkv_2d, BS, D):
        """Split packed (BS, 3D) into three contiguous (BS, D) arrays."""
        Q = GpuArray.empty((BS, D))
        K = GpuArray.empty((BS, D))
        V = GpuArray.empty((BS, D))
        _lib.cuda_split_qkv_dev(qkv_2d.ptr, Q.ptr, K.ptr, V.ptr, BS, D)
        return Q, K, V

    @staticmethod
    def concat_qkv(Q, K, V, BS, D):
        """Pack three (BS, D) arrays into one contiguous (BS, 3D)."""
        qkv = GpuArray.empty((BS, 3 * D))
        _lib.cuda_concat_qkv_dev(Q.ptr, K.ptr, V.ptr, qkv.ptr, BS, D)
        return qkv

    @staticmethod
    def split_qkv_transpose(qkv_2d, B, S, H, dk):
        """Fused split (BS,3D) → transpose → Q/K/V heads (B,H,S,dk). 4 kernels → 1."""
        D = H * dk
        Q_heads = GpuArray.empty((B, H, S, dk))
        K_heads = GpuArray.empty((B, H, S, dk))
        V_heads = GpuArray.empty((B, H, S, dk))
        _lib.cuda_split_qkv_transpose_dev(qkv_2d.ptr, Q_heads.ptr, K_heads.ptr, V_heads.ptr,
                                            B, S, H, dk)
        return Q_heads, K_heads, V_heads

    @staticmethod
    def split_qkv_transpose_fp16(qkv_h, B, S, H, dk):
        """FP16→FP16: split packed QKV and transpose heads. Zero-copy FP16 path."""
        Q_h = GpuArrayFP16.zeros((B, H, S, dk))
        K_h = GpuArrayFP16.zeros((B, H, S, dk))
        V_h = GpuArrayFP16.zeros((B, H, S, dk))
        _lib.cuda_split_qkv_transpose_fp16_dev(qkv_h.ptr, Q_h.ptr, K_h.ptr, V_h.ptr,
                                                B, S, H, dk)
        return Q_h, K_h, V_h

    @staticmethod
    def fused_bias_split_qkv_fp16(qkv_h, bias, B, S, H, dk):
        """Fused: read FP16 QKV, add bias, split+transpose → FP32 heads + FP16 cache. 1 kernel."""
        Q_fp32 = GpuArray.empty((B, H, S, dk))
        K_fp32 = GpuArray.empty((B, H, S, dk))
        V_fp32 = GpuArray.empty((B, H, S, dk))
        Q_fp16 = GpuArrayFP16.zeros((B, H, S, dk))
        K_fp16 = GpuArrayFP16.zeros((B, H, S, dk))
        V_fp16 = GpuArrayFP16.zeros((B, H, S, dk))
        _lib.cuda_fused_bias_split_qkv_fp16_dev(
            qkv_h.ptr, bias.ptr,
            Q_fp32.ptr, K_fp32.ptr, V_fp32.ptr,
            Q_fp16.ptr, K_fp16.ptr, V_fp16.ptr,
            B, S, H, dk)
        return Q_fp32, K_fp32, V_fp32, Q_fp16, K_fp16, V_fp16

    @staticmethod
    def transpose_concat_qkv(dQ_heads, dK_heads, dV_heads, B, S, H, dk):
        """Fused transpose + concat: dQ/dK/dV heads (B,H,S,dk) → dqkv (BS,3D). 4 kernels → 1."""
        D = H * dk
        BS = B * S
        dqkv = GpuArray.empty((BS, 3 * D))
        _lib.cuda_transpose_concat_qkv_dev(dQ_heads.ptr, dK_heads.ptr, dV_heads.ptr, dqkv.ptr,
                                             B, S, H, dk)
        return dqkv

    @staticmethod
    def fused_bias_gelu(x, bias, rows, D):
        """out = GELU(x + bias) — single kernel, no intermediate."""
        out = GpuArray.empty((rows, D))
        _lib.cuda_fused_bias_gelu_dev(x.ptr, bias.ptr, out.ptr, rows, D)
        return out

    @staticmethod
    def fused_bias_gelu_backward(x, bias, grad_out, rows, D):
        """grad_x = grad_out * d/dx[GELU(x + bias)] — single kernel."""
        grad_x = GpuArray.empty((rows, D))
        _lib.cuda_fused_bias_gelu_backward_dev(x.ptr, bias.ptr, grad_out.ptr,
                                                grad_x.ptr, rows, D)
        return grad_x

    @staticmethod
    def matmul_bias(a, b_fp16, bias):
        """C = A(FP32) @ B(FP16) + bias — fused via cuBLASLt epilogue.
        a: GpuArray (M, K), b_fp16: GpuArrayFP16 (K, N), bias: GpuArray (N,)."""
        # Note: Triton not used here — FP32→FP16 cast overhead negates speedup.
        # Use matmul_bias_fp16in with pre-cast FP16 input for Triton path.
        M, K = a.shape
        N = b_fp16.shape[1]
        out = GpuArray.empty((M, N))
        _lib.cuda_matmul_bias_fp16mix_dev(a.ptr, b_fp16.ptr, bias.ptr, out.ptr, M, K, N)
        return out

    @staticmethod
    def matmul_bias_fp16in(a_fp16, b_fp16, bias):
        """C = A(FP16) @ B(FP16) + bias — both inputs FP16, no FP32→FP16 cast.
        a_fp16: GpuArrayFP16 (M, K), b_fp16: GpuArrayFP16 (K, N), bias: GpuArray (N,)."""
        if _triton_enabled:
            return _triton_ops.matmul_fp16(a_fp16, b_fp16, bias)
        M, K = a_fp16.shape
        N = b_fp16.shape[1]
        out = GpuArray.empty((M, N))
        _lib.cuda_matmul_bias_fp16native_dev(a_fp16.ptr, b_fp16.ptr, bias.ptr, out.ptr, M, K, N)
        return out

    @staticmethod
    def matmul_bias_fp16out(a_fp16, b_fp16, bias):
        """C_h(FP16) = A(FP16) @ B(FP16) + bias — FP32 compute, FP16 output.
        Zero-copy: no cast overhead, halves activation memory."""
        M, K = a_fp16.shape
        N = b_fp16.shape[1]
        out_h = GpuArrayFP16.zeros((M, N))
        _lib.cuda_matmul_bias_fp16out_dev(a_fp16.ptr, b_fp16.ptr, bias.ptr, out_h.ptr, M, K, N)
        return out_h

    @staticmethod
    def matmul_fp16out(a_fp16, b_fp16):
        """C_h(FP16) = A(FP16) @ B(FP16) — no bias. For fused bias+split kernel."""
        M, K = a_fp16.shape
        N = b_fp16.shape[1]
        out_h = GpuArrayFP16.zeros((M, N))
        _lib.cuda_matmul_fp16out_dev(a_fp16.ptr, b_fp16.ptr, out_h.ptr, M, K, N)
        return out_h

    @staticmethod
    def matmul_bias_gelu_fp16out(a_fp16, b_fp16, bias):
        """C_h(FP16) = GELU(A(FP16) @ B(FP16) + bias) — FP16 out, pre_gelu(FP32) saved.
        Returns (hidden_h, pre_gelu) where hidden_h is FP16."""
        M, K = a_fp16.shape
        N = b_fp16.shape[1]
        hidden_h = GpuArrayFP16.zeros((M, N))
        pre_gelu = GpuArray.empty((M, N))
        _lib.cuda_matmul_bias_gelu_fp16out_dev(a_fp16.ptr, b_fp16.ptr, bias.ptr,
                                                hidden_h.ptr, pre_gelu.ptr, M, K, N)
        return hidden_h, pre_gelu

    @staticmethod
    def matmul_bias_residual(a, b_fp16, bias, residual, fp16_input=None):
        """D = A @ B + bias + residual — fused via CUTLASS EVT (single kernel).
        a: GpuArray (M, K) or None if fp16_input given,
        b_fp16: GpuArrayFP16 (K, N), bias: GpuArray (N,),
        residual: GpuArray (M, N).  Requires CUTLASS backend."""
        if fp16_input is not None:
            M, K = fp16_input.shape
            N = b_fp16.shape[1]
            out = GpuArray.empty((M, N))
            _cutlass_lib.cutlass_gemm_nn_bias_residual(
                fp16_input.ptr, b_fp16.ptr, bias.ptr, residual.ptr, out.ptr, M, K, N)
        else:
            M, K = a.shape
            N = b_fp16.shape[1]
            out = GpuArray.empty((M, N))
            _cutlass_lib.cutlass_gemm_nn_bias_residual_mix(
                a.ptr, b_fp16.ptr, bias.ptr, residual.ptr, out.ptr, M, K, N)
        return out

    @staticmethod
    def wmma_matmul(a_fp16, b_fp16):
        """C(FP32) = A(FP16) @ B(FP16) — custom WMMA tensor-core matmul.
        a_fp16: GpuArrayFP16 (M, K), b_fp16: GpuArrayFP16 (K, N)."""
        M, K = a_fp16.shape
        N = b_fp16.shape[1]
        out = GpuArray.empty((M, N))
        _lib.cuda_wmma_matmul_dev(a_fp16.ptr, b_fp16.ptr, out.ptr, M, K, N)
        return out

    @staticmethod
    def matmul_bias_nt(a, b_fp16, bias):
        """C = A(FP32) @ B(FP16)^T + bias — fused via cuBLASLt epilogue.
        a: GpuArray (M, K), b_fp16: GpuArrayFP16 (N, K), bias: GpuArray (N,)."""
        M, K = a.shape
        N = b_fp16.shape[0]
        out = GpuArray.empty((M, N))
        if _matmul_backend == "cutlass":
            _cutlass_lib.cutlass_gemm_nt_bias_mix(a.ptr, b_fp16.ptr, bias.ptr, out.ptr, M, K, N)
        else:
            _lib.cuda_matmul_bias_fp16mix_nt_dev(a.ptr, b_fp16.ptr, bias.ptr, out.ptr, M, K, N)
        return out

    @staticmethod
    def matmul_dgelu_nt(a, b_fp16, aux):
        """C = (A @ B^T) * GELU'(aux) — fused matmul_nt + gelu_backward via cuBLASLt DGELU epilogue.
        a: GpuArray (M, K), b_fp16: GpuArrayFP16 (N, K), aux: GpuArray (M, N) pre-GELU activations."""
        M, K = a.shape
        N = b_fp16.shape[0]
        out = GpuArray.empty((M, N))
        _lib.cuda_matmul_dgelu_fp16mix_nt_dev(a.ptr, b_fp16.ptr, aux.ptr, out.ptr, M, K, N)
        return out

    @staticmethod
    def ffn_backward(grad_2d, x_2d, hidden, hidden_pre, W2_fp16, W1_fp16,
                     dW2, db2, dW1, db1, D, d_ff):
        """Fused FFN backward: 6 operations in a single C call.
        dW2 += hidden^T @ grad, db2 += sum(grad), d_hidden_pre = DGELU(grad @ W2^T, hidden_pre),
        dW1 += x^T @ d_hidden_pre, db1 += sum(d_hidden_pre), grad_x = d_hidden_pre @ W1^T."""
        BS = grad_2d.size // D
        d_hidden_pre = GpuArray.empty((BS, d_ff))
        grad_x = GpuArray.empty((BS, D))
        _lib.cuda_ffn_backward_dev(
            grad_2d.ptr, x_2d.ptr, hidden.ptr, hidden_pre.ptr,
            W2_fp16.ptr, W1_fp16.ptr,
            dW2.ptr, db2.ptr, dW1.ptr, db1.ptr,
            d_hidden_pre.ptr, grad_x.ptr,
            BS, D, d_ff)
        return grad_x

    @staticmethod
    def attention_forward(x_2d, W_qkv_fp16, b_qkv, W_o_fp16, b_o,
                          B, S, H, dk, scale, doc_ids=None):
        """Fused attention forward: 7 operations in a single C call.
        QKV projection, split+transpose, Q@K^T scaled, causal_softmax,
        P@V, merge heads transpose, output projection.
        doc_ids: optional GpuArray (B*S,) int32 for packed sequence masking."""
        D = H * dk
        BS = B * S
        BH = B * H
        qkv_2d = GpuArray.empty((BS, 3 * D))
        Q_heads = GpuArray.empty((BH, S, dk))
        K_heads = GpuArray.empty((BH, S, dk))
        V_heads = GpuArray.empty((BH, S, dk))
        probs = GpuArray.empty((BH, S, S))
        merged = GpuArray.empty((BS, D))
        output = GpuArray.empty((BS, D))
        # Temps
        scores = GpuArray.empty((BH, S, S))
        attn_out = GpuArray.empty((BH, S, dk))
        doc_ids_ptr = doc_ids.ptr if doc_ids is not None else None
        _lib.cuda_attention_forward_dev(
            x_2d.ptr,
            W_qkv_fp16.ptr, b_qkv.ptr,
            W_o_fp16.ptr, b_o.ptr,
            qkv_2d.ptr, Q_heads.ptr, K_heads.ptr, V_heads.ptr,
            probs.ptr, merged.ptr, output.ptr,
            scores.ptr, attn_out.ptr,
            B, S, H, dk, scale,
            doc_ids_ptr)
        scores.free()
        attn_out.free()
        return output, qkv_2d, Q_heads, K_heads, V_heads, probs, merged

    @staticmethod
    def attention_forward_fp16in(x_2d_h, W_qkv_fp16, b_qkv, W_o_fp16, b_o,
                                  B, S, H, dk, scale, doc_ids=None):
        """Fused attention forward with FP16 input (from LN FP16 output).
        Eliminates _cast_A_only_fp16 in QKV projection matmul."""
        D = H * dk
        BS = B * S
        BH = B * H
        qkv_2d = GpuArray.empty((BS, 3 * D))
        Q_heads = GpuArray.empty((BH, S, dk))
        K_heads = GpuArray.empty((BH, S, dk))
        V_heads = GpuArray.empty((BH, S, dk))
        probs = GpuArray.empty((BH, S, S))
        merged = GpuArray.empty((BS, D))
        output = GpuArray.empty((BS, D))
        scores = GpuArray.empty((BH, S, S))
        attn_out = GpuArray.empty((BH, S, dk))
        doc_ids_ptr = doc_ids.ptr if doc_ids is not None else None
        _lib.cuda_attention_forward_fp16in_dev(
            x_2d_h.ptr,
            W_qkv_fp16.ptr, b_qkv.ptr,
            W_o_fp16.ptr, b_o.ptr,
            qkv_2d.ptr, Q_heads.ptr, K_heads.ptr, V_heads.ptr,
            probs.ptr, merged.ptr, output.ptr,
            scores.ptr, attn_out.ptr,
            B, S, H, dk, scale,
            doc_ids_ptr)
        scores.free()
        attn_out.free()
        return output, qkv_2d, Q_heads, K_heads, V_heads, probs, merged

    @staticmethod
    def ffn_forward(normed_2d, W1_fp16, b1, W2_fp16, b2, D, d_ff):
        """Fused FFN forward: 2 operations in a single C call.
        hidden = GELU(normed @ W1 + b1), output = hidden @ W2 + b2."""
        BS = normed_2d.size // D
        output = GpuArray.empty((BS, D))
        hidden = GpuArray.empty((BS, d_ff))
        hidden_pre = GpuArray.empty((BS, d_ff))
        _lib.cuda_ffn_forward_dev(
            normed_2d.ptr,
            W1_fp16.ptr, b1.ptr,
            W2_fp16.ptr, b2.ptr,
            output.ptr, hidden.ptr, hidden_pre.ptr,
            BS, D, d_ff)
        return output, hidden, hidden_pre

    @staticmethod
    def ffn_forward_fp16in(normed_2d_h, W1_fp16, b1, W2_fp16, b2, D, d_ff):
        """Fused FFN forward with FP16 input (from LN FP16 output).
        Eliminates _cast_A_only_fp16 in the first matmul (normed @ W1).
        When Triton is enabled: W1+GELU via Triton (fused, no intermediate write),
        W2 via cuBLAS mix (FP32 in, no cast overhead)."""
        BS = normed_2d_h.size // D  # size in halfs = outer*D
        if _triton_enabled:
            # Triton W1+GELU fused (FP16 native, no intermediate VRAM round-trip)
            normed_2d_h_2d = normed_2d_h.reshape(BS, D)
            hidden, hidden_pre = _triton_ops.matmul_bias_gelu_fp16(
                normed_2d_h_2d, W1_fp16, b1)
            # W2: cuBLAS mix path (FP32 hidden in) — no cast overhead
            output = GpuArray.empty((BS, D))
            _lib.cuda_matmul_bias_fp16mix_dev(
                hidden.ptr, W2_fp16.ptr, b2.ptr, output.ptr, BS, d_ff, D)
            return output, hidden, hidden_pre
        output = GpuArray.empty((BS, D))
        hidden = GpuArray.empty((BS, d_ff))
        hidden_pre = GpuArray.empty((BS, d_ff))
        _lib.cuda_ffn_forward_fp16in_dev(
            normed_2d_h.ptr,
            W1_fp16.ptr, b1.ptr,
            W2_fp16.ptr, b2.ptr,
            output.ptr, hidden.ptr, hidden_pre.ptr,
            BS, D, d_ff)
        return output, hidden, hidden_pre

    @staticmethod
    def ffn_forward_fp16hcache(normed_2d, W1_fp16, b1, W2_fp16, b2, D, d_ff):
        """FFN forward with FP16 hidden cache: casts hidden→FP16 for backward reuse.
        Returns (output, hidden, hidden_pre, hidden_h) where hidden_h is FP16."""
        BS = normed_2d.size // D
        output = GpuArray.empty((BS, D))
        hidden = GpuArray.empty((BS, d_ff))
        hidden_pre = GpuArray.empty((BS, d_ff))
        h_h_ptr = _pool.malloc(BS * d_ff * 2)  # FP16 = 2 bytes
        hidden_h = GpuArrayFP16(h_h_ptr, (BS, d_ff))
        _lib.cuda_ffn_forward_fp16hcache_dev(
            normed_2d.ptr,
            W1_fp16.ptr, b1.ptr,
            W2_fp16.ptr, b2.ptr,
            output.ptr, hidden.ptr, hidden_pre.ptr,
            BS, D, d_ff,
            hidden_h.ptr)
        return output, hidden, hidden_pre, hidden_h

    @staticmethod
    def ffn_forward_fp16in_fp16hcache(normed_2d_h, W1_fp16, b1, W2_fp16, b2, D, d_ff):
        """FFN forward with FP16 input + FP16 hidden cache.
        Returns (output, hidden, hidden_pre, hidden_h) where hidden_h is FP16."""
        BS = normed_2d_h.size // D
        output = GpuArray.empty((BS, D))
        hidden = GpuArray.empty((BS, d_ff))
        hidden_pre = GpuArray.empty((BS, d_ff))
        h_h_ptr = _pool.malloc(BS * d_ff * 2)  # FP16 = 2 bytes
        hidden_h = GpuArrayFP16(h_h_ptr, (BS, d_ff))
        _lib.cuda_ffn_forward_fp16in_fp16hcache_dev(
            normed_2d_h.ptr,
            W1_fp16.ptr, b1.ptr,
            W2_fp16.ptr, b2.ptr,
            output.ptr, hidden.ptr, hidden_pre.ptr,
            BS, D, d_ff,
            hidden_h.ptr)
        return output, hidden, hidden_pre, hidden_h

    @staticmethod
    def ffn_forward_fp16fullcache(normed_2d, W1_fp16, b1, W2_fp16, b2, D, d_ff):
        """FFN forward with FULL FP16 cache: casts BOTH hidden and hidden_pre to FP16.
        Returns (output, hidden_h, hidden_pre_h) — both FP16, FP32 temps freed internally."""
        BS = normed_2d.size // D
        output = GpuArray.empty((BS, D))
        hidden = GpuArray.empty((BS, d_ff))
        hidden_pre = GpuArray.empty((BS, d_ff))
        h_h_ptr = _pool.malloc(BS * d_ff * 2)
        hp_h_ptr = _pool.malloc(BS * d_ff * 2)
        hidden_h = GpuArrayFP16(h_h_ptr, (BS, d_ff))
        hidden_pre_h = GpuArrayFP16(hp_h_ptr, (BS, d_ff))
        _lib.cuda_ffn_forward_fp16fullcache_dev(
            normed_2d.ptr,
            W1_fp16.ptr, b1.ptr,
            W2_fp16.ptr, b2.ptr,
            output.ptr, hidden.ptr, hidden_pre.ptr,
            BS, D, d_ff,
            hidden_h.ptr, hidden_pre_h.ptr)
        # Free FP32 temps — only FP16 versions needed for cache
        hidden.free()
        hidden_pre.free()
        return output, hidden_h, hidden_pre_h

    @staticmethod
    def ffn_forward_fp16in_fp16fullcache(normed_2d_h, W1_fp16, b1, W2_fp16, b2, D, d_ff):
        """FFN forward with FP16 input + FULL FP16 cache.
        Returns (output, hidden_h, hidden_pre_h) — both FP16."""
        BS = normed_2d_h.size // D
        output = GpuArray.empty((BS, D))
        hidden = GpuArray.empty((BS, d_ff))
        hidden_pre = GpuArray.empty((BS, d_ff))
        h_h_ptr = _pool.malloc(BS * d_ff * 2)
        hp_h_ptr = _pool.malloc(BS * d_ff * 2)
        hidden_h = GpuArrayFP16(h_h_ptr, (BS, d_ff))
        hidden_pre_h = GpuArrayFP16(hp_h_ptr, (BS, d_ff))
        _lib.cuda_ffn_forward_fp16in_fp16fullcache_dev(
            normed_2d_h.ptr,
            W1_fp16.ptr, b1.ptr,
            W2_fp16.ptr, b2.ptr,
            output.ptr, hidden.ptr, hidden_pre.ptr,
            BS, D, d_ff,
            hidden_h.ptr, hidden_pre_h.ptr)
        hidden.free()
        hidden_pre.free()
        return output, hidden_h, hidden_pre_h

    @staticmethod
    def ffn_backward_fp16fullcache(grad_2d, x_2d, hidden_h, hidden_pre_h,
                                    W2_fp16, W1_fp16,
                                    dW2, db2, dW1, db1,
                                    D, d_ff, x_2d_h=None):
        """FFN backward with FULL FP16 cache — hidden_h and hidden_pre_h are FP16.
        Eliminates all standalone _restore_fp32() casts.
        hidden_pre_aux holds the FP32 hidden_pre for the cuBLASLt DGELU AUX input; it
        must be a buffer separate from d_hidden_pre_buf (the DGELU output), otherwise
        GELU' is read from overwritten memory (the FFN full-cache DGELU AUX alias bug)."""
        BS = grad_2d.size // D
        d_hidden_pre_buf = GpuArray.empty((BS, d_ff))
        hidden_pre_aux = GpuArray.empty((BS, d_ff))
        grad_x = GpuArray.empty((BS, D))
        _lib.cuda_ffn_backward_fp16fullcache_dev(
            grad_2d.ptr, x_2d.ptr,
            hidden_h.ptr, hidden_pre_h.ptr,
            W2_fp16.ptr, W1_fp16.ptr,
            dW2.ptr, db2.ptr, dW1.ptr, db1.ptr,
            d_hidden_pre_buf.ptr, grad_x.ptr,
            BS, D, d_ff,
            x_2d_h.ptr if x_2d_h is not None else None,
            hidden_pre_aux.ptr)
        d_hidden_pre_buf.free()
        hidden_pre_aux.free()
        return grad_x

    @staticmethod
    def enable_autotune():
        """Enable cuBLASLt algorithm autotuning. First call per shape benchmarks
        top heuristic algorithms; subsequent calls use cached winner."""
        _lib.cuda_enable_autotune()

    @staticmethod
    def attention_backward(grad_2d, x_2d, merged_2d,
                           W_o_fp16, W_qkv_fp16,
                           probs, Q_3d, K_3d, V_3d,
                           dW_o, db_o, dW_qkv, db_qkv,
                           B, S, H, dk, scale):
        """Fused attention backward: 13 operations in a single C call.
        Replaces dW_o/db_o accumulation, output projection backward,
        attention score backward (softmax, dQ, dK, dV), transpose+concat,
        dW_qkv/db_qkv accumulation, and grad_x computation."""
        D = H * dk
        BS = B * S
        BH = B * H
        # Temporary buffers
        d_merged = GpuArray.empty((BS, D))
        d_attn_out = GpuArray.empty((BH, S, dk))
        dV = GpuArray.empty((BH, S, dk))
        dP = GpuArray.empty((BH, S, S))
        dQ = GpuArray.empty((BH, S, dk))
        dK = GpuArray.empty((BH, S, dk))
        dqkv = GpuArray.empty((BS, 3 * D))
        grad_x = GpuArray.empty((BS, D))
        _lib.cuda_attention_backward_dev(
            grad_2d.ptr, x_2d.ptr, merged_2d.ptr,
            W_o_fp16.ptr, W_qkv_fp16.ptr,
            probs.ptr, Q_3d.ptr, K_3d.ptr, V_3d.ptr,
            dW_o.ptr, db_o.ptr, dW_qkv.ptr, db_qkv.ptr,
            grad_x.ptr,
            d_merged.ptr, d_attn_out.ptr,
            dV.ptr, dP.ptr, dQ.ptr, dK.ptr, dqkv.ptr,
            B, S, H, dk, scale)
        return grad_x

    @staticmethod
    def ffn_backward_fp16cache(grad_2d, x_2d, hidden, hidden_pre, W2_fp16, W1_fp16,
                               dW2, db2, dW1, db1, D, d_ff,
                               x_2d_h=None, hidden_h=None):
        """FFN backward with optional FP16-cached activations from forward.
        When x_2d_h/hidden_h are provided, skips corresponding FP32→FP16 casts."""
        BS = grad_2d.size // D
        d_hidden_pre = GpuArray.empty((BS, d_ff))
        grad_x = GpuArray.empty((BS, D))
        x_h_ptr = x_2d_h.ptr if x_2d_h is not None else None
        h_h_ptr = hidden_h.ptr if hidden_h is not None else None
        _lib.cuda_ffn_backward_fp16cache_dev(
            grad_2d.ptr, x_2d.ptr, hidden.ptr, hidden_pre.ptr,
            W2_fp16.ptr, W1_fp16.ptr,
            dW2.ptr, db2.ptr, dW1.ptr, db1.ptr,
            d_hidden_pre.ptr, grad_x.ptr,
            BS, D, d_ff,
            x_h_ptr, h_h_ptr)
        return grad_x

    @staticmethod
    def attention_backward_fp16cache(grad_2d, x_2d, merged_2d, W_o_fp16, W_qkv_fp16,
                                     probs, Q_3d, K_3d, V_3d,
                                     dW_o, db_o, dW_qkv, db_qkv,
                                     B, S, H, dk, scale,
                                     x_2d_h=None, merged_2d_h=None):
        """Attention backward with optional FP16-cached activations from forward.
        When x_2d_h/merged_2d_h are provided, skips corresponding FP32→FP16 casts."""
        D = H * dk
        BS = B * S
        BH = B * H
        d_merged = GpuArray.empty((BS, D))
        d_attn_out = GpuArray.empty((BH, S, dk))
        dV = GpuArray.empty((BH, S, dk))
        dP = GpuArray.empty((BH, S, S))
        dQ = GpuArray.empty((BH, S, dk))
        dK = GpuArray.empty((BH, S, dk))
        dqkv = GpuArray.empty((BS, 3 * D))
        grad_x = GpuArray.empty((BS, D))
        x_h_ptr = x_2d_h.ptr if x_2d_h is not None else None
        m_h_ptr = merged_2d_h.ptr if merged_2d_h is not None else None
        _lib.cuda_attention_backward_fp16cache_dev(
            grad_2d.ptr, x_2d.ptr, merged_2d.ptr,
            W_o_fp16.ptr, W_qkv_fp16.ptr,
            probs.ptr, Q_3d.ptr, K_3d.ptr, V_3d.ptr,
            dW_o.ptr, db_o.ptr, dW_qkv.ptr, db_qkv.ptr,
            grad_x.ptr,
            d_merged.ptr, d_attn_out.ptr,
            dV.ptr, dP.ptr, dQ.ptr, dK.ptr, dqkv.ptr,
            B, S, H, dk, scale,
            x_h_ptr, m_h_ptr)
        return grad_x

    @staticmethod
    def matmul_bias_gelu(a, b_fp16, bias):
        """C = GELU(A(FP32) @ B(FP16) + bias) — matmul + bias + GELU fused.
        Also returns pre_gelu buffer needed for backward.
        a: GpuArray (M, K), b_fp16: GpuArrayFP16 (K, N), bias: GpuArray (N,).
        Note: always uses cuBLASLt — CUTLASS fused GELU doesn't return pre_gelu
        needed for backward pass. cuBLASLt's GELU_AUX epilogue handles this."""
        M, K = a.shape
        N = b_fp16.shape[1]
        out = GpuArray.empty((M, N))
        pre_gelu = GpuArray.empty((M, N))
        _lib.cuda_matmul_bias_gelu_fp16mix_dev(a.ptr, b_fp16.ptr, bias.ptr, out.ptr,
                                                 pre_gelu.ptr, M, K, N)
        return out, pre_gelu

    @staticmethod
    def sync():
        _lib.cuda_sync()
        # One poll per step (this is the only sync point in the training loop),
        # so a swallowed async fault surfaces as an exception instead of letting
        # the run continue and print benchmark-shaped numbers.
        _buf = ctypes.create_string_buffer(512)
        code = _lib.cuda_last_error(_buf, 512)
        if code != 0:
            raise RuntimeError(
                f"CUDA error detected at sync (code {code}): "
                f"{_buf.value.decode('utf-8', 'replace')}")

    @staticmethod
    def create_stream():
        """Create a CUDA stream for all operations (required for graph capture)."""
        _lib.cuda_create_stream()

    @staticmethod
    def create_stream2():
        """Create secondary CUDA stream for pipelined optimizer."""
        _lib.cuda_create_stream2()

    @staticmethod
    def stream2_sync():
        """Synchronize secondary stream."""
        _lib.cuda_stream2_sync()

    @staticmethod
    def record_event():
        """Record event on main stream (for inter-stream sync)."""
        _lib.cuda_record_event()

    @staticmethod
    def stream2_wait_event():
        """Make stream2 wait for main stream's recorded event."""
        _lib.cuda_stream2_wait_event()

    @staticmethod
    def create_pipe_events(n):
        """Create N per-group events for optimizer-forward overlap."""
        _lib.cuda_create_pipe_events(n)

    @staticmethod
    def init_pipe_events():
        """Record all pipe events on stream1 so they start as 'completed'."""
        _lib.cuda_init_pipe_events()

    @staticmethod
    def record_event_stream2(idx):
        """Record event idx on stream2 (after optimizer group idx)."""
        _lib.cuda_record_event_stream2(idx)

    @staticmethod
    def stream1_wait_pipe_event(idx):
        """Make stream1 wait for pipe event idx (optimizer group done)."""
        _lib.cuda_stream1_wait_pipe_event(idx)

    @staticmethod
    def graph_begin_capture():
        """Start capturing all GPU ops into a CUDA graph."""
        _lib.cuda_graph_begin_capture()

    @staticmethod
    def graph_end_capture():
        """End capture and instantiate the graph for replay."""
        _lib.cuda_graph_end_capture()

    @staticmethod
    def graph_launch():
        """Replay the captured CUDA graph (single CPU→GPU dispatch)."""
        _lib.cuda_graph_launch()

    @staticmethod
    def graph_destroy():
        """Destroy the captured graph."""
        _lib.cuda_graph_destroy()

    @staticmethod
    def graph_is_captured():
        """Check if a graph has been captured."""
        return bool(_lib.cuda_graph_is_captured())


# Singleton ops instance
gpu = GpuOps()


def gpu_mem_info():
    """Return (free_gb, total_gb)."""
    free = _lib.cuda_mem_free() / (1024**3)
    total = _lib.cuda_mem_total() / (1024**3)
    return free, total
