"""
GPT Model — Persistent GPU implementation.

All weights, gradients, and activations stay on GPU memory.
Only loss values are copied back to CPU for logging.
Eliminates the per-operation CPU↔GPU transfer overhead.
"""

import math
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpu_array import GpuArray, GpuArrayFP16, gpu, _lib

# Attention mode: False = WMMA flash attention (tensor cores, no S×S matrix in VRAM). Default.
#                 True  = cuBLAS path that materialises the S×S attention matrix (debugging).
# training/train_gpt2_gpu.py sets this to False explicitly.
USE_CUBLAS_ATTENTION = False

# FP16 activation mode: True = LayerNorm outputs FP16, matmuls skip FP32→FP16 cast
# Eliminates cast overhead in attention QKV projection and FFN first matmul.
# Works with both cuBLAS and WMMA flash attention paths.
USE_FP16_ACTIVATIONS = True

# FP16 activation caching: store forward-pass activations in FP16 to halve cache VRAM.
# Cast back to FP32 on-the-fly in backward. Enables 2× larger batch sizes.
# Uses fused bias+split+QKV kernel for zero-copy FP16 path.
# Off by default — beneficial for Large (719M+) where VRAM is tight, hurts Small throughput.
FP16_CACHE = False


def _cache_fp16(tensor):
    """Cache an OWNED tensor as FP16 if FP16_CACHE is enabled.
    Skips views (tensors with _parent) to avoid ownership issues."""
    if (FP16_CACHE and tensor is not None
            and isinstance(tensor, GpuArray) and tensor._parent is None):
        return tensor.to_fp16(free_self=True)
    return tensor


def _restore_fp32(tensor):
    """Restore a cached tensor: convert back to FP32 if it's FP16."""
    if tensor is not None and isinstance(tensor, GpuArrayFP16):
        return tensor.to_fp32(free_self=True)
    return tensor


def _randn_gpu(shape, std=1.0):
    """Create random normal GPU array."""
    arr = (np.random.randn(*shape) * std).astype(np.float32)
    return GpuArray.from_numpy(arr)


def _xavier_gpu(shape):
    """Xavier uniform init on GPU."""
    fan_in = shape[0]
    fan_out = shape[1] if len(shape) >= 2 else 1
    limit = math.sqrt(6.0 / (fan_in + fan_out))
    arr = np.random.uniform(-limit, limit, size=shape).astype(np.float32)
    return GpuArray.from_numpy(arr)


class GpuEmbedding:
    def __init__(self, vocab_size, d_model, max_seq_len, dropout=0.1):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.dropout = dropout

        std = d_model ** -0.5
        self.token_weight = _randn_gpu([vocab_size, d_model], std=std)
        self.pos_weight = _randn_gpu([max_seq_len, d_model], std=0.02)
        # FP16 copy for LM head matmul (token_weight is used as weight-tied projection)
        self.token_weight_fp16 = GpuArrayFP16.from_fp32(self.token_weight)
        self.d_token_weight = GpuArray.zeros([vocab_size, d_model])
        self.d_pos_weight = GpuArray.zeros([max_seq_len, d_model])
        self._cache = None
        self._rng_counter = 0

    def parameters(self):
        return [
            (self.token_weight, self.d_token_weight),
            (self.pos_weight, self.d_pos_weight),
        ]

    def forward(self, token_ids_gpu, B, S, training=True, pos_ids=None):
        """token_ids_gpu: GpuArray of int32 (B*S,)
        pos_ids: optional GpuArray of int32 (B*S,), the position of each token
        inside its own document (packed documents). The caller owns it and
        frees it after backward. None = positions 0..S-1 in every row."""
        D = self.d_model
        # Gather token embeddings
        output = gpu.embedding_gather(self.token_weight, token_ids_gpu, B * S, D)
        output = output.reshape(B, S, D)
        # Add positional embeddings
        if pos_ids is None:
            gpu.pos_embedding_add(output, self.pos_weight, B, S, D)
        else:
            pos_emb = gpu.embedding_gather(self.pos_weight, pos_ids, B * S, D)
            gpu.add_(output, pos_emb)
            pos_emb.free()

        if training and self.dropout > 0:
            self._rng_counter += 1
            output, drop_mask = gpu.dropout(output, self.dropout, self._rng_counter)
            self._cache = (token_ids_gpu, B, S, drop_mask)
        else:
            self._cache = (token_ids_gpu, B, S, None)
        self._pos_ids = pos_ids
        return output

    def backward(self, grad_out):
        token_ids_gpu, B, S, drop_mask = self._cache
        pos_ids = getattr(self, "_pos_ids", None)
        self._pos_ids = None
        D = self.d_model
        if drop_mask is not None:
            grad_out = gpu.mul(grad_out, drop_mask)
        # Scatter-add to token embedding grads
        grad_flat = grad_out.reshape(B * S, D)
        gpu.embedding_scatter_add(self.d_token_weight, token_ids_gpu, grad_flat, B * S, D)
        # Sum grad_out over batch: (B, S, D) → accumulate into d_pos_weight (S, D)
        # d_pos_weight is (max_seq_len, D), we add to first S rows
        if pos_ids is None:
            gpu.sum_over_batch_acc(grad_out, self.d_pos_weight, B, S, D)
        else:
            gpu.embedding_scatter_add(self.d_pos_weight, pos_ids, grad_flat, B * S, D)
        # Free cached activations
        if drop_mask is not None:
            drop_mask.free()
        self._cache = None


class GpuLayerNorm:
    def __init__(self, d_model, eps=1e-5):
        self.d_model = d_model
        self.eps = eps
        self.gamma = GpuArray.from_numpy(np.ones(d_model, dtype=np.float32))
        self.beta = GpuArray.from_numpy(np.zeros(d_model, dtype=np.float32))
        self.d_gamma = GpuArray.zeros((d_model,))
        self.d_beta = GpuArray.zeros((d_model,))
        self._cache = None

    def parameters(self):
        return [(self.gamma, self.d_gamma), (self.beta, self.d_beta)]

    def forward(self, x, fp16_out=False):
        if fp16_out:
            out, out_h, mean, rstd = gpu.layer_norm_forward_fp16out(x, self.gamma, self.beta, self.eps)
            self._cache = (x, mean, rstd)
            return out, out_h  # FP32 for backward cache, FP16 for matmul
        out, mean, rstd = gpu.layer_norm_forward(x, self.gamma, self.beta, self.eps)
        self._cache = (x, mean, rstd)
        return out

    def backward(self, grad_out):
        x, mean, rstd = self._cache
        # Accumulate gamma/beta grads directly — no temp alloc + add_ + free
        grad_x = gpu.layer_norm_backward_acc(grad_out, x, self.gamma, mean, rstd,
                                              self.d_gamma, self.d_beta)
        # Free LN stats (x belongs to caller, don't free it)
        mean.free()
        rstd.free()
        self._cache = None
        return grad_x


class GpuMultiHeadAttention:
    def __init__(self, d_model, n_heads, dropout=0.0, n_layers=1):
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.dropout = dropout
        self._rng_counter = 0

        D = d_model
        # Packed QKV projection: single (D, 3D) weight instead of 3 × (D, D)
        self.W_qkv = _xavier_gpu([D, 3 * D])
        self.b_qkv = GpuArray.zeros((3 * D,))
        # GPT-2 residual scaling: W_o goes into residual stream → scale by 1/sqrt(2*n_layers)
        self.W_o = _randn_gpu([D, D], std=0.02 / math.sqrt(2 * n_layers))
        self.b_o = GpuArray.zeros((D,))

        # FP16 weight copies (pre-cast, updated once per optimizer step)
        self.W_qkv_fp16 = GpuArrayFP16.from_fp32(self.W_qkv)
        self.W_o_fp16 = GpuArrayFP16.from_fp32(self.W_o)

        self.dW_qkv = GpuArray.zeros([D, 3 * D])
        self.db_qkv = GpuArray.zeros((3 * D,))
        self.dW_o = GpuArray.zeros([D, D])
        self.db_o = GpuArray.zeros((D,))
        self._cache = None

    def parameters(self):
        return [
            (self.W_qkv, self.dW_qkv), (self.b_qkv, self.db_qkv),
            (self.W_o, self.dW_o), (self.b_o, self.db_o),
        ]

    def forward(self, x, mask_S, training=True, doc_ids=None, fp16_input=None):
        """
        x: GpuArray (B, S, D) — used for shape info and backward cache
        mask_S: int — sequence length for causal mask
        doc_ids: optional GpuArray (B*S,) int32 for packed sequence masking
        fp16_input: optional GpuArrayFP16 — FP16 normed input (skip cast if provided)

        Uses packed QKV projection (1 matmul instead of 3) + Flash Attention.
        """
        B, S, D = x.shape
        H = self.n_heads
        dk = self.d_k
        scale = 1.0 / math.sqrt(dk)
        BH = B * H
        BS = B * S

        if USE_CUBLAS_ATTENTION:
            if fp16_input is not None:
                # FP16-native path — input already FP16 from LayerNorm
                output, qkv_2d, Q_heads, K_heads, V_heads, probs, merged = \
                    gpu.attention_forward_fp16in(fp16_input, self.W_qkv_fp16, self.b_qkv,
                                                 self.W_o_fp16, self.b_o,
                                                 B, S, H, dk, scale, doc_ids=doc_ids)
                # Keep fp16_input alive for backward (skip x_2d cast)
            else:
                # Standard FP32 path
                x_2d = x.reshape(BS, D)
                output, qkv_2d, Q_heads, K_heads, V_heads, probs, merged = \
                    gpu.attention_forward(x_2d, self.W_qkv_fp16, self.b_qkv,
                                          self.W_o_fp16, self.b_o,
                                          B, S, H, dk, scale, doc_ids=doc_ids)

            self._cache = (_cache_fp16(x), _cache_fp16(Q_heads), _cache_fp16(K_heads),
                           _cache_fp16(V_heads), _cache_fp16(probs), None, None,
                           _cache_fp16(merged), _cache_fp16(qkv_2d),
                           training, B, S, H, dk, fp16_input, doc_ids)
            return output.reshape(B, S, D)
        else:
            # Non-fused path: separate QKV + WMMA Flash Attention
            if FP16_CACHE and fp16_input is not None:
                # Zero-copy FP16 path: matmul FP16 out (no bias), then fused bias+split+transpose
                qkv_h = gpu.matmul_fp16out(fp16_input, self.W_qkv_fp16)
                # 1 kernel: add bias + split + transpose → FP32 heads + FP16 cache
                Q_fp32, K_fp32, V_fp32, Q_h, K_h, V_h = gpu.fused_bias_split_qkv_fp16(
                    qkv_h, self.b_qkv, B, S, H, dk)

                Q_3d = Q_fp32.reshape(BH, S, dk)
                K_3d = K_fp32.reshape(BH, S, dk)
                V_3d = V_fp32.reshape(BH, S, dk)
                fa_O, fa_L, fa_M = gpu.wmma_flash_attention_forward(
                    Q_3d, K_3d, V_3d, BH, S, dk, scale,
                    doc_ids=doc_ids, n_heads=H)
                Q_fp32.free(); K_fp32.free(); V_fp32.free()

                attn_out_4d = fa_O.reshape(B, H, S, dk)
                merged_4d = gpu.transpose_0213(attn_out_4d, B, H, S, dk)
                merged = merged_4d.reshape(BS, D)

                output_2d = gpu.matmul_bias(merged, self.W_o_fp16, self.b_o)
                output = output_2d.reshape(B, S, D)

                # Q_h/K_h/V_h already FP16 from fused kernel (zero-cost cache).
                # Keep fa_O and merged as FP32 — avoids 4 expensive cast kernels per layer.
                # VRAM cost: ~756 MB more for 36 layers, but eliminates ~5ms cast overhead.
                self._cache = (x, Q_h, K_h, V_h, fa_O, fa_L, fa_M,
                               merged, qkv_h,
                               training, B, S, H, dk, fp16_input, doc_ids)
                return output

            if fp16_input is not None:
                # FP16-native path — input already FP16 from LayerNorm, skip cast
                qkv_2d = gpu.matmul_bias_fp16in(fp16_input, self.W_qkv_fp16, self.b_qkv)
            else:
                x_2d = x.reshape(BS, D)
                qkv_2d = gpu.matmul_bias(x_2d, self.W_qkv_fp16, self.b_qkv)
            Q_heads, K_heads, V_heads = gpu.split_qkv_transpose(qkv_2d, B, S, H, dk)

            Q_3d = Q_heads.reshape(BH, S, dk)
            K_3d = K_heads.reshape(BH, S, dk)
            V_3d = V_heads.reshape(BH, S, dk)
            fa_O, fa_L, fa_M = gpu.wmma_flash_attention_forward(
                Q_3d, K_3d, V_3d, BH, S, dk, scale,
                doc_ids=doc_ids, n_heads=H)

            # Merge heads: (BH,S,dk) → (B,H,S,dk) → (B,S,H,dk) → (B*S,D)
            attn_out_4d = fa_O.reshape(B, H, S, dk)
            merged_4d = gpu.transpose_0213(attn_out_4d, B, H, S, dk)
            merged = merged_4d.reshape(BS, D)

            # Output projection — fused matmul + bias via cuBLASLt epilogue
            output_2d = gpu.matmul_bias(merged, self.W_o_fp16, self.b_o)
            output = output_2d.reshape(B, S, D)

            self._cache = (x, Q_heads, K_heads, V_heads, fa_O, fa_L, fa_M,
                           merged, qkv_2d, training, B, S, H, dk, fp16_input, doc_ids)
            return output

    def backward(self, grad_out):
        (x_c, Q_heads_c, K_heads_c, V_heads_c, fa_O_c, fa_L, fa_M,
         merged_c, qkv_2d_c, training, B, S, H, dk, fp16_input, doc_ids) = self._cache
        D = self.d_model
        scale = 1.0 / math.sqrt(dk)
        BH = B * H
        BS = B * S
        grad_2d = grad_out.reshape(BS, D)

        # Check if Q/K/V are natively FP16 (from fused_bias_split_qkv_fp16)
        qkv_fp16_native = isinstance(Q_heads_c, GpuArrayFP16) and isinstance(K_heads_c, GpuArrayFP16)

        if USE_CUBLAS_ATTENTION:
            x = _restore_fp32(x_c)
            Q_heads = _restore_fp32(Q_heads_c)
            K_heads = _restore_fp32(K_heads_c)
            V_heads = _restore_fp32(V_heads_c)
            fa_O = _restore_fp32(fa_O_c)
            merged = _restore_fp32(merged_c)
            merged_2d = merged.reshape(BS, D)
            probs = fa_O.reshape(BH, S, S)
            if fp16_input is not None:
                grad_x = gpu.attention_backward_fp16cache(
                    grad_2d, x.reshape(BS, D), merged_2d,
                    self.W_o_fp16, self.W_qkv_fp16,
                    probs, Q_heads.reshape(BH, S, dk),
                    K_heads.reshape(BH, S, dk), V_heads.reshape(BH, S, dk),
                    self.dW_o, self.db_o, self.dW_qkv, self.db_qkv,
                    B, S, H, dk, scale,
                    x_2d_h=fp16_input)
                fp16_input.free()
            else:
                grad_x = gpu.attention_backward(
                    grad_2d, x.reshape(BS, D), merged_2d,
                    self.W_o_fp16, self.W_qkv_fp16,
                    probs, Q_heads.reshape(BH, S, dk),
                    K_heads.reshape(BH, S, dk), V_heads.reshape(BH, S, dk),
                    self.dW_o, self.db_o, self.dW_qkv, self.db_qkv,
                    B, S, H, dk, scale)
        else:
            x = _restore_fp32(x_c)
            fa_O = _restore_fp32(fa_O_c)
            merged = _restore_fp32(merged_c)
            merged_2d = merged.reshape(BS, D)

            # Output projection backward
            gpu.matmul_tn_acc(merged_2d, grad_2d, self.dW_o)
            gpu.sum_axis01_acc(grad_2d, self.db_o, D)
            d_merged = gpu.matmul_nt(grad_2d, self.W_o_fp16)
            d_attn_out = gpu.transpose_0213(d_merged.reshape(B, S, H, dk), B, S, H, dk)
            d_merged.free()

            dO_3d = d_attn_out.reshape(BH, S, dk)

            if qkv_fp16_native:
                # FP16 Q/K/V path — skip 3 restore casts, read FP16 directly in WMMA kernel
                Q_h_3d = Q_heads_c.reshape(BH, S, dk)
                K_h_3d = K_heads_c.reshape(BH, S, dk)
                V_h_3d = V_heads_c.reshape(BH, S, dk)
                d_Q_heads, d_K_heads, d_V_heads = gpu.wmma_flash_attention_backward_fp16qkv(
                    Q_h_3d, K_h_3d, V_h_3d, fa_O, dO_3d, fa_L, fa_M, BH, S, dk, scale,
                    doc_ids=doc_ids, n_heads=H)
            else:
                Q_heads = _restore_fp32(Q_heads_c)
                K_heads = _restore_fp32(K_heads_c)
                V_heads = _restore_fp32(V_heads_c)
                d_Q_heads, d_K_heads, d_V_heads = gpu.wmma_flash_attention_backward(
                    Q_heads.reshape(BH, S, dk), K_heads.reshape(BH, S, dk),
                    V_heads.reshape(BH, S, dk), fa_O, dO_3d, fa_L, fa_M, BH, S, dk, scale,
                    doc_ids=doc_ids, n_heads=H)
                Q_heads.free(); K_heads.free(); V_heads.free()
            d_attn_out.free()

            dqkv_2d = gpu.transpose_concat_qkv(d_Q_heads, d_K_heads, d_V_heads, B, S, H, dk)
            d_Q_heads.free()
            d_K_heads.free()
            d_V_heads.free()

            x_2d = x.reshape(BS, D)
            gpu.matmul_tn_acc(x_2d, dqkv_2d, self.dW_qkv)
            gpu.sum_axis01_acc(dqkv_2d, self.db_qkv, 3 * D)
            grad_x = gpu.matmul_nt(dqkv_2d, self.W_qkv_fp16)
            dqkv_2d.free()
            if fp16_input is not None:
                fp16_input.free()

        # Free cached tensors
        if merged._parent is not None:
            merged._parent.free()
        else:
            merged.free()

        if qkv_fp16_native:
            Q_heads_c.free(); K_heads_c.free(); V_heads_c.free()
        else:
            if not USE_CUBLAS_ATTENTION:
                pass  # already freed above
            else:
                Q_heads.free(); K_heads.free(); V_heads.free()
        fa_O.free()
        if fa_L is not None: fa_L.free()
        if fa_M is not None: fa_M.free()
        # qkv_2d: skip restore if FP16 (only freed, never used)
        qkv_2d = qkv_2d_c if isinstance(qkv_2d_c, GpuArrayFP16) else _restore_fp32(qkv_2d_c)
        qkv_2d.free()

        self._cache = None
        return grad_x.reshape(B, S, D)


class GpuFeedForward:
    def __init__(self, d_model, d_ff, dropout=0.0, recompute=False, n_layers=1):
        self.d_model = d_model
        self.d_ff = d_ff
        self.dropout = dropout
        self.recompute = recompute
        self._rng_counter = 0

        self.W1 = _xavier_gpu([d_model, d_ff])
        self.b1 = GpuArray.zeros((d_ff,))
        # GPT-2 residual scaling: W2 goes into residual stream → scale by 1/sqrt(2*n_layers)
        self.W2 = _randn_gpu([d_ff, d_model], std=0.02 / math.sqrt(2 * n_layers))
        self.b2 = GpuArray.zeros((d_model,))

        # FP16 weight copies (pre-cast, updated once per optimizer step)
        self.W1_fp16 = GpuArrayFP16.from_fp32(self.W1)
        self.W2_fp16 = GpuArrayFP16.from_fp32(self.W2)

        self.dW1 = GpuArray.zeros([d_model, d_ff])
        self.db1 = GpuArray.zeros((d_ff,))
        self.dW2 = GpuArray.zeros([d_ff, d_model])
        self.db2 = GpuArray.zeros((d_model,))
        self._cache = None

    def parameters(self):
        return [
            (self.W1, self.dW1), (self.b1, self.db1),
            (self.W2, self.dW2), (self.b2, self.db2),
        ]

    def forward(self, x, training=True, fp16_input=None):
        B, S, D = x.shape
        BS = B * S
        x_2d = x.reshape(BS, D)

        if self.dropout == 0 or not training:
            if FP16_CACHE and training and not self.recompute:
                # Full FP16 cache path — casts hidden+hidden_pre to FP16 inside C,
                # eliminates standalone _cache_fp16() calls (saves ~170μs/layer)
                if fp16_input is not None:
                    output, hidden_h, hidden_pre_h = gpu.ffn_forward_fp16in_fp16fullcache(
                        fp16_input, self.W1_fp16, self.b1,
                        self.W2_fp16, self.b2, D, self.d_ff)
                else:
                    output, hidden_h, hidden_pre_h = gpu.ffn_forward_fp16fullcache(
                        x_2d, self.W1_fp16, self.b1,
                        self.W2_fp16, self.b2, D, self.d_ff)
                self._cache = (x_2d, hidden_pre_h, None,
                               None, None, training, B, S, fp16_input, hidden_h)
                return output.reshape(B, S, self.d_model)

            if fp16_input is not None:
                # FP16-native path — input already FP16 from LayerNorm
                output, hidden, hidden_pre = gpu.ffn_forward_fp16in(
                    fp16_input, self.W1_fp16, self.b1,
                    self.W2_fp16, self.b2, D, self.d_ff)
                # Keep fp16_input alive for backward (skip x_2d cast)
            else:
                # Standard FP32 fused path
                output, hidden, hidden_pre = gpu.ffn_forward(
                    x_2d, self.W1_fp16, self.b1,
                    self.W2_fp16, self.b2, D, self.d_ff)
            if self.recompute and training:
                hidden.free()
                hidden_pre.free()
                if fp16_input is not None:
                    fp16_input.free()
                self._cache = (x_2d, None, None, None, None, training, B, S, None, None)
            else:
                self._cache = (x_2d, _cache_fp16(hidden_pre), _cache_fp16(hidden),
                               None, None, training, B, S, fp16_input, None)
            return output.reshape(B, S, self.d_model)
        else:
            # Non-fused path with dropout (no hidden cache — dropout breaks fused path)
            hidden, hidden_pre = gpu.matmul_bias_gelu(x_2d, self.W1_fp16, self.b1)
            self._rng_counter += 1
            hidden, drop_mask1 = gpu.dropout(hidden, self.dropout, self._rng_counter)
            output = gpu.matmul_bias(hidden, self.W2_fp16, self.b2)
            self._rng_counter += 1
            output, drop_mask2 = gpu.dropout(output, self.dropout, self._rng_counter)
            self._cache = (x_2d, _cache_fp16(hidden_pre), _cache_fp16(hidden),
                           drop_mask1, drop_mask2, training, B, S, None, None)
            return output.reshape(B, S, self.d_model)

    def backward(self, grad_out):
        x_2d, hidden_pre_c, hidden_c, drop_mask1, drop_mask2, training, B, S, fp16_input, hidden_h = self._cache
        D = self.d_model
        grad_2d = grad_out.reshape(B * S, D)

        # Full FP16 cache path — hidden_h and hidden_pre_c are both FP16
        # Skip _restore_fp32() entirely, pass FP16 directly to backward
        if hidden_h is not None and hidden_c is None and isinstance(hidden_pre_c, GpuArrayFP16):
            x_h = fp16_input if fp16_input is not None else None
            grad_x = gpu.ffn_backward_fp16fullcache(
                grad_2d, x_2d, hidden_h, hidden_pre_c,
                self.W2_fp16, self.W1_fp16,
                self.dW2, self.db2, self.dW1, self.db1,
                D, self.d_ff, x_2d_h=x_h)
            if fp16_input is not None:
                fp16_input.free()
            hidden_h.free()
            hidden_pre_c.free()
            self._cache = None
            return grad_x.reshape(B, S, D)

        hidden_pre = _restore_fp32(hidden_pre_c)
        hidden = _restore_fp32(hidden_c)

        # Recompute FFN activations if they were freed in forward
        if hidden is None and hidden_pre is None and self.recompute:
            _, hidden, hidden_pre = gpu.ffn_forward(
                x_2d, self.W1_fp16, self.b1,
                self.W2_fp16, self.b2, D, self.d_ff)
            _.free()  # discard recomputed output

        if training and self.dropout > 0 and drop_mask2 is not None:
            grad_2d_new = gpu.mul(grad_2d, drop_mask2)
            grad_2d = grad_2d_new

        if training and self.dropout > 0 and drop_mask1 is not None:
            # Dropout path: can't use fused FFN backward (dropout between matmul and GELU')
            gpu.matmul_tn_acc(hidden, grad_2d, self.dW2)
            gpu.sum_axis01_acc(grad_2d, self.db2, D)
            d_hidden = gpu.matmul_nt(grad_2d, self.W2_fp16)
            if drop_mask2 is not None:
                grad_2d_new.free()
            d_hidden_new = gpu.mul(d_hidden, drop_mask1)
            d_hidden.free()
            d_hidden_pre = gpu.gelu_backward(hidden_pre, d_hidden_new)
            d_hidden_new.free()
            gpu.matmul_tn_acc(x_2d, d_hidden_pre, self.dW1)
            gpu.sum_axis01_acc(d_hidden_pre, self.db1, self.d_ff)
            grad_x = gpu.matmul_nt(d_hidden_pre, self.W1_fp16)
            d_hidden_pre.free()
            if fp16_input is not None:
                fp16_input.free()
            if hidden_h is not None:
                hidden_h.free()
        else:
            # Fused FFN backward with optional FP16-cached activations
            if drop_mask2 is not None:
                grad_2d_new.free()
            x_h = fp16_input if fp16_input is not None else None
            h_h = hidden_h if hidden_h is not None else None
            if x_h is not None or h_h is not None:
                grad_x = gpu.ffn_backward_fp16cache(grad_2d, x_2d, hidden, hidden_pre,
                                                     self.W2_fp16, self.W1_fp16,
                                                     self.dW2, self.db2, self.dW1, self.db1,
                                                     D, self.d_ff,
                                                     x_2d_h=x_h, hidden_h=h_h)
                if fp16_input is not None:
                    fp16_input.free()
                if hidden_h is not None:
                    hidden_h.free()
            else:
                grad_x = gpu.ffn_backward(grad_2d, x_2d, hidden, hidden_pre,
                                           self.W2_fp16, self.W1_fp16,
                                           self.dW2, self.db2, self.dW1, self.db1,
                                           D, self.d_ff)

        # Free cached activations (x_2d is a view of caller's normed2, don't free)
        hidden_pre.free()
        hidden.free()
        if drop_mask1 is not None:
            drop_mask1.free()
        if drop_mask2 is not None:
            drop_mask2.free()
        self._cache = None
        return grad_x.reshape(B, S, D)


class GpuTransformerBlock:
    def __init__(self, d_model, n_heads, d_ff, dropout=0.0, recompute=False, n_layers=1):
        self.norm1 = GpuLayerNorm(d_model)
        self.attention = GpuMultiHeadAttention(d_model, n_heads, dropout, n_layers=n_layers)
        self.norm2 = GpuLayerNorm(d_model)
        self.ffn = GpuFeedForward(d_model, d_ff, dropout, recompute=recompute, n_layers=n_layers)
        self._cache = None

    def parameters(self):
        params = []
        params.extend(self.norm1.parameters())
        params.extend(self.attention.parameters())
        params.extend(self.norm2.parameters())
        params.extend(self.ffn.parameters())
        return params

    def forward(self, x, mask_S, training=True, doc_ids=None, prev_x1=None):
        """Forward pass through transformer block.

        Args:
            x: block input (B, S, D). If prev_x1 is provided, this is the
               previous block's ffn_out (not yet added to prev_x1).
            prev_x1: previous block's x1 residual. If provided, fuses
                      x + prev_x1 + LayerNorm into a single kernel.
        Returns:
            (ffn_out, x1) — NOT added together. Caller fuses with next block's LN.
        """
        B_dim, S_dim, D_dim = x.shape

        # --- Norm1: fused residual+LN if prev_x1 provided ---
        if prev_x1 is not None:
            # Fuse: x_combined = x + prev_x1, normed1 = LN(x_combined), normed1_h = FP16
            normed1, normed1_h, x_combined, ln1_mean, ln1_rstd = gpu.fused_residual_layernorm_fp16out(
                x, prev_x1, self.norm1.gamma, self.norm1.beta, self.norm1.eps)
            # Free prev block's ffn_out — consumed by fused kernel
            (x._parent or x).free()
            x = x_combined
            normed1_h = normed1_h.reshape(B_dim * S_dim, D_dim)
            # Cache x for both norm1 and block (block manages the FP16 conversion)
            self.norm1._cache = (None, ln1_mean, ln1_rstd)  # x set in block._cache
        else:
            # First block or standalone: regular LN with FP16 dual output
            normed1, normed1_h = self.norm1.forward(x, fp16_out=True)
            normed1_h = normed1_h.reshape(B_dim * S_dim, D_dim)
            # Detach x from norm1 cache — block manages it
            _, ln1_mean, ln1_rstd = self.norm1._cache
            self.norm1._cache = (None, ln1_mean, ln1_rstd)

        # --- Attention ---
        attn_out = self.attention.forward(normed1, mask_S, training=training,
                                          doc_ids=doc_ids, fp16_input=normed1_h)

        # --- Fused residual + Norm2 (always fused, already existed) ---
        normed2, normed2_h, x1, ln2_mean, ln2_rstd = gpu.fused_residual_layernorm_fp16out(
            attn_out, x, self.norm2.gamma, self.norm2.beta, self.norm2.eps)
        attn_out.free()
        normed2_h = normed2_h.reshape(B_dim * S_dim, D_dim)

        # --- FFN ---
        ffn_out = self.ffn.forward(normed2, training=training, fp16_input=normed2_h)

        # Return (ffn_out, x1) WITHOUT adding — next block fuses add + LN
        # Note: normed1 is owned by attention._cache (as its input x)
        # normed2 is owned by ffn._cache (as its input x_2d's root)
        # So we don't cache them here — they're freed by attention/ffn backward
        # x1 is NOT FP16-cached: returned to caller, used by next block's forward
        self._cache = (_cache_fp16(x), x1, normed1, normed2,
                       ln2_mean, ln2_rstd)
        return ffn_out, x1

    def backward(self, grad_out):
        x_c, x1_c, normed1, normed2, ln2_mean, ln2_rstd = self._cache
        x = _restore_fp32(x_c)
        x1 = _restore_fp32(x1_c)
        # normed1/normed2 are NOT FP16-cached — they're owned by attention/ffn sub-layers
        # (attention._cache owns normed1 as its 'x', ffn._cache owns normed2 via x_2d view)

        # Update norm1._cache with restored x
        _, ln1_mean, ln1_rstd = self.norm1._cache
        self.norm1._cache = (x, ln1_mean, ln1_rstd)

        # d sub-layer 2: x2 = x1 + ffn_out
        d_ffn_out = grad_out
        d_normed2 = self.ffn.backward(d_ffn_out)
        # Fused: LN2 backward + grad_out += d_norm2 (1 kernel instead of 2)
        d_norm2 = gpu.layer_norm_backward_acc_residual(
            d_normed2, x1, self.norm2.gamma, ln2_mean, ln2_rstd,
            self.norm2.d_gamma, self.norm2.d_beta, grad_out)
        d_normed2.free()
        ln2_mean.free()
        ln2_rstd.free()
        d_norm2.free()

        # d sub-layer 1: x1 = x + attn_out
        d_normed1 = self.attention.backward(grad_out)
        # Fused: LN1 backward + grad_out += d_norm1 (1 kernel instead of 2)
        d_norm1 = gpu.layer_norm_backward_acc_residual(
            d_normed1, x, self.norm1.gamma, ln1_mean, ln1_rstd,
            self.norm1.d_gamma, self.norm1.d_beta, grad_out)
        d_normed1.free()
        ln1_mean.free()
        ln1_rstd.free()
        self.norm1._cache = None
        d_norm1.free()

        # Free retained activation memory
        self._cache = None
        if normed2 is not None:
            normed2.free()
        x1.free()
        if normed1 is not None:
            normed1.free()
        x.free()
        return grad_out


class GPTGpu:
    """GPT model with all weights and computation on GPU."""

    def __init__(self, vocab_size, d_model, n_heads, n_layers, d_ff,
                 max_seq_len, dropout=0.1, recompute=False):
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.vocab_size = vocab_size

        self.embedding = GpuEmbedding(vocab_size, d_model, max_seq_len, dropout)
        self.blocks = [
            GpuTransformerBlock(d_model, n_heads, d_ff, dropout, recompute=recompute,
                                n_layers=n_layers)
            for _ in range(n_layers)
        ]
        self.final_norm = GpuLayerNorm(d_model)

        self.lm_head_bias = GpuArray.zeros((vocab_size,))
        self.d_lm_head_bias = GpuArray.zeros((vocab_size,))
        self._cache = None
        # Micro-batches per optimizer step. The trainer sets it when it
        # multiplies grad_logits by 1/accum; it only feeds _lm_head_grad_scale.
        self.grad_accum_steps = 1
        # carry_loss_scale: keep the LM-head pow2 scale s in the gradient through
        # the whole backward (final norm, every block, embedding) instead of
        # dividing it out at the head's dX. Every parameter gradient then comes
        # out multiplied by loss_scale and the caller must set the optimizer's
        # grad_unscale = 1/loss_scale (training/train_gpt2_gpu.py does, with
        # --carry_grad_scale). Without
        # it the body's FP16 casts see |g| ~ 1/(B*S) and their tail flushes to
        # zero (Large: 1.8% gradient error at 2,048 tokens, 4.3% at 4,096). Default False: the
        # backward and its gradients are exactly as before. backward_pipelined
        # always uses the head-only scale. Range: the scale assumes
        # |grad_logits| <= 1/(B*S). A packed batch normalised by n_valid valid
        # targets can reach B*S/n_valid after scaling (measured 111 at 37 of
        # 4,096); FP16 overflows at 65504, i.e. only for B*S >= 65,536 with
        # about one valid target.
        self.carry_loss_scale = False
        self.loss_scale = 1.0     # set by backward(); 1.0 unless carry_loss_scale
        # Scale of the first carry backward since the gradients were last
        # zeroed (None = no open accumulation window). See end_grad_window().
        self._carry_window_scale = None

    def _lm_head_grad_scale(self, B, S):
        """Power-of-two scale for the FP16 cast of grad_logits in the LM-head
        backward: 2^floor(log2(B*S*accum)).

        Mean cross-entropy gives |grad_logits| <= 1/(B*S*accum), so a scaled
        entry is <= 1 and the unscale (GEMM alpha = 1/scale) is exact. Without
        it most entries flush to zero in FP16. The scale is fixed, not
        measured: a caller whose |grad_logits| * scale exceeds 65504 (entries
        above ~32 at B*S=2048) overflows the cast to inf.
        """
        n = int(B) * int(S) * max(1, int(self.grad_accum_steps))
        return float(1 << (n.bit_length() - 1))

    def parameters(self):
        params = []
        params.extend(self.embedding.parameters())
        for block in self.blocks:
            params.extend(block.parameters())
        params.extend(self.final_norm.parameters())
        params.append((self.lm_head_bias, self.d_lm_head_bias))
        return params

    def forward(self, token_ids, training=True, B=None, S=None, doc_ids=None, pos_ids=None):
        """
        Args:
            token_ids: flat int data (list/array.array/tuple) with B and S params,
                       OR numpy int array (B, S) for backward compatibility
            training: whether to apply dropout
            B, S: batch size and seq length (required for flat int path)
            doc_ids: optional GpuArray (B*S,) int32 for packed sequence masking
            pos_ids: optional GpuArray (B*S,) int32, per-document positions
                     (packed documents); None = 0..S-1 in every row
        Returns:
            logits: GpuArray (B, S, vocab_size)
        """
        if B is None:
            # numpy path (backward compat, used by generation)
            B, S = token_ids.shape
            ids_gpu = GpuArray.from_numpy_int32(token_ids.ravel())
        else:
            # flat int path (no numpy, used by training)
            ids_gpu = GpuArray.from_flat_int32(token_ids)
        assert S <= self.max_seq_len

        # Embed
        x = self.embedding.forward(ids_gpu, B, S, training=training, pos_ids=pos_ids)

        # Transformer blocks — inter-block residual fused with next block's LN
        prev_x1 = None
        for block in self.blocks:
            ffn_out, x1 = block.forward(x, S, training=training, doc_ids=doc_ids,
                                         prev_x1=prev_x1)
            x = ffn_out
            prev_x1 = x1

        # Combine last block's output: x = ffn_out + x1
        gpu.add_(x, prev_x1)

        # Final norm
        x = self.final_norm.forward(x)

        # LM head: logits = x @ token_weight^T + bias — fused via cuBLASLt epilogue
        x_2d = x.reshape(B * S, self.d_model)
        logits_2d = gpu.matmul_bias_nt(x_2d, self.embedding.token_weight_fp16,
                                        self.lm_head_bias)  # (B*S, V)
        logits = logits_2d.reshape(B, S, self.vocab_size)

        self._cache = (ids_gpu, x, B, S)
        return logits

    def backward(self, grad_logits):
        """
        Args:
            grad_logits: GpuArray (B, S, V)
        """
        ids_gpu, x_final, B, S = self._cache
        D = self.d_model
        V = self.vocab_size

        grad_2d = grad_logits.reshape(B * S, V)

        head_scale = self._lm_head_grad_scale(B, S)
        if self.carry_loss_scale:
            # Scale grad_logits once in FP32 (exact: power of two) and keep the
            # scale: the head GEMMs then cast it as-is (scale 1.0), and the bias,
            # dWte, dX and everything downstream carry loss_scale. grad_logits is
            # modified in place; the caller frees it after backward.
            # The accumulate kernels add head_scale * gradient into the
            # persistent buffers and the caller divides the sum by one scale,
            # so every backward of one accumulation window must use the same.
            if self._carry_window_scale is None:
                self._carry_window_scale = head_scale
            elif self._carry_window_scale != head_scale:
                raise ValueError(
                    "carry_loss_scale: this backward has gradient scale %g (B=%d, S=%d) "
                    "but the open accumulation window started with scale %g; mixed "
                    "micro-batch sizes are not supported with the carry scale in one "
                    "accumulation window (zero the gradients with zero_grad(), or call "
                    "end_grad_window() after an optimizer step, before changing B*S)"
                    % (head_scale, B, S, self._carry_window_scale))
            gpu.scale(grad_2d, head_scale)
            self.loss_scale = head_scale
            head_scale = 1.0
        else:
            self.loss_scale = 1.0

        # d lm_head_bias += sum(grad_logits)
        gpu.sum_axis01_acc(grad_2d, self.d_lm_head_bias, V)

        # d_x_final = grad_logits @ token_weight — uses FP16 pre-cast weight
        x_2d = x_final.reshape(B * S, D)
        d_x = gpu.matmul_grad_scaled(grad_2d, self.embedding.token_weight_fp16,
                                     head_scale)  # (B*S, D)

        # d_token_weight (via weight tying) += grad_logits^T @ x_final
        gpu.matmul_tn_acc_grad_scaled(grad_2d, x_2d, self.embedding.d_token_weight,
                                      head_scale)

        # x_final no longer needed after matmul_tn_acc
        x_final.free()

        d_x = d_x.reshape(B, S, D)

        # d final norm (frees its own mean/rstd, also frees last block's output via cache)
        d_x = self.final_norm.backward(d_x)

        # d transformer blocks (reverse) — each frees its cached activations
        for block in reversed(self.blocks):
            d_x = block.backward(d_x)

        # d embedding (frees drop_mask)
        self.embedding.backward(d_x)
        d_x.free()

        # Free token IDs and clear cache
        ids_gpu.free()
        self._cache = None

    def layer_group_sizes(self):
        """Return param counts per layer group for pipelined optimizer.

        Group 0: final_norm (2) + lm_head_bias (1) = 3 params
        Groups 1-12: blocks[11]..blocks[0] (12 params each, reverse order)
          Each block: norm1(2) + attn(4) + norm2(2) + ffn(4) = 12
        Group 13: embedding (2 params)
        """
        sizes = [3]  # final_norm + lm_head_bias (processed first in backward)
        for _ in self.blocks:
            sizes.append(12)  # each transformer block
        sizes.append(2)  # embedding
        return sizes

    def parameters_pipelined(self):
        """Return parameters in backward-processing order for pipelined optimizer.

        Order matches layer_group_sizes():
          Group 0: final_norm + lm_head_bias
          Groups 1-12: blocks[11]..blocks[0]
          Group 13: embedding
        """
        params = []
        # Group 0: final_norm + lm_head_bias
        params.extend(self.final_norm.parameters())
        params.append((self.lm_head_bias, self.d_lm_head_bias))
        # Groups 1-12: blocks in reverse order
        for block in reversed(self.blocks):
            params.extend(block.parameters())
        # Group 13: embedding
        params.extend(self.embedding.parameters())
        return params

    def fp16_weight_map_pipelined(self):
        """FP16 weight map matching parameters_pipelined() order."""
        fp16 = []
        # final_norm: gamma, beta — no fp16
        fp16.extend([None, None])
        # lm_head_bias — no fp16
        fp16.append(None)
        # blocks in reverse order
        for block in reversed(self.blocks):
            fp16.extend([None, None])  # norm1 gamma, beta
            attn = block.attention
            fp16.extend([attn.W_qkv_fp16, None, attn.W_o_fp16, None])
            fp16.extend([None, None])  # norm2 gamma, beta
            ffn = block.ffn
            fp16.extend([ffn.W1_fp16, None, ffn.W2_fp16, None])
        # embedding
        fp16.extend([self.embedding.token_weight_fp16, None])
        return fp16

    def parameters_forward_order(self):
        """Return parameters in forward-processing order for optimizer-forward overlap.

        Order:
          Group 0: embedding (2 params) — needed first by forward
          Groups 1-12: blocks[0]..blocks[11] (12 params each)
          Group 13: final_norm + lm_head_bias (3 params) — needed last
        """
        params = []
        # Group 0: embedding
        params.extend(self.embedding.parameters())
        # Groups 1-12: blocks in forward order
        for block in self.blocks:
            params.extend(block.parameters())
        # Group 13: final_norm + lm_head_bias
        params.extend(self.final_norm.parameters())
        params.append((self.lm_head_bias, self.d_lm_head_bias))
        return params

    def layer_group_sizes_forward(self):
        """Return param counts per layer group in forward order."""
        sizes = [2]  # embedding
        for _ in self.blocks:
            sizes.append(12)  # each transformer block
        sizes.append(3)  # final_norm + lm_head_bias
        return sizes

    def fp16_weight_map_forward_order(self):
        """FP16 weight map matching parameters_forward_order()."""
        fp16 = []
        # embedding
        fp16.extend([self.embedding.token_weight_fp16, None])
        # blocks in forward order
        for block in self.blocks:
            fp16.extend([None, None])  # norm1 gamma, beta
            attn = block.attention
            fp16.extend([attn.W_qkv_fp16, None, attn.W_o_fp16, None])
            fp16.extend([None, None])  # norm2 gamma, beta
            ffn = block.ffn
            fp16.extend([ffn.W1_fp16, None, ffn.W2_fp16, None])
        # final_norm + lm_head_bias
        fp16.extend([None, None, None])
        return fp16

    def forward_overlapped(self, token_ids, optimizer, training=True, B=None, S=None, doc_ids=None):
        """Forward pass with per-layer sync against optimizer running on stream2.

        Before accessing each layer's weights, waits for the optimizer to finish
        updating that layer group. This allows the optimizer (stream2) and forward
        (stream1) to run concurrently.
        """
        if B is None:
            B, S = token_ids.shape
            ids_gpu = GpuArray.from_numpy_int32(token_ids.ravel())
        else:
            ids_gpu = GpuArray.from_flat_int32(token_ids)
        assert S <= self.max_seq_len

        # Wait for embedding update (group 0), then embed
        gpu.stream1_wait_pipe_event(0)
        x = self.embedding.forward(ids_gpu, B, S, training=training)

        # Transformer blocks — wait for each block's optimizer group
        for i, block in enumerate(self.blocks):
            gpu.stream1_wait_pipe_event(i + 1)
            x_new = block.forward(x, S, training=training, doc_ids=doc_ids)
            x = x_new

        # Wait for final_norm + lm_head update (last group)
        gpu.stream1_wait_pipe_event(len(self.blocks) + 1)
        x = self.final_norm.forward(x)

        x_2d = x.reshape(B * S, self.d_model)
        logits_2d = gpu.matmul_bias_nt(x_2d, self.embedding.token_weight_fp16,
                                        self.lm_head_bias)
        logits = logits_2d.reshape(B, S, self.vocab_size)

        self._cache = (ids_gpu, x, B, S)
        return logits

    def backward_pipelined(self, grad_logits, optimizer):
        """Backward pass with pipelined optimizer on stream2.

        After each layer group's backward completes, launches that group's
        optimizer update on stream2, overlapping with the next layer's backward.
        """
        ids_gpu, x_final, B, S = self._cache
        D = self.d_model
        V = self.vocab_size

        grad_2d = grad_logits.reshape(B * S, V)

        # d lm_head_bias += sum(grad_logits)
        gpu.sum_axis01_acc(grad_2d, self.d_lm_head_bias, V)

        # d_x_final = grad_logits @ token_weight
        x_2d = x_final.reshape(B * S, D)
        head_scale = self._lm_head_grad_scale(B, S)
        self.loss_scale = 1.0    # pipelined path: head-only scale, gradients unscaled
        d_x = gpu.matmul_grad_scaled(grad_2d, self.embedding.token_weight_fp16,
                                     head_scale)

        # d_token_weight (via weight tying) += grad_logits^T @ x_final
        gpu.matmul_tn_acc_grad_scaled(grad_2d, x_2d, self.embedding.d_token_weight,
                                      head_scale)

        # x_final no longer needed
        x_final.free()

        d_x = d_x.reshape(B, S, D)

        # d final norm (frees its own mean/rstd)
        d_x = self.final_norm.backward(d_x)

        # Group 0: final_norm + lm_head_bias grads are ready
        optimizer.step_group(0)

        # d transformer blocks (reverse) — pipeline optimizer after each
        for i, block in enumerate(reversed(self.blocks)):
            d_x = block.backward(d_x)
            # Group i+1: block's grads are ready
            optimizer.step_group(i + 1)

        # d embedding (frees drop_mask)
        self.embedding.backward(d_x)
        d_x.free()

        # Group n_groups-1: embedding grads are ready
        optimizer.step_group(optimizer.n_groups - 1)

        # Free token IDs and clear cache
        ids_gpu.free()
        self._cache = None

    def fp16_weight_map(self):
        """Return list of FP16 pointers aligned with parameters().

        Each entry is either a GpuArrayFP16 (for weight matrices that have
        FP16 shadow copies) or None (for biases, LN params, etc.).
        """
        fp16 = []
        # embedding: token_weight (has fp16), pos_weight (no)
        fp16.extend([self.embedding.token_weight_fp16, None])
        for block in self.blocks:
            # norm1: gamma, beta — no fp16
            fp16.extend([None, None])
            # attention: W_qkv (fp16), b_qkv (no), W_o (fp16), b_o (no)
            attn = block.attention
            fp16.extend([attn.W_qkv_fp16, None, attn.W_o_fp16, None])
            # norm2: gamma, beta — no fp16
            fp16.extend([None, None])
            # ffn: W1 (fp16), b1 (no), W2 (fp16), b2 (no)
            ffn = block.ffn
            fp16.extend([ffn.W1_fp16, None, ffn.W2_fp16, None])
        # final_norm: gamma, beta — no fp16
        fp16.extend([None, None])
        # lm_head_bias — no fp16
        fp16.append(None)
        return fp16

    def update_fp16_weights(self):
        """Cast all FP32 master weights → FP16 shadow copies.
        Called once per optimizer step (not per matmul)."""
        self.embedding.token_weight_fp16.update_from_fp32(self.embedding.token_weight)
        for block in self.blocks:
            attn = block.attention
            attn.W_qkv_fp16.update_from_fp32(attn.W_qkv)
            attn.W_o_fp16.update_from_fp32(attn.W_o)
            ffn = block.ffn
            ffn.W1_fp16.update_from_fp32(ffn.W1)
            ffn.W2_fp16.update_from_fp32(ffn.W2)

    def end_grad_window(self):
        """Close the accumulation window of carry_loss_scale: the next carry
        backward may use a different scale (a different B*S). Call it whenever
        the gradient buffers were zeroed by something other than zero_grad(),
        e.g. the fused optimizer step. No GPU work."""
        self._carry_window_scale = None

    def zero_grad(self):
        for param, grad in self.parameters():
            grad.zero_()
        self.end_grad_window()

    def count_parameters(self):
        total = 0
        for param, grad in self.parameters():
            total += param.size
        return total

    @classmethod
    def from_config(cls, config):
        return cls(
            vocab_size=config['vocab_size'],
            d_model=config['d_model'],
            n_heads=config['n_heads'],
            n_layers=config['n_layers'],
            d_ff=config['d_ff'],
            max_seq_len=config['max_seq_len'],
            dropout=config.get('dropout', 0.1),
            recompute=config.get('recompute', False),
        )
