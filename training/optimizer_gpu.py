"""
AdamW Optimizer — GPU implementation with fused multi-tensor CUDA kernel.

Two modes:
  - Legacy: per-parameter kernel launches (AdamWGpu)
  - Fused: single kernel for all params with grad clip + zero_grad (FusedAdamWGpu)

The fused mode replaces ~200 kernel launches per step with 2 kernel launches:
  Phase 1: compute total gradient norm (1 kernel, atomicAdd reduction)
  Phase 2: clip + AdamW update + zero_grad for all params (1 kernel)
"""

import sys
import os
import ctypes
import array as _arr
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpu_array import GpuArray, GpuArrayFP16, GpuArrayBF16, gpu, _lib, _pool

_c_void_p = ctypes.c_void_p


class AdamWGpu:
    """Legacy per-parameter AdamW optimizer."""
    def __init__(self, param_groups, lr=1e-3, betas=(0.9, 0.999),
                 eps=1e-8, weight_decay=0.01):
        self.param_groups = param_groups
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0

        self.m = []
        self.v = []
        for param, grad in self.param_groups:
            self.m.append(GpuArray.zeros(param.shape))
            self.v.append(GpuArray.zeros(param.shape))

    def step(self):
        self.t += 1
        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t

        for idx, (param, grad) in enumerate(self.param_groups):
            gpu.adamw_update(
                param, grad, self.m[idx], self.v[idx],
                self.lr, self.beta1, self.beta2, self.eps,
                self.weight_decay, bc1, bc2)

    def set_lr(self, lr):
        self.lr = lr


class FusedAdamWGpu:
    """Fused multi-tensor AdamW: grad clip + update + zero_grad in 2 kernel launches.

    Replaces per-step overhead of:
      - 50x zero_grad memset calls
      - 50x sum_squares + D2H copy for grad norm
      - 50x scale calls for clipping
      - 50x adamw_update kernel launches
    With:
      - 1x multi_grad_norm_kernel (reduction with atomicAdd)
      - 1x multi_adamw_kernel (fused update + clip + zero)
      - 1x D2H copy (4 bytes for norm_sq)
    """

    def __init__(self, param_groups, lr=1e-3, betas=(0.9, 0.999),
                 eps=1e-8, weight_decay=0.01, max_norm=1.0,
                 fp16_weights=None, fp16_mv=False, bf16_mv=False):
        self.param_groups = param_groups
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.max_norm = max_norm
        self.t = 0
        # Multiplier that turns the stored gradients into true gradients (see step()).
        self.grad_unscale = 1.0
        if fp16_mv and bf16_mv:
            raise ValueError("fp16_mv and bf16_mv are mutually exclusive")
        self._fp16_mv = fp16_mv
        self._bf16_mv = bf16_mv

        self.m = []
        self.v = []
        n_params = len(param_groups)

        # Build momentum buffers. FP16/BF16 halve optimizer VRAM; BF16 is the safe
        # one (FP32 exponent range + stochastic rounding in the kernel), FP16 is
        # kept only so the rejected baseline stays reproducible.
        for param, grad in self.param_groups:
            if fp16_mv:
                self.m.append(GpuArrayFP16.zeros(param.shape))
                self.v.append(GpuArrayFP16.zeros(param.shape))
            elif bf16_mv:
                self.m.append(GpuArrayBF16.zeros(param.shape))
                self.v.append(GpuArrayBF16.zeros(param.shape))
            else:
                self.m.append(GpuArray.zeros(param.shape))
                self.v.append(GpuArray.zeros(param.shape))

        # Build GPU pointer arrays (param_ptrs, grad_ptrs, m_ptrs, v_ptrs)
        # and prefix-sum offsets for binary search in kernel
        self._n_params = n_params
        self._total_elems = sum(p.size for p, g in param_groups)

        # Allocate pointer arrays on GPU (array of device pointers)
        ptr_bytes = n_params * 8  # 64-bit pointers
        self._d_param_ptrs = _lib.cuda_malloc(ptr_bytes)
        self._d_grad_ptrs = _lib.cuda_malloc(ptr_bytes)
        self._d_m_ptrs = _lib.cuda_malloc(ptr_bytes)
        self._d_v_ptrs = _lib.cuda_malloc(ptr_bytes)

        # FP16 weight shadow pointers (fused cast in optimizer kernel)
        # fp16_weights: list of GpuArrayFP16 or None, one per param
        self._has_fp16 = fp16_weights is not None
        if self._has_fp16:
            self._fp16_weights = fp16_weights
            self._d_fp16_ptrs = _lib.cuda_malloc(ptr_bytes)
        else:
            self._fp16_weights = None
            self._d_fp16_ptrs = 0  # NULL

        # Prefix-sum offsets: offsets[i] = sum of sizes[0..i-1]
        # offsets has n_params+1 entries, offsets[n_params] = total_elems
        offset_bytes = (n_params + 1) * 4  # int32
        self._d_offsets = _lib.cuda_malloc(offset_bytes)

        # Upload pointer arrays and offsets
        self._upload_pointers()

    def _upload_pointers(self):
        """Upload param/grad/m/v/fp16 device pointers and offsets to GPU (no numpy)."""
        n = self._n_params

        # Build ctypes arrays of pointers (uint64 for 64-bit GPU pointers)
        CUint64N = ctypes.c_uint64 * n
        param_ptrs = CUint64N(*(p.ptr for p, g in self.param_groups))
        grad_ptrs = CUint64N(*(g.ptr for p, g in self.param_groups))
        m_ptrs = CUint64N(*(m.ptr for m in self.m))
        v_ptrs = CUint64N(*(v.ptr for v in self.v))

        # Prefix-sum offsets
        CInt32N1 = ctypes.c_int32 * (n + 1)
        offsets = CInt32N1()
        offsets[0] = 0
        for i, (p, g) in enumerate(self.param_groups):
            offsets[i + 1] = offsets[i] + p.size

        # Upload to GPU
        _lib.cuda_memcpy_h2d(self._d_param_ptrs, ctypes.addressof(param_ptrs), n * 8)
        _lib.cuda_memcpy_h2d(self._d_grad_ptrs, ctypes.addressof(grad_ptrs), n * 8)
        _lib.cuda_memcpy_h2d(self._d_m_ptrs, ctypes.addressof(m_ptrs), n * 8)
        _lib.cuda_memcpy_h2d(self._d_v_ptrs, ctypes.addressof(v_ptrs), n * 8)
        _lib.cuda_memcpy_h2d(self._d_offsets, ctypes.addressof(offsets), (n + 1) * 4)

        # FP16 weight pointers (0 = NULL for params without FP16 copies)
        if self._has_fp16:
            fp16_ptrs = CUint64N(*(w.ptr if w is not None else 0 for w in self._fp16_weights))
            _lib.cuda_memcpy_h2d(self._d_fp16_ptrs, ctypes.addressof(fp16_ptrs), n * 8)

    def compute_grad_norm(self):
        """Compute gradient norm without updating parameters.

        Uses pipeline norm infrastructure (separate from the fused step kernel).
        Returns: total gradient norm (before clipping).
        """
        _lib.cuda_pipeline_norm_reset()
        _lib.cuda_pipeline_norm_accumulate(
            self._d_grad_ptrs, self._d_offsets,
            self._n_params, self._total_elems)
        # grad_unscale: the buffers hold gradient / grad_unscale (see step()).
        return float(_lib.cuda_pipeline_norm_read()) * self.grad_unscale

    def zero_grads(self):
        """Zero all gradient buffers without updating parameters or optimizer state."""
        for _p, g in self.param_groups:
            _lib.cuda_memset_dev(g.ptr, 0, g.size * 4)

    def step(self):
        """Fused step: grad clip + AdamW update + zero_grad.

        Uses GPU-resident grad norm — no D2H stall between kernels.
        Returns the total gradient norm (before clipping).

        grad_unscale (default 1.0): when the model leaves its gradients
        multiplied by a power of two s (GPTGpu.carry_loss_scale), the caller
        sets grad_unscale = 1/s. The kernel multiplies each gradient by it
        before the clip, m and v, so the norm returned here, max_norm and the
        optimizer state are all in true gradient units. 1.0 is bit-identical
        to the step without it.
        """
        _lib.cuda_set_grad_prescale(float(self.grad_unscale))
        self.t += 1
        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t

        # BF16 takes a trailing `step` for the stochastic-rounding hash; the
        # other two variants have no extra argument.
        if self._bf16_mv:
            total_norm = _lib.cuda_fused_adamw_step_bf16mv(
                self._d_param_ptrs, self._d_grad_ptrs,
                self._d_m_ptrs, self._d_v_ptrs,
                self._d_offsets, self._n_params, self._total_elems,
                self.lr, self.beta1, self.beta2, self.eps,
                self.weight_decay, bc1, bc2, self.max_norm,
                self._d_fp16_ptrs, int(self._has_fp16), self.t)
        else:
            step_fn = (_lib.cuda_fused_adamw_step_fp16mv if self._fp16_mv
                       else _lib.cuda_fused_adamw_step)
            total_norm = step_fn(
                self._d_param_ptrs, self._d_grad_ptrs,
                self._d_m_ptrs, self._d_v_ptrs,
                self._d_offsets, self._n_params, self._total_elems,
                self.lr, self.beta1, self.beta2, self.eps,
                self.weight_decay, bc1, bc2, self.max_norm,
                self._d_fp16_ptrs, int(self._has_fp16))

        return float(total_norm)

    def set_lr(self, lr):
        self.lr = lr


class PipelinedAdamWGpu:
    """Pipelined AdamW: overlap optimizer updates with backward pass on stream2.

    Uses delayed gradient clipping: step N uses step N-1's gradient norm.
    After each layer group's backward completes on stream 0, the optimizer
    update for that group launches on stream 2, overlapping with the next
    layer's backward.

    Layer groups (for 12-layer GPT-2):
      Group 0: embedding (2 params)
      Groups 1-12: transformer blocks (8 params each)
      Group 13: final_norm + lm_head_bias (3 params)
    """

    def __init__(self, param_groups, layer_group_sizes, lr=1e-3, betas=(0.9, 0.999),
                 eps=1e-8, weight_decay=0.01, max_norm=1.0,
                 fp16_weights=None):
        self.param_groups = param_groups
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.max_norm = max_norm
        self.t = 0
        self._prev_grad_norm = 1.0  # initial grad norm for step 1 (no clipping)

        n_params = len(param_groups)
        self._has_fp16 = fp16_weights is not None
        self._fp16_weights = fp16_weights

        # Build momentum buffers
        self.m = [GpuArray.zeros(p.shape) for p, g in param_groups]
        self.v = [GpuArray.zeros(p.shape) for p, g in param_groups]

        # Build per-layer-group GPU pointer arrays
        assert sum(layer_group_sizes) == n_params
        self._layer_groups = []
        self._n_groups = len(layer_group_sizes)

        # Also keep global arrays for grad norm computation
        self._n_params = n_params
        self._total_elems = sum(p.size for p, g in param_groups)
        self._d_all_grad_ptrs = _lib.cuda_malloc(n_params * 8)
        self._d_all_offsets = _lib.cuda_malloc((n_params + 1) * 4)

        param_idx = 0
        for group_size in layer_group_sizes:
            group_params = param_groups[param_idx:param_idx + group_size]
            group_m = self.m[param_idx:param_idx + group_size]
            group_v = self.v[param_idx:param_idx + group_size]
            group_fp16 = fp16_weights[param_idx:param_idx + group_size] if self._has_fp16 else None

            n_g = group_size
            total_elems_g = sum(p.size for p, g in group_params)
            ptr_bytes = n_g * 8

            d_param_ptrs = _lib.cuda_malloc(ptr_bytes)
            d_grad_ptrs = _lib.cuda_malloc(ptr_bytes)
            d_m_ptrs = _lib.cuda_malloc(ptr_bytes)
            d_v_ptrs = _lib.cuda_malloc(ptr_bytes)
            d_offsets = _lib.cuda_malloc((n_g + 1) * 4)
            d_fp16_ptrs = _lib.cuda_malloc(ptr_bytes) if self._has_fp16 else 0

            # Build and upload pointer arrays (no numpy)
            CU64 = ctypes.c_uint64 * n_g
            p_ptrs = CU64(*(p.ptr for p, g in group_params))
            g_ptrs = CU64(*(g.ptr for p, g in group_params))
            m_ptrs_c = CU64(*(m.ptr for m in group_m))
            v_ptrs_c = CU64(*(v.ptr for v in group_v))

            CI32 = ctypes.c_int32 * (n_g + 1)
            offsets = CI32()
            offsets[0] = 0
            for i, (p, g) in enumerate(group_params):
                offsets[i + 1] = offsets[i] + p.size

            _lib.cuda_memcpy_h2d(d_param_ptrs, ctypes.addressof(p_ptrs), n_g * 8)
            _lib.cuda_memcpy_h2d(d_grad_ptrs, ctypes.addressof(g_ptrs), n_g * 8)
            _lib.cuda_memcpy_h2d(d_m_ptrs, ctypes.addressof(m_ptrs_c), n_g * 8)
            _lib.cuda_memcpy_h2d(d_v_ptrs, ctypes.addressof(v_ptrs_c), n_g * 8)
            _lib.cuda_memcpy_h2d(d_offsets, ctypes.addressof(offsets), (n_g + 1) * 4)

            if self._has_fp16:
                fp16_ptrs = CU64(*(w.ptr if w is not None else 0 for w in group_fp16))
                _lib.cuda_memcpy_h2d(d_fp16_ptrs, ctypes.addressof(fp16_ptrs), n_g * 8)

            self._layer_groups.append((
                d_param_ptrs, d_grad_ptrs, d_m_ptrs, d_v_ptrs,
                d_offsets, d_fp16_ptrs, n_g, total_elems_g
            ))
            param_idx += group_size

        # Upload global grad pointer/offset arrays (for grad norm computation, no numpy)
        CU64All = ctypes.c_uint64 * n_params
        all_grad_ptrs = CU64All(*(g.ptr for p, g in param_groups))
        CI32All = ctypes.c_int32 * (n_params + 1)
        all_offsets = CI32All()
        all_offsets[0] = 0
        for i, (p, g) in enumerate(param_groups):
            all_offsets[i + 1] = all_offsets[i] + p.size
        _lib.cuda_memcpy_h2d(self._d_all_grad_ptrs, ctypes.addressof(all_grad_ptrs), n_params * 8)
        _lib.cuda_memcpy_h2d(self._d_all_offsets, ctypes.addressof(all_offsets), (n_params + 1) * 4)

        # Create stream2
        gpu.create_stream2()

    def step_group(self, group_idx):
        """Pipeline one layer group: accumulate norm on stream0, then optimizer on stream2.

        Sequence (called by model.backward_pipelined after each layer group):
          1. Accumulate this group's grad norm on stream0
          2. Record event on stream0
          3. Stream2 waits for event
          4. Launch optimizer kernel on stream2

        Uses delayed grad clipping: applies prev step's grad norm.
        """
        d_pp, d_gp, d_mp, d_vp, d_off, d_fp16, n_g, total_g = self._layer_groups[group_idx]

        # Accumulate partial grad norm on stream0 (before optimizer zeros grads on stream2)
        _lib.cuda_pipeline_norm_accumulate(d_gp, d_off, n_g, total_g)

        # Inter-stream sync: stream0 done with this group's grads → stream2 can start
        gpu.record_event()
        gpu.stream2_wait_event()

        # Launch optimizer on stream2
        _lib.cuda_adamw_group_stream2(
            d_pp, d_gp, d_mp, d_vp,
            d_off, n_g, total_g,
            self.lr, self.beta1, self.beta2, self.eps,
            self.weight_decay, self._bc1, self._bc2, self._grad_scale,
            d_fp16, int(self._has_fp16))

    def step(self):
        """Non-pipelined fused step with delayed gradient clipping.

        Uses delayed clipping (prev step's norm) to avoid D2H sync in the
        critical path. Launches optimizer on stream2 asynchronously.
        Returns the gradient norm (from this step, for next step's clipping).
        """
        self.t += 1
        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t

        # Compute grad scale from previous step's norm (delayed clipping)
        grad_scale = 1.0
        if self.max_norm > 0.0 and self._prev_grad_norm > self.max_norm:
            grad_scale = self.max_norm / (self._prev_grad_norm + 1e-6)

        # Compute this step's grad norm on stream0 (for next step's clipping)
        _lib.cuda_pipeline_norm_reset()
        for group in self._layer_groups:
            d_pp, d_gp, d_mp, d_vp, d_off, d_fp16, n_g, total_g = group
            _lib.cuda_pipeline_norm_accumulate(d_gp, d_off, n_g, total_g)

        # Record event: stream0 done with grads
        gpu.record_event()
        gpu.stream2_wait_event()

        # Launch all optimizer groups on stream2
        for group in self._layer_groups:
            d_pp, d_gp, d_mp, d_vp, d_off, d_fp16, n_g, total_g = group
            _lib.cuda_adamw_group_stream2(
                d_pp, d_gp, d_mp, d_vp,
                d_off, n_g, total_g,
                self.lr, self.beta1, self.beta2, self.eps,
                self.weight_decay, bc1, bc2, grad_scale,
                d_fp16, int(self._has_fp16))

        # Read grad norm (async — the norm was computed on stream0, already complete)
        self._prev_grad_norm = float(_lib.cuda_pipeline_norm_read())
        return self._prev_grad_norm

    def step_async(self):
        """Async step: launch optimizer on stream2 with per-group events.

        Same as step() but records a CUDA event after each group finishes on stream2.
        The forward pass can call wait_group(i) to sync only when it needs group i's
        weights, allowing maximum overlap.

        Returns the gradient norm (from this step, for next step's delayed clipping).
        """
        self.t += 1
        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t

        # Compute grad scale from previous step's norm (delayed clipping)
        grad_scale = 1.0
        if self.max_norm > 0.0 and self._prev_grad_norm > self.max_norm:
            grad_scale = self.max_norm / (self._prev_grad_norm + 1e-6)

        # Compute this step's grad norm on stream0 (for next step's clipping)
        _lib.cuda_pipeline_norm_reset()
        for group in self._layer_groups:
            d_pp, d_gp, d_mp, d_vp, d_off, d_fp16, n_g, total_g = group
            _lib.cuda_pipeline_norm_accumulate(d_gp, d_off, n_g, total_g)

        # Record event: stream0 done with grads → stream2 can start
        gpu.record_event()
        gpu.stream2_wait_event()

        # Launch optimizer groups on stream2 with per-group event recording
        for i, group in enumerate(self._layer_groups):
            d_pp, d_gp, d_mp, d_vp, d_off, d_fp16, n_g, total_g = group
            _lib.cuda_adamw_group_stream2(
                d_pp, d_gp, d_mp, d_vp,
                d_off, n_g, total_g,
                self.lr, self.beta1, self.beta2, self.eps,
                self.weight_decay, bc1, bc2, grad_scale,
                d_fp16, int(self._has_fp16))
            gpu.record_event_stream2(i)  # event fires after this group's kernel

        # Read grad norm (computed on stream0, already complete)
        self._prev_grad_norm = float(_lib.cuda_pipeline_norm_read())
        return self._prev_grad_norm

    def wait_group(self, idx):
        """Make stream1 wait for optimizer group idx to finish on stream2."""
        gpu.stream1_wait_pipe_event(idx)

    def sync_stream2(self):
        """Sync stream2. Must be called before next forward pass."""
        gpu.stream2_sync()

    def begin_step(self):
        """Called BEFORE backward_pipelined. Sets up step params and norm accumulator."""
        self.t += 1
        self._bc1 = 1.0 - self.beta1 ** self.t
        self._bc2 = 1.0 - self.beta2 ** self.t

        # Pre-compute grad scale from previous step's norm (delayed clipping)
        self._grad_scale = 1.0
        if self.max_norm > 0.0 and self._prev_grad_norm > self.max_norm:
            self._grad_scale = self.max_norm / (self._prev_grad_norm + 1e-6)

        # Reset norm accumulator (each step_group adds its partial norm)
        _lib.cuda_pipeline_norm_reset()

    def finish_step(self):
        """Called after all groups launched. Reads grad norm, syncs stream2.

        The grad norm was accumulated per-group on stream0 in step_group() calls.
        The D2H copy for norm_read implicitly syncs stream0 (norm kernels done).
        """
        self._prev_grad_norm = float(_lib.cuda_pipeline_norm_read())
        gpu.stream2_sync()
        return self._prev_grad_norm

    def set_lr(self, lr):
        self.lr = lr

    @property
    def n_groups(self):
        return self._n_groups
