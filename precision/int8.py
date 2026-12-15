"""
INT8 Precision Handler — 8-bit Integer Quantization

Supports:
  - Per-tensor symmetric quantization: single scale for all elements
  - Per-channel quantization: one scale per output channel (row)

Ampere (sm_86) has INT8 tensor cores with 2x FP16 throughput.
Best for inference — quantize after training.
"""

import ctypes
import os

from precision.base import PrecisionHandler
from precision import register_precision

_c_void_p = ctypes.c_void_p


class GpuArrayINT8:
    """INT8 quantized array on GPU with scale factor(s)."""

    __slots__ = ('ptr', 'shape', 'size', 'nbytes', '_parent', '_lib', '_pool',
                 'scale', 'scales_ptr', 'quantization_mode')

    def __init__(self, ptr, shape, lib, pool, scale=None, scales_ptr=None, mode='per_tensor'):
        self.ptr = ptr
        self.shape = tuple(shape)
        self.size = 1
        for s in self.shape:
            self.size *= s
        self.nbytes = self.size  # 1 byte per element
        self._parent = None
        self._lib = lib
        self._pool = pool
        self.scale = scale              # float, for per-tensor mode
        self.scales_ptr = scales_ptr    # GPU ptr, for per-channel mode
        self.quantization_mode = mode   # 'per_tensor' or 'per_channel'

    @staticmethod
    def from_fp32(fp32_array, mode='per_tensor', lib=None, pool=None):
        """Quantize FP32 GpuArray to INT8."""
        if lib is None:
            lib, pool = _get_lib()

        N = fp32_array.size
        out_ptr = pool.malloc(N)  # 1 byte per element

        if mode == 'per_tensor':
            scale_ptr = pool.malloc(4)  # single float
            lib.prec_quantize_fp32_to_int8(fp32_array.ptr, out_ptr, scale_ptr, N)
            # Read scale back
            scale_val = ctypes.c_float()
            from gpu_array import _lib as main_lib
            main_lib.cuda_memcpy_d2h(ctypes.byref(scale_val), scale_ptr, 4)
            pool.free(scale_ptr)
            return GpuArrayINT8(out_ptr, fp32_array.shape, lib, pool,
                                scale=scale_val.value, mode='per_tensor')
        else:
            # Per-channel: shape must be 2D (channels, channel_size)
            assert len(fp32_array.shape) == 2
            num_channels = fp32_array.shape[0]
            channel_size = fp32_array.shape[1]
            scales_ptr = pool.malloc(num_channels * 4)
            lib.prec_quantize_fp32_to_int8_perchannel(
                fp32_array.ptr, out_ptr, scales_ptr, num_channels, channel_size)
            return GpuArrayINT8(out_ptr, fp32_array.shape, lib, pool,
                                scales_ptr=scales_ptr, mode='per_channel')

    def to_fp32(self, free_self=True):
        """Dequantize back to FP32."""
        from gpu_array import GpuArray, _pool as gpu_pool
        ptr = gpu_pool.malloc(self.size * 4)

        if self.quantization_mode == 'per_tensor':
            self._lib.prec_dequantize_int8_to_fp32(
                self.ptr, ptr, self.scale, self.size)
        else:
            num_channels = self.shape[0]
            channel_size = self.shape[1]
            self._lib.prec_dequantize_int8_to_fp32_perchannel(
                self.ptr, ptr, self.scales_ptr, num_channels, channel_size)

        result = GpuArray(ptr, self.shape)
        if free_self:
            self.free()
        return result

    def free(self):
        if self.ptr and self._parent is None:
            self._pool.free(self.ptr)
            if self.scales_ptr:
                self._pool.free(self.scales_ptr)
            self.ptr = None
            self.scales_ptr = None

    def __del__(self):
        self.free()


def _get_lib():
    so_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "cuda", "tensor_ops_precision.so")
    lib = ctypes.CDLL(so_path)

    lib.prec_quantize_fp32_to_int8.restype = None
    lib.prec_quantize_fp32_to_int8.argtypes = [_c_void_p, _c_void_p, _c_void_p, ctypes.c_int]

    lib.prec_quantize_fp32_to_int8_perchannel.restype = None
    lib.prec_quantize_fp32_to_int8_perchannel.argtypes = [
        _c_void_p, _c_void_p, _c_void_p, ctypes.c_int, ctypes.c_int]

    lib.prec_dequantize_int8_to_fp32.restype = None
    lib.prec_dequantize_int8_to_fp32.argtypes = [_c_void_p, _c_void_p, ctypes.c_float, ctypes.c_int]

    lib.prec_dequantize_int8_to_fp32_perchannel.restype = None
    lib.prec_dequantize_int8_to_fp32_perchannel.argtypes = [
        _c_void_p, _c_void_p, _c_void_p, ctypes.c_int, ctypes.c_int]

    lib.prec_int8_matmul.restype = None
    lib.prec_int8_matmul.argtypes = [
        _c_void_p, _c_void_p, _c_void_p,
        ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_int]

    lib.precision_init.restype = None
    lib.precision_init.argtypes = []
    lib.precision_init()

    from gpu_array import _pool
    return lib, _pool


_cached_lib = None
_cached_pool = None


def get_lib():
    global _cached_lib, _cached_pool
    if _cached_lib is None:
        _cached_lib, _cached_pool = _get_lib()
        try:
            from gpu_array import _lib as main_lib
            _cached_lib.precision_set_stream.restype = None
            _cached_lib.precision_set_stream.argtypes = [_c_void_p]
            stream = main_lib.cuda_get_stream()
            if stream:
                _cached_lib.precision_set_stream(stream)
        except:
            pass
    return _cached_lib, _cached_pool


class INT8Handler(PrecisionHandler):

    @property
    def name(self):
        return 'int8'

    @property
    def bits(self):
        return 8

    @property
    def hardware_supported(self):
        return {
            'sm_86': True,   # Ampere — INT8 tensor cores, 2x FP16
            'sm_89': True,   # Ada
            'sm_90': True,   # Hopper
            'tensor_cores': True,
            'native_compute': True,
        }

    @property
    def use_cases(self):
        return ['inference', 'weight_compression', 'activation_quantization']

    def quantize(self, fp32_array, **kwargs):
        """Quantize FP32 to INT8."""
        mode = kwargs.get('mode', 'per_tensor')
        lib, pool = get_lib()
        return GpuArrayINT8.from_fp32(fp32_array, mode, lib, pool)

    def dequantize(self, quantized_array, **kwargs):
        """Dequantize INT8 back to FP32."""
        return quantized_array.to_fp32(free_self=kwargs.get('free_self', True))

    def matmul(self, a, b, out=None):
        """INT8 matmul via cublasLt INT8 tensor cores."""
        lib, pool = get_lib()
        from gpu_array import GpuArray, _pool as gpu_pool
        assert isinstance(a, GpuArrayINT8) and isinstance(b, GpuArrayINT8)
        M, K = a.shape
        K2, N = b.shape
        assert K == K2

        out_ptr = gpu_pool.malloc(M * N * 4)  # FP32 output
        scale_a = a.scale if a.scale else 1.0
        scale_b = b.scale if b.scale else 1.0
        lib.prec_int8_matmul(a.ptr, b.ptr, out_ptr, scale_a, scale_b, M, N, K)
        return GpuArray(out_ptr, (M, N))

    def estimate_memory(self, num_params):
        info = super().estimate_memory(num_params)
        info['compression_ratio'] = '4x vs FP32'
        info['inference_only_mb'] = info['weights_mb']
        info['with_scales_mb'] = info['weights_mb'] * 1.01  # ~1% overhead for scales
        return info


register_precision('int8', INT8Handler)
