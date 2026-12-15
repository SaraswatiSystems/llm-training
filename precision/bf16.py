"""
BF16 Precision Handler — Brain Floating Point 16

Same exponent range as FP32 (8-bit exponent) but 7-bit mantissa.
Better than FP16 for training — no overflow issues with large activations.
Ampere (sm_86) has native BF16 tensor core support.

Key advantage over FP16:
  - FP16 max: 65504 → overflows easily in attention logits
  - BF16 max: 3.39e38 → same as FP32, safe for any value range
  - Tradeoff: less precision (7 vs 10 mantissa bits), but this
    rarely matters for neural network training.
"""

import ctypes
import os

from precision.base import PrecisionHandler
from precision import register_precision

_c_void_p = ctypes.c_void_p


class GpuArrayBF16:
    """BF16 array on GPU. Similar to GpuArrayFP16 but brain float format."""

    __slots__ = ('ptr', 'shape', 'size', 'nbytes', '_parent', '_lib', '_pool')

    def __init__(self, ptr, shape, lib, pool):
        self.ptr = ptr
        self.shape = tuple(shape)
        self.size = 1
        for s in self.shape:
            self.size *= s
        self.nbytes = self.size * 2  # bf16 = 2 bytes
        self._parent = None
        self._lib = lib
        self._pool = pool

    @staticmethod
    def from_fp32(fp32_array, lib=None, pool=None):
        """Create BF16 copy from FP32 GpuArray."""
        if lib is None:
            lib, pool = _get_lib()
        nbytes = fp32_array.size * 2
        ptr = pool.malloc(nbytes)
        lib.prec_cast_fp32_to_bf16(fp32_array.ptr, ptr, fp32_array.size)
        return GpuArrayBF16(ptr, fp32_array.shape, lib, pool)

    def to_fp32(self, free_self=True):
        """Cast back to FP32 GpuArray."""
        from gpu_array import GpuArray, _pool as gpu_pool
        ptr = gpu_pool.malloc(self.size * 4)
        self._lib.prec_cast_bf16_to_fp32(self.ptr, ptr, self.size)
        result = GpuArray(ptr, self.shape)
        if free_self:
            self.free()
        return result

    def update_from_fp32(self, fp32_array):
        """Update in-place from FP32 master weights."""
        self._lib.prec_cast_fp32_to_bf16(fp32_array.ptr, self.ptr, fp32_array.size)

    def reshape(self, *new_shape):
        new_size = 1
        for s in new_shape:
            new_size *= s
        assert new_size == self.size
        view = GpuArrayBF16(self.ptr, new_shape, self._lib, self._pool)
        view._parent = self
        return view

    def free(self):
        if self.ptr and self._parent is None:
            self._pool.free(self.ptr)
            self.ptr = None

    def __del__(self):
        self.free()


def _get_lib():
    """Load the precision shared library."""
    so_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "cuda", "tensor_ops_precision.so")
    lib = ctypes.CDLL(so_path)

    # Bind functions
    lib.prec_cast_fp32_to_bf16.restype = None
    lib.prec_cast_fp32_to_bf16.argtypes = [_c_void_p, _c_void_p, ctypes.c_int]
    lib.prec_cast_bf16_to_fp32.restype = None
    lib.prec_cast_bf16_to_fp32.argtypes = [_c_void_p, _c_void_p, ctypes.c_int]
    lib.prec_bf16_add.restype = None
    lib.prec_bf16_add.argtypes = [_c_void_p, _c_void_p, _c_void_p, ctypes.c_int]
    lib.prec_bf16_scale.restype = None
    lib.prec_bf16_scale.argtypes = [_c_void_p, _c_void_p, ctypes.c_float, ctypes.c_int]
    lib.prec_bf16_matmul.restype = None
    lib.prec_bf16_matmul.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                     ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.prec_bf16_matmul_fp32out.restype = None
    lib.prec_bf16_matmul_fp32out.argtypes = [_c_void_p, _c_void_p, _c_void_p,
                                              ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.precision_set_stream.restype = None
    lib.precision_set_stream.argtypes = [_c_void_p]
    lib.precision_init.restype = None
    lib.precision_init.argtypes = []
    lib.precision_init()

    from gpu_array import _pool
    return lib, _pool


# Module-level cached lib
_cached_lib = None
_cached_pool = None


def get_lib():
    global _cached_lib, _cached_pool
    if _cached_lib is None:
        _cached_lib, _cached_pool = _get_lib()
        # Share stream with main CUDA lib
        try:
            from gpu_array import _lib as main_lib
            stream = main_lib.cuda_get_stream()
            if stream:
                _cached_lib.precision_set_stream(stream)
        except:
            pass
    return _cached_lib, _cached_pool


class BF16Handler(PrecisionHandler):

    @property
    def name(self):
        return 'bf16'

    @property
    def bits(self):
        return 16

    @property
    def hardware_supported(self):
        return {
            'sm_86': True,   # Ampere — native BF16 tensor cores
            'sm_89': True,   # Ada
            'sm_90': True,   # Hopper
            'tensor_cores': True,
            'native_compute': True,
        }

    @property
    def use_cases(self):
        return ['training', 'inference', 'fine_tuning', 'mixed_precision']

    def quantize(self, fp32_array, **kwargs):
        """Convert FP32 to BF16."""
        lib, pool = get_lib()
        return GpuArrayBF16.from_fp32(fp32_array, lib, pool)

    def dequantize(self, quantized_array, **kwargs):
        """Convert BF16 back to FP32."""
        return quantized_array.to_fp32(free_self=kwargs.get('free_self', True))

    def matmul(self, a, b, out=None):
        """BF16 matmul via cuBLAS BF16 tensor cores."""
        lib, pool = get_lib()
        from gpu_array import GpuArray, _pool as gpu_pool
        M, K = a.shape
        K2, N = b.shape
        assert K == K2
        out_nbytes = M * N * 4  # FP32 output
        out_ptr = gpu_pool.malloc(out_nbytes)
        lib.prec_bf16_matmul_fp32out(a.ptr, b.ptr, out_ptr, M, N, K)
        return GpuArray(out_ptr, (M, N))

    def estimate_memory(self, num_params):
        info = super().estimate_memory(num_params)
        info['training_mb'] = num_params * (4 + 2 + 4 + 8) / (1024 * 1024)  # master FP32 + BF16 + grads + optim
        info['inference_only_mb'] = info['weights_mb']
        return info


register_precision('bf16', BF16Handler)
