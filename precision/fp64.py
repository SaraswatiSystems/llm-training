"""
FP64 Precision Handler — 64-bit Double Precision

IEEE 754 double-precision float. 11-bit exponent, 52-bit mantissa.
RTX 3090: ~0.56 TFLOPS (1/64th of FP32).

Use cases:
  - Scientific computing requiring high numerical precision
  - Verifying correctness of lower-precision implementations
  - Accumulation of very large sums (e.g., loss over entire dataset)
  - NOT recommended for neural network training (too slow, no benefit)
"""

import ctypes
import os

from precision.base import PrecisionHandler
from precision import register_precision

_c_void_p = ctypes.c_void_p


class GpuArrayFP64:
    """FP64 (double) array on GPU."""

    __slots__ = ('ptr', 'shape', 'size', 'nbytes', '_parent', '_lib', '_pool')

    def __init__(self, ptr, shape, lib, pool):
        self.ptr = ptr
        self.shape = tuple(shape)
        self.size = 1
        for s in self.shape:
            self.size *= s
        self.nbytes = self.size * 8  # 8 bytes per double
        self._parent = None
        self._lib = lib
        self._pool = pool

    @staticmethod
    def from_fp32(fp32_array, lib=None, pool=None):
        """Convert FP32 to FP64."""
        if lib is None:
            lib, pool = _get_lib()
        ptr = pool.malloc(fp32_array.size * 8)
        lib.prec_cast_fp32_to_fp64(fp32_array.ptr, ptr, fp32_array.size)
        return GpuArrayFP64(ptr, fp32_array.shape, lib, pool)

    def to_fp32(self, free_self=True):
        """Cast back to FP32 (with precision loss)."""
        from gpu_array import GpuArray, _pool as gpu_pool
        ptr = gpu_pool.malloc(self.size * 4)
        self._lib.prec_cast_fp64_to_fp32(self.ptr, ptr, self.size)
        result = GpuArray(ptr, self.shape)
        if free_self:
            self.free()
        return result

    def reshape(self, *new_shape):
        new_size = 1
        for s in new_shape:
            new_size *= s
        assert new_size == self.size
        view = GpuArrayFP64(self.ptr, new_shape, self._lib, self._pool)
        view._parent = self
        return view

    def free(self):
        if self.ptr and self._parent is None:
            self._pool.free(self.ptr)
            self.ptr = None

    def __del__(self):
        self.free()


def _get_lib():
    so_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "cuda", "tensor_ops_precision.so")
    lib = ctypes.CDLL(so_path)

    lib.prec_cast_fp32_to_fp64.restype = None
    lib.prec_cast_fp32_to_fp64.argtypes = [_c_void_p, _c_void_p, ctypes.c_int]
    lib.prec_cast_fp64_to_fp32.restype = None
    lib.prec_cast_fp64_to_fp32.argtypes = [_c_void_p, _c_void_p, ctypes.c_int]
    lib.prec_fp64_add.restype = None
    lib.prec_fp64_add.argtypes = [_c_void_p, _c_void_p, _c_void_p, ctypes.c_int]
    lib.prec_fp64_scale.restype = None
    lib.prec_fp64_scale.argtypes = [_c_void_p, _c_void_p, ctypes.c_double, ctypes.c_int]
    lib.prec_fp64_matmul.restype = None
    lib.prec_fp64_matmul.argtypes = [_c_void_p, _c_void_p, _c_void_p,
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


class FP64Handler(PrecisionHandler):

    @property
    def name(self):
        return 'fp64'

    @property
    def bits(self):
        return 64

    @property
    def hardware_supported(self):
        return {
            'sm_86': True,   # Ampere — 0.56 TFLOPS (1/64 of FP32)
            'sm_89': True,   # Ada
            'sm_90': True,   # Hopper
            'tensor_cores': False,  # No FP64 tensor cores on consumer GPUs
            'native_compute': True,
        }

    @property
    def use_cases(self):
        return ['scientific_computing', 'numerical_verification', 'high_precision_accumulation']

    def quantize(self, fp32_array, **kwargs):
        """Convert FP32 to FP64 (upcast, not quantization)."""
        lib, pool = get_lib()
        return GpuArrayFP64.from_fp32(fp32_array, lib, pool)

    def dequantize(self, quantized_array, **kwargs):
        """Convert FP64 back to FP32."""
        return quantized_array.to_fp32(free_self=kwargs.get('free_self', True))

    def matmul(self, a, b, out=None):
        """FP64 matmul via cuBLAS dgemm."""
        lib, pool = get_lib()
        from gpu_array import _pool as gpu_pool
        assert isinstance(a, GpuArrayFP64) and isinstance(b, GpuArrayFP64)
        M, K = a.shape
        K2, N = b.shape
        assert K == K2
        out_ptr = pool.malloc(M * N * 8)
        lib.prec_fp64_matmul(a.ptr, b.ptr, out_ptr, M, N, K)
        return GpuArrayFP64(out_ptr, (M, N), lib, pool)

    def estimate_memory(self, num_params):
        info = super().estimate_memory(num_params)
        info['expansion_ratio'] = '2x vs FP32'
        info['note'] = 'WARNING: 1/64th compute throughput on consumer GPUs'
        return info


register_precision('fp64', FP64Handler)
