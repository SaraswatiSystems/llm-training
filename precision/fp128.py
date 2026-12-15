"""
FP128 Precision Handler — 128-bit Quad Precision (Software Emulation)

Implemented as double-double arithmetic:
  Each value is stored as (hi, lo) where value = hi + lo,
  with |lo| <= 0.5 * ulp(hi).

Provides ~31 decimal digits of precision (vs 15 for FP64, 7 for FP32).
NO hardware support on any GPU — purely software emulation.
Extremely slow — use only for reference computations or verification.

Storage: 16 bytes per element (two doubles).
"""

import ctypes
import os

from precision.base import PrecisionHandler
from precision import register_precision

_c_void_p = ctypes.c_void_p


class GpuArrayFP128:
    """FP128 (double-double) array on GPU. 16 bytes per element."""

    __slots__ = ('ptr', 'shape', 'size', 'nbytes', '_parent', '_lib', '_pool')

    def __init__(self, ptr, shape, lib, pool):
        self.ptr = ptr
        self.shape = tuple(shape)
        self.size = 1
        for s in self.shape:
            self.size *= s
        self.nbytes = self.size * 16  # 2 doubles = 16 bytes
        self._parent = None
        self._lib = lib
        self._pool = pool

    @staticmethod
    def from_fp32(fp32_array, lib=None, pool=None):
        """Convert FP32 to FP128."""
        if lib is None:
            lib, pool = _get_lib()
        ptr = pool.malloc(fp32_array.size * 16)
        lib.prec_cast_fp32_to_fp128(fp32_array.ptr, ptr, fp32_array.size)
        return GpuArrayFP128(ptr, fp32_array.shape, lib, pool)

    def to_fp32(self, free_self=True):
        """Cast back to FP32 (significant precision loss)."""
        from gpu_array import GpuArray, _pool as gpu_pool
        ptr = gpu_pool.malloc(self.size * 4)
        self._lib.prec_cast_fp128_to_fp32(self.ptr, ptr, self.size)
        result = GpuArray(ptr, self.shape)
        if free_self:
            self.free()
        return result

    def reshape(self, *new_shape):
        new_size = 1
        for s in new_shape:
            new_size *= s
        assert new_size == self.size
        view = GpuArrayFP128(self.ptr, new_shape, self._lib, self._pool)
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

    lib.prec_cast_fp32_to_fp128.restype = None
    lib.prec_cast_fp32_to_fp128.argtypes = [_c_void_p, _c_void_p, ctypes.c_int]
    lib.prec_cast_fp128_to_fp32.restype = None
    lib.prec_cast_fp128_to_fp32.argtypes = [_c_void_p, _c_void_p, ctypes.c_int]
    lib.prec_fp128_add.restype = None
    lib.prec_fp128_add.argtypes = [_c_void_p, _c_void_p, _c_void_p, ctypes.c_int]
    lib.prec_fp128_scale.restype = None
    lib.prec_fp128_scale.argtypes = [_c_void_p, _c_void_p, ctypes.c_double, ctypes.c_int]
    lib.prec_fp128_matmul.restype = None
    lib.prec_fp128_matmul.argtypes = [_c_void_p, _c_void_p, _c_void_p,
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


class FP128Handler(PrecisionHandler):

    @property
    def name(self):
        return 'fp128'

    @property
    def bits(self):
        return 128

    @property
    def hardware_supported(self):
        return {
            'sm_86': False,  # No hardware support
            'sm_89': False,
            'sm_90': False,
            'tensor_cores': False,
            'native_compute': False,  # Software emulation only
        }

    @property
    def use_cases(self):
        return ['numerical_verification', 'reference_computation', 'scientific_computing']

    def quantize(self, fp32_array, **kwargs):
        """Convert FP32 to FP128 (upcast)."""
        lib, pool = get_lib()
        return GpuArrayFP128.from_fp32(fp32_array, lib, pool)

    def dequantize(self, quantized_array, **kwargs):
        """Convert FP128 back to FP32."""
        return quantized_array.to_fp32(free_self=kwargs.get('free_self', True))

    def matmul(self, a, b, out=None):
        """FP128 matmul — double-double software emulation. VERY slow."""
        lib, pool = get_lib()
        assert isinstance(a, GpuArrayFP128) and isinstance(b, GpuArrayFP128)
        M, K = a.shape
        K2, N = b.shape
        assert K == K2
        out_ptr = pool.malloc(M * N * 16)
        lib.prec_fp128_matmul(a.ptr, b.ptr, out_ptr, M, N, K)
        return GpuArrayFP128(out_ptr, (M, N), lib, pool)

    def estimate_memory(self, num_params):
        info = super().estimate_memory(num_params)
        info['expansion_ratio'] = '4x vs FP32'
        info['note'] = 'WARNING: No hardware support. Software emulation only. Extremely slow.'
        return info


register_precision('fp128', FP128Handler)
