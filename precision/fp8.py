"""
FP8 Precision Handler — 8-bit Floating Point

Two formats:
  - E4M3: 4-bit exponent, 3-bit mantissa, range [-448, 448]
           Best for forward pass activations (more precision)
  - E5M2: 5-bit exponent, 2-bit mantissa, range [-57344, 57344]
           Best for gradients (wider dynamic range)

Hopper (sm_90) has native FP8 tensor cores.
On Ampere (sm_86) we use software conversion + byte storage.
"""

import ctypes
import os

from precision.base import PrecisionHandler
from precision import register_precision

_c_void_p = ctypes.c_void_p


class GpuArrayFP8:
    """FP8 array on GPU. Stores 1 byte per element."""

    __slots__ = ('ptr', 'shape', 'size', 'nbytes', '_parent', '_lib', '_pool', 'format')

    def __init__(self, ptr, shape, lib, pool, fmt='e4m3'):
        self.ptr = ptr
        self.shape = tuple(shape)
        self.size = 1
        for s in self.shape:
            self.size *= s
        self.nbytes = self.size  # 1 byte per element
        self._parent = None
        self._lib = lib
        self._pool = pool
        self.format = fmt  # 'e4m3' or 'e5m2'

    @staticmethod
    def from_fp32(fp32_array, fmt='e4m3', lib=None, pool=None):
        """Create FP8 from FP32 GpuArray."""
        if lib is None:
            lib, pool = _get_lib()
        ptr = pool.malloc(fp32_array.size)
        if fmt == 'e4m3':
            lib.prec_cast_fp32_to_e4m3(fp32_array.ptr, ptr, fp32_array.size)
        else:
            lib.prec_cast_fp32_to_e5m2(fp32_array.ptr, ptr, fp32_array.size)
        return GpuArrayFP8(ptr, fp32_array.shape, lib, pool, fmt)

    def to_fp32(self, free_self=True):
        """Cast back to FP32."""
        from gpu_array import GpuArray, _pool as gpu_pool
        ptr = gpu_pool.malloc(self.size * 4)
        if self.format == 'e4m3':
            self._lib.prec_cast_e4m3_to_fp32(self.ptr, ptr, self.size)
        else:
            self._lib.prec_cast_e5m2_to_fp32(self.ptr, ptr, self.size)
        result = GpuArray(ptr, self.shape)
        if free_self:
            self.free()
        return result

    def reshape(self, *new_shape):
        new_size = 1
        for s in new_shape:
            new_size *= s
        assert new_size == self.size
        view = GpuArrayFP8(self.ptr, new_shape, self._lib, self._pool, self.format)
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

    for func_name in ['prec_cast_fp32_to_e4m3', 'prec_cast_e4m3_to_fp32',
                       'prec_cast_fp32_to_e5m2', 'prec_cast_e5m2_to_fp32']:
        fn = getattr(lib, func_name)
        fn.restype = None
        fn.argtypes = [_c_void_p, _c_void_p, ctypes.c_int]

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


class FP8Handler(PrecisionHandler):

    def __init__(self, fmt='e4m3'):
        self._fmt = fmt

    @property
    def name(self):
        return 'fp8'

    @property
    def bits(self):
        return 8

    @property
    def hardware_supported(self):
        return {
            'sm_86': False,  # Ampere — software emulation only
            'sm_89': True,   # Ada — native FP8 (limited)
            'sm_90': True,   # Hopper — full native FP8 tensor cores
            'tensor_cores': False,  # Not on Ampere
            'native_compute': False,  # Software on sm_86
        }

    @property
    def use_cases(self):
        return ['inference', 'activation_storage', 'gradient_storage']

    def quantize(self, fp32_array, **kwargs):
        """Convert FP32 to FP8."""
        fmt = kwargs.get('format', self._fmt)
        lib, pool = get_lib()
        return GpuArrayFP8.from_fp32(fp32_array, fmt, lib, pool)

    def dequantize(self, quantized_array, **kwargs):
        """Convert FP8 back to FP32."""
        return quantized_array.to_fp32(free_self=kwargs.get('free_self', True))

    def estimate_memory(self, num_params):
        info = super().estimate_memory(num_params)
        info['compression_ratio'] = '4x vs FP32'
        info['inference_only_mb'] = info['weights_mb']
        return info


register_precision('fp8', FP8Handler)
