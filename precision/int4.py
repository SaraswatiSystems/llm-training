"""
INT4 Precision Handler — 4-bit Quantization (INT4 and NF4)

Two modes:
  - INT4 symmetric: uniform [-7, 7] quantization with group scales
  - NF4 (Normalized Float 4): QLoRA-style quantization with lookup table
    optimized for normally-distributed weights

Group quantization: each group of elements shares a scale factor.
Default group_size=64 (good balance of accuracy vs overhead).

Primary use: inference deployment, QLoRA fine-tuning.
"""

import ctypes
import os

from precision.base import PrecisionHandler
from precision import register_precision

_c_void_p = ctypes.c_void_p


class GpuArrayINT4:
    """INT4 quantized array. Two values packed per byte + group scales."""

    __slots__ = ('ptr', 'shape', 'size', 'nbytes', '_parent', '_lib', '_pool',
                 'scales_ptr', 'group_size', 'num_groups', 'mode')

    def __init__(self, ptr, shape, lib, pool, scales_ptr, group_size, num_groups, mode='nf4'):
        self.ptr = ptr
        self.shape = tuple(shape)
        self.size = 1
        for s in self.shape:
            self.size *= s
        self.nbytes = self.size // 2 + num_groups * 4  # packed bytes + scale floats
        self._parent = None
        self._lib = lib
        self._pool = pool
        self.scales_ptr = scales_ptr
        self.group_size = group_size
        self.num_groups = num_groups
        self.mode = mode  # 'nf4' or 'int4'

    @staticmethod
    def from_fp32(fp32_array, mode='nf4', group_size=64, lib=None, pool=None):
        """Quantize FP32 to INT4/NF4."""
        if lib is None:
            lib, pool = _get_lib()

        N = fp32_array.size
        assert N % 2 == 0, "INT4 requires even number of elements"

        packed_bytes = N // 2
        num_groups = (N + group_size - 1) // group_size

        out_ptr = pool.malloc(packed_bytes)
        scales_ptr = pool.malloc(num_groups * 4)

        if mode == 'nf4':
            lib.prec_quantize_fp32_to_nf4(
                fp32_array.ptr, out_ptr, scales_ptr, N, group_size)
        else:
            lib.prec_quantize_fp32_to_int4(
                fp32_array.ptr, out_ptr, scales_ptr, N, group_size)

        return GpuArrayINT4(out_ptr, fp32_array.shape, lib, pool,
                            scales_ptr, group_size, num_groups, mode)

    def to_fp32(self, free_self=True):
        """Dequantize back to FP32."""
        from gpu_array import GpuArray, _pool as gpu_pool
        ptr = gpu_pool.malloc(self.size * 4)

        if self.mode == 'nf4':
            self._lib.prec_dequantize_nf4_to_fp32(
                self.ptr, ptr, self.scales_ptr, self.size, self.group_size)
        else:
            self._lib.prec_dequantize_int4_to_fp32(
                self.ptr, ptr, self.scales_ptr, self.size, self.group_size)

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

    for func in ['prec_quantize_fp32_to_nf4', 'prec_dequantize_nf4_to_fp32',
                  'prec_quantize_fp32_to_int4', 'prec_dequantize_int4_to_fp32']:
        fn = getattr(lib, func)
        fn.restype = None
        fn.argtypes = [_c_void_p, _c_void_p, _c_void_p, ctypes.c_int, ctypes.c_int]

    lib.prec_int4_compute_scales.restype = None
    lib.prec_int4_compute_scales.argtypes = [_c_void_p, _c_void_p, ctypes.c_int, ctypes.c_int]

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


class INT4Handler(PrecisionHandler):

    def __init__(self, mode='nf4', group_size=64):
        self._mode = mode
        self._group_size = group_size

    @property
    def name(self):
        return 'int4'

    @property
    def bits(self):
        return 4

    @property
    def bytes_per_element(self):
        # 0.5 bytes data + ~0.03 bytes scales (64 group)
        return 0.5 + 4.0 / self._group_size

    @property
    def hardware_supported(self):
        return {
            'sm_86': True,   # Ampere — INT4 tensor cores (via INT8 path)
            'sm_89': True,   # Ada
            'sm_90': True,   # Hopper
            'tensor_cores': True,  # Via INT8 2x packing
            'native_compute': False,  # Need dequant for compute
        }

    @property
    def use_cases(self):
        return ['inference', 'weight_compression', 'qlora', 'deployment']

    def quantize(self, fp32_array, **kwargs):
        """Quantize FP32 to INT4/NF4."""
        mode = kwargs.get('mode', self._mode)
        group_size = kwargs.get('group_size', self._group_size)
        lib, pool = get_lib()
        return GpuArrayINT4.from_fp32(fp32_array, mode, group_size, lib, pool)

    def dequantize(self, quantized_array, **kwargs):
        """Dequantize INT4/NF4 back to FP32."""
        return quantized_array.to_fp32(free_self=kwargs.get('free_self', True))

    def estimate_memory(self, num_params):
        info = super().estimate_memory(num_params)
        info['compression_ratio'] = '8x vs FP32'
        info['inference_only_mb'] = info['weights_mb']
        info['with_scales_mb'] = num_params * (0.5 + 4.0 / self._group_size) / (1024 * 1024)
        info['group_size'] = self._group_size
        info['mode'] = self._mode
        return info


register_precision('int4', INT4Handler)
