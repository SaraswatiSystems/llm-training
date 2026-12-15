"""
FP16 Precision Handler — 16-bit IEEE 754 Half Float

Wraps the existing GpuArrayFP16 and FP16 tensor core matmul.
Primary use: mixed-precision training (FP32 master weights + FP16 compute).
"""

from precision.base import PrecisionHandler
from precision import register_precision


class FP16Handler(PrecisionHandler):

    @property
    def name(self):
        return 'fp16'

    @property
    def bits(self):
        return 16

    @property
    def hardware_supported(self):
        return {
            'sm_86': True,   # Ampere — 142 TFLOPS tensor core
            'sm_89': True,   # Ada
            'sm_90': True,   # Hopper
            'tensor_cores': True,
            'native_compute': True,
        }

    @property
    def use_cases(self):
        return ['training_compute', 'inference', 'weight_storage', 'activation_cache']

    def quantize(self, fp32_array, **kwargs):
        """Convert FP32 GpuArray to FP16 GpuArrayFP16."""
        from gpu_array import GpuArrayFP16
        return GpuArrayFP16.from_fp32(fp32_array)

    def dequantize(self, quantized_array, **kwargs):
        """Convert FP16 GpuArrayFP16 back to FP32 GpuArray."""
        free_self = kwargs.get('free_self', True)
        return quantized_array.to_fp32(free_self=free_self)

    def matmul(self, a, b, out=None):
        """FP16 matmul via cuBLAS tensor cores (existing _fp16_matmul path)."""
        from gpu_array import GpuOps as gpu
        return gpu.matmul(a, b)  # Uses FP16 tensor cores when _fp16_matmul=True

    def estimate_memory(self, num_params):
        info = super().estimate_memory(num_params)
        # Mixed precision: FP32 master + FP16 copy + FP32 grads + FP32 optimizer
        info['mixed_precision_mb'] = num_params * (4 + 2 + 4 + 8) / (1024 * 1024)
        info['inference_only_mb'] = info['weights_mb']  # just FP16 weights
        return info


register_precision('fp16', FP16Handler)
