"""
FP32 Precision Handler — 32-bit IEEE 754 Float

Wraps the existing GpuArray (FP32) infrastructure.
This is the default precision for training.
"""

from precision.base import PrecisionHandler
from precision import register_precision


class FP32Handler(PrecisionHandler):

    @property
    def name(self):
        return 'fp32'

    @property
    def bits(self):
        return 32

    @property
    def hardware_supported(self):
        return {
            'sm_86': True,   # Ampere — 35.6 TFLOPS
            'sm_89': True,   # Ada
            'sm_90': True,   # Hopper
            'tensor_cores': True,
            'native_compute': True,
        }

    @property
    def use_cases(self):
        return ['training', 'inference', 'fine_tuning', 'reference']

    def quantize(self, fp32_array, **kwargs):
        """No-op: already FP32."""
        return fp32_array

    def dequantize(self, quantized_array, **kwargs):
        """No-op: already FP32."""
        return quantized_array

    def matmul(self, a, b, out=None):
        """FP32 matmul via existing cuBLAS sgemm."""
        from gpu_array import GpuOps as gpu
        return gpu.matmul(a, b)

    def estimate_memory(self, num_params):
        info = super().estimate_memory(num_params)
        # FP32 training: weights + grads + optimizer (Adam: 2 states)
        info['training_mb'] = info['weights_mb'] * 4  # W + G + M + V
        info['training_gb'] = info['training_mb'] / 1024
        return info


register_precision('fp32', FP32Handler)
