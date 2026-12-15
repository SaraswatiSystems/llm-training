"""
Abstract base class for precision handlers.

Each precision module implements this interface to provide:
- Quantize: FP32 -> target precision
- Dequantize: target precision -> FP32
- Storage: GPU array class at target precision
- Compute: Matmul and element-wise ops at target precision
- Metadata: bits, bytes, hardware support, use cases
"""

from abc import ABC, abstractmethod


class PrecisionHandler(ABC):
    """Base class for all precision handlers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Precision name (e.g., 'fp16', 'int4')."""
        pass

    @property
    @abstractmethod
    def bits(self) -> int:
        """Bits per element."""
        pass

    @property
    def bytes_per_element(self) -> float:
        """Bytes per element (can be fractional for sub-byte types like INT4)."""
        return self.bits / 8

    @property
    @abstractmethod
    def hardware_supported(self) -> dict:
        """Hardware support info.

        Returns dict like:
            {
                'sm_86': True,   # Ampere (RTX 3090)
                'sm_89': True,   # Ada (RTX 4090)
                'sm_90': True,   # Hopper (H100)
                'tensor_cores': True,
                'native_compute': True,  # Can compute natively (vs need dequant)
            }
        """
        pass

    @property
    @abstractmethod
    def use_cases(self) -> list:
        """Recommended use cases (e.g., ['inference', 'weight_storage'])."""
        pass

    @abstractmethod
    def quantize(self, fp32_array, **kwargs):
        """Convert FP32 GpuArray to this precision.

        Args:
            fp32_array: GpuArray in FP32
            **kwargs: Precision-specific options (group_size, calibration data, etc.)

        Returns:
            Quantized array (type depends on precision)
        """
        pass

    @abstractmethod
    def dequantize(self, quantized_array, **kwargs):
        """Convert from this precision back to FP32 GpuArray.

        Args:
            quantized_array: Array in this precision
            **kwargs: Precision-specific options

        Returns:
            GpuArray in FP32
        """
        pass

    def matmul(self, a, b, out=None):
        """Matrix multiply at this precision (optional override).

        Default: dequantize both to FP32, matmul, re-quantize.
        Optimized precisions override with native compute.
        """
        raise NotImplementedError(
            f"Native matmul not implemented for {self.name}. "
            f"Dequantize to FP32 first."
        )

    def estimate_memory(self, num_params):
        """Estimate GPU memory for storing num_params at this precision.

        Returns:
            dict with 'weights_mb', 'with_optimizer_mb' (if applicable)
        """
        weight_bytes = num_params * self.bytes_per_element
        weight_mb = weight_bytes / (1024 * 1024)

        return {
            'weights_mb': weight_mb,
            'weights_gb': weight_mb / 1024,
            'num_params': num_params,
            'precision': self.name,
            'bits': self.bits,
        }

    def __repr__(self):
        return f"<{self.__class__.__name__}(name={self.name}, bits={self.bits})>"
