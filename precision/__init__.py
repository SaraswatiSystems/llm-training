"""
Multi-Precision Support for LLM Training Framework

Configurable precision system supporting INT4 through FP128.
Each precision module provides quantize/dequantize, storage, and compute ops.

Usage:
    from precision import PrecisionConfig, get_precision

    # Get a precision handler
    p = get_precision('bf16')
    quantized = p.quantize(fp32_gpu_array)
    restored = p.dequantize(quantized)

    # List available precisions
    from precision import PRECISION_REGISTRY
    print(PRECISION_REGISTRY.keys())

    # Auto-select best precision for hardware
    from precision import auto_select
    p = auto_select(task='training', vram_gb=24, model_params=719e6)
"""

from enum import Enum


class PrecisionType(Enum):
    """Supported precision types."""
    INT4 = 'int4'      # 4-bit integer (NF4/INT4), 0.5 bytes/element
    INT8 = 'int8'      # 8-bit integer, 1 byte/element
    FP8 = 'fp8'        # 8-bit float (E4M3/E5M2), 1 byte/element
    FP16 = 'fp16'      # 16-bit float (IEEE 754), 2 bytes/element
    BF16 = 'bf16'      # 16-bit bfloat (brain float), 2 bytes/element
    FP32 = 'fp32'      # 32-bit float (IEEE 754), 4 bytes/element
    FP64 = 'fp64'      # 64-bit float (double), 8 bytes/element
    FP128 = 'fp128'    # 128-bit float (quad, software), 16 bytes/element


# Maps precision name -> handler class (populated by each module on import)
PRECISION_REGISTRY = {}


def register_precision(name, cls):
    """Register a precision handler class."""
    PRECISION_REGISTRY[name] = cls


def get_precision(name):
    """Get a precision handler by name.

    Args:
        name: One of 'int4', 'int8', 'fp8', 'fp16', 'bf16', 'fp32', 'fp64', 'fp128'

    Returns:
        PrecisionHandler instance
    """
    if name not in PRECISION_REGISTRY:
        # Lazy import the module to trigger registration
        _lazy_import(name)
    if name not in PRECISION_REGISTRY:
        raise ValueError(f"Unknown precision '{name}'. Available: {list(PRECISION_REGISTRY.keys())}")
    return PRECISION_REGISTRY[name]()


def _lazy_import(name):
    """Import a precision module to trigger registration."""
    import importlib
    try:
        importlib.import_module(f'precision.{name}')
    except ImportError:
        pass


def list_precisions():
    """List all available precisions with their properties."""
    # Force load all modules
    for name in ['int4', 'int8', 'fp8', 'fp16', 'bf16', 'fp32', 'fp64', 'fp128']:
        _lazy_import(name)

    info = []
    for name, cls in sorted(PRECISION_REGISTRY.items(), key=lambda x: cls.bytes_per_element if hasattr((cls := x[1]), 'bytes_per_element') else 0):
        handler = cls()
        info.append({
            'name': name,
            'bits': handler.bits,
            'bytes_per_element': handler.bytes_per_element,
            'hardware_supported': handler.hardware_supported,
            'use_cases': handler.use_cases,
        })
    return info


def auto_select(task='training', vram_gb=24, model_params=100e6, arch='sm_86'):
    """Auto-select best precision based on task and hardware.

    Args:
        task: 'training', 'inference', 'fine_tuning'
        vram_gb: Available GPU VRAM in GB
        model_params: Number of model parameters
        arch: GPU architecture (sm_86=Ampere, sm_89=Ada, sm_90=Hopper)

    Returns:
        Recommended precision name string
    """
    param_bytes_fp32 = model_params * 4
    param_gb_fp32 = param_bytes_fp32 / (1024**3)

    if task == 'training':
        # Training needs higher precision for gradient accuracy
        # FP32 weights + FP16/BF16 matmuls is the sweet spot
        if param_gb_fp32 * 8 > vram_gb:  # weights + grads + optimizer > VRAM
            return 'bf16'  # mixed precision training
        return 'fp32'  # full precision training

    elif task == 'inference':
        # Inference can use lower precision
        if param_gb_fp32 > vram_gb:
            return 'int4'  # model doesn't fit, need aggressive quantization
        elif param_gb_fp32 > vram_gb * 0.5:
            return 'int8'  # tight fit, use INT8
        elif arch >= 'sm_90':
            return 'fp8'   # Hopper has native FP8
        return 'fp16'      # default inference precision

    elif task == 'fine_tuning':
        if param_gb_fp32 * 4 > vram_gb:
            return 'int4'  # QLoRA-style: INT4 base + FP16 adapters
        return 'bf16'      # full fine-tuning with BF16

    return 'fp32'


# Import all precision modules to populate registry
def load_all():
    """Force-load all precision modules."""
    for name in ['int4', 'int8', 'fp8', 'fp16', 'bf16', 'fp32', 'fp64', 'fp128']:
        _lazy_import(name)
