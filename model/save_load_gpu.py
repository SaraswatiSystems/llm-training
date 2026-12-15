"""
Binary Checkpoint Save/Load for GPU models.

Uses numpy .npz format instead of JSON for ~100x faster I/O.
Supports saving/loading GpuArray parameters directly — weights
are copied GPU→CPU→disk on save, and disk→CPU→GPU on load.

File format:
  checkpoint.npz contains:
    - param_0, param_1, ..., param_N: float32 arrays (model weights)
    - config.json: model config as JSON string (stored as byte array)
    - step: scalar int64 (training step number)
    - optimizer_m_0, ..., optimizer_m_N: AdamW first moment (optional)
    - optimizer_v_0, ..., optimizer_v_N: AdamW second moment (optional)
    - optimizer_t: scalar int64 (optimizer step count)
"""

import os
import json
import numpy as np
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpu_array import GpuArray, GpuArrayFP16, GpuArrayBF16


def save_checkpoint(model, path, config=None, step=None, optimizer=None):
    """
    Save model weights (and optionally optimizer state) to binary .npz file.

    Args:
        model:     GPU model with parameters() returning [(GpuArray, GpuArray), ...]
        path:      File path (.npz extension recommended)
        config:    Optional model config dict
        step:      Optional training step number
        optimizer: Optional AdamWGpu optimizer (saves momentum buffers)
    """
    arrays = {}

    # Save model weights (GPU → CPU → disk)
    for i, (param, _grad) in enumerate(model.parameters()):
        arrays[f'param_{i}'] = param.to_numpy(np.float32)

    # Save config as JSON bytes
    if config is not None:
        config_bytes = json.dumps(config).encode('utf-8')
        arrays['config'] = np.frombuffer(config_bytes, dtype=np.uint8)

    # Save step
    if step is not None:
        arrays['step'] = np.array([step], dtype=np.int64)

    # Save optimizer state
    if optimizer is not None:
        arrays['optimizer_t'] = np.array([optimizer.t], dtype=np.int64)
        for i, m in enumerate(optimizer.m):
            arrays[f'optimizer_m_{i}'] = m.to_numpy(np.float32)
        for i, v in enumerate(optimizer.v):
            arrays[f'optimizer_v_{i}'] = v.to_numpy(np.float32)

    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
    np.savez(path, **arrays)
    return path


def load_checkpoint(model, path, optimizer=None):
    """
    Load model weights (and optionally optimizer state) from binary .npz file.

    Args:
        model:     GPU model (must already be constructed with matching architecture)
        path:      Path to .npz checkpoint file
        optimizer: Optional AdamWGpu optimizer to restore momentum buffers

    Returns:
        dict with 'config' and 'step' if they were saved
    """
    # Handle both .npz and without extension
    if not path.endswith('.npz'):
        path = path + '.npz'

    data = np.load(path, allow_pickle=False)

    params = model.parameters()

    # Count saved params
    param_keys = sorted([k for k in data.files if k.startswith('param_')],
                        key=lambda k: int(k.split('_')[1]))

    if len(param_keys) != len(params):
        raise ValueError(
            f"Weight count mismatch: file has {len(param_keys)}, "
            f"model has {len(params)}"
        )

    # Load weights (disk → CPU → GPU)
    for i, (param, _grad) in enumerate(params):
        saved = data[f'param_{i}']
        if saved.shape != param.shape:
            raise ValueError(
                f"Shape mismatch for param {i}: file has {saved.shape}, "
                f"model has {param.shape}"
            )
        # Copy to GPU
        tmp = GpuArray.from_numpy(saved)
        param.copy_from(tmp)
        tmp.free()

    # Refresh the FP16 shadow copies used by the FP16 tensor-core matmul paths.
    # Without this a freshly loaded model runs its forward with the random FP16
    # weights created at construction time.
    if hasattr(model, 'update_fp16_weights'):
        model.update_fp16_weights()

    # Load optimizer state
    if optimizer is not None and 'optimizer_t' in data.files:
        optimizer.t = int(data['optimizer_t'][0])
        for i in range(len(optimizer.m)):
            key_m = f'optimizer_m_{i}'
            key_v = f'optimizer_v_{i}'
            if key_m in data.files:
                tmp_m = GpuArray.from_numpy(data[key_m])
                if isinstance(optimizer.m[i], (GpuArrayFP16, GpuArrayBF16)):
                    # FP16/BF16 m/v: checkpoints always store FP32, cast on load
                    optimizer.m[i].update_from_fp32(tmp_m)
                else:
                    optimizer.m[i].copy_from(tmp_m)
                tmp_m.free()
            if key_v in data.files:
                tmp_v = GpuArray.from_numpy(data[key_v])
                if isinstance(optimizer.v[i], (GpuArrayFP16, GpuArrayBF16)):
                    optimizer.v[i].update_from_fp32(tmp_v)
                else:
                    optimizer.v[i].copy_from(tmp_v)
                tmp_v.free()

    # Extract metadata
    meta = {}
    if 'config' in data.files:
        config_bytes = data['config'].tobytes()
        meta['config'] = json.loads(config_bytes.decode('utf-8'))
    if 'step' in data.files:
        meta['step'] = int(data['step'][0])

    return meta
