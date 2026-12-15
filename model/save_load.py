"""
Model Save/Load — JSON with NumPy array support.

Saves all trainable parameters as nested lists to a JSON file.
Works with any model that implements parameters() returning
a list of (param, grad) tuples where params are numpy arrays.
"""

import json
import os
import numpy as np


def save_model(model, path, config=None, step=None):
    """
    Save model weights to a JSON file.

    Args:
        model:  Any model with a parameters() method
        path:   File path to save to
        config: Optional dict of model config (for reconstruction)
        step:   Optional training step number
    """
    weights = []
    for param, grad in model.parameters():
        # Convert numpy arrays to nested lists for JSON serialization
        if isinstance(param, np.ndarray):
            weights.append(param.tolist())
        else:
            weights.append(param)

    data = {
        'weights': weights,
    }
    if config is not None:
        data['config'] = config
    if step is not None:
        data['step'] = step

    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f)

    return path


def load_model(model, path):
    """
    Load model weights from a JSON file.

    Args:
        model: Any model with a parameters() method (must already be constructed)
        path:  File path to load from

    Returns:
        dict with 'config' and 'step' if they were saved, else empty dict
    """
    with open(path, 'r') as f:
        data = json.load(f)

    weights = data['weights']
    params = model.parameters()

    if len(weights) != len(params):
        raise ValueError(
            f"Weight count mismatch: file has {len(weights)}, "
            f"model has {len(params)}"
        )

    for i, (param, grad) in enumerate(params):
        saved = weights[i]
        if isinstance(param, np.ndarray):
            # Load directly into the numpy array
            param[:] = np.asarray(saved, dtype=param.dtype)
        elif isinstance(param[0], list):
            # 2D parameter (legacy list format)
            for r in range(len(param)):
                for c in range(len(param[r])):
                    param[r][c] = saved[r][c]
        else:
            # 1D parameter (legacy list format)
            for j in range(len(param)):
                param[j] = saved[j]

    meta = {}
    if 'config' in data:
        meta['config'] = data['config']
    if 'step' in data:
        meta['step'] = data['step']
    return meta
