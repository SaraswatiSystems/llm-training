"""
Raw Binary Checkpoint — Zero-Copy Save/Load for GPU models.

Stores weights as a contiguous linear bitstream that mirrors GPU memory layout.
No headers, no compression, no serialization — the file IS the memory.

Save: GPU → CPU (cudaMemcpy D2H) → disk (write)
Load: disk → mmap → GPU (cudaMemcpy H2D from mapped pages)

The mmap path avoids read() + numpy parsing. OS pages in data on demand
and cudaMemcpy pulls directly from mapped pages.

File format (.rawmodel):
  Bytes 0-7:     magic "RAWMODEL" (8 bytes)
  Bytes 8-11:    version (uint32 = 1)
  Bytes 12-15:   n_params (uint32, number of parameter tensors)
  Bytes 16-19:   n_optim (uint32, number of optimizer pairs, 0 if none)
  Bytes 20-23:   step (uint32)
  Bytes 24-27:   optimizer_t (uint32)
  Bytes 28-31:   config_len (uint32, length of config JSON)
  Bytes 32-35:   reserved (uint32)
  Bytes 36..:    index table: n_params × (ndim, shape[0..3], offset, size_bytes)
                 each entry = 4 + 4×4 + 8 + 8 = 36 bytes
  Then:          config JSON (config_len bytes, padded to 64-byte alignment)
  Then:          raw weight data (contiguous float32, 64-byte aligned)
  Then:          raw optimizer m data (if n_optim > 0)
  Then:          raw optimizer v data (if n_optim > 0)
"""

import os
import json
import struct
import mmap
import numpy as np
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpu_array import GpuArray

MAGIC = b"RAWMODEL"
VERSION = 1


def _align64(offset):
    """Align offset to 64-byte boundary."""
    return (offset + 63) & ~63


def save_raw(model, path, config=None, step=0, optimizer=None):
    """Save model to raw binary format. GPU → disk with minimal overhead."""
    params = model.parameters()
    n_params = len(params)
    opt_t = 0
    n_optim = 0

    if optimizer is not None and hasattr(optimizer, 'm'):
        n_optim = len(optimizer.m)
        opt_t = optimizer.t

    config_json = json.dumps(config or {}).encode('utf-8')
    config_len = len(config_json)

    # Build index: gather shapes and compute offsets
    index_size = n_params * 36  # 36 bytes per entry
    header_size = 36  # fixed header
    config_start = _align64(header_size + index_size)
    data_start = _align64(config_start + config_len)

    # Compute per-param sizes and offsets
    entries = []
    offset = data_start
    for param, _grad in params:
        shape = param.shape
        ndim = len(shape)
        size_bytes = int(np.prod(shape)) * 4  # float32
        entries.append((ndim, shape, offset, size_bytes))
        offset += size_bytes
    offset = _align64(offset)

    # Optimizer m offsets
    m_entries = []
    if n_optim > 0:
        for m in optimizer.m:
            shape = m.shape
            ndim = len(shape)
            size_bytes = int(np.prod(shape)) * 4
            m_entries.append((ndim, shape, offset, size_bytes))
            offset += size_bytes
        offset = _align64(offset)

    # Optimizer v offsets
    v_entries = []
    if n_optim > 0:
        for v in optimizer.v:
            shape = v.shape
            ndim = len(shape)
            size_bytes = int(np.prod(shape)) * 4
            v_entries.append((ndim, shape, offset, size_bytes))
            offset += size_bytes

    total_size = offset

    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)

    with open(path, 'wb') as f:
        # Header
        f.write(MAGIC)
        f.write(struct.pack('<I', VERSION))
        f.write(struct.pack('<I', n_params))
        f.write(struct.pack('<I', n_optim))
        f.write(struct.pack('<I', step))
        f.write(struct.pack('<I', opt_t))
        f.write(struct.pack('<I', config_len))
        f.write(struct.pack('<I', 0))  # reserved

        # Index table
        for ndim, shape, off, sz in entries:
            s = list(shape) + [0] * (4 - len(shape))
            f.write(struct.pack('<I', ndim))
            f.write(struct.pack('<4I', *s))
            f.write(struct.pack('<Q', off))
            f.write(struct.pack('<Q', sz))

        # Pad to config_start
        f.write(b'\x00' * (config_start - f.tell()))

        # Config JSON
        f.write(config_json)

        # Pad to data_start
        f.write(b'\x00' * (data_start - f.tell()))

        # Bulk write: concatenate all GPU→CPU copies into one buffer, single write
        all_arrays = []
        for param, _grad in params:
            all_arrays.append(param.to_numpy(np.float32))

        if n_optim > 0:
            for m in optimizer.m:
                all_arrays.append(m.to_numpy(np.float32))
            for v in optimizer.v:
                all_arrays.append(v.to_numpy(np.float32))

        # Single contiguous buffer → single write() syscall
        buf = np.concatenate([a.ravel() for a in all_arrays])
        f.write(buf.tobytes())

    return path


def load_raw(model, path, optimizer=None):
    """Load model from raw binary using mmap. Zero-copy: mmap → cudaMemcpy."""
    file_size = os.path.getsize(path)

    with open(path, 'rb') as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)

        # Read header
        magic = mm[0:8]
        if magic != MAGIC:
            raise ValueError(f"Not a raw model file (magic={magic})")

        version = struct.unpack_from('<I', mm, 8)[0]
        n_params = struct.unpack_from('<I', mm, 12)[0]
        n_optim = struct.unpack_from('<I', mm, 16)[0]
        step = struct.unpack_from('<I', mm, 20)[0]
        opt_t = struct.unpack_from('<I', mm, 24)[0]
        config_len = struct.unpack_from('<I', mm, 28)[0]

        # Read index
        entries = []
        idx_offset = 36
        for i in range(n_params):
            ndim = struct.unpack_from('<I', mm, idx_offset)[0]
            s = struct.unpack_from('<4I', mm, idx_offset + 4)
            off = struct.unpack_from('<Q', mm, idx_offset + 20)[0]
            sz = struct.unpack_from('<Q', mm, idx_offset + 28)[0]
            shape = tuple(s[:ndim])
            entries.append((shape, off, sz))
            idx_offset += 36

        # Read config
        config_start = _align64(36 + n_params * 36)
        config_json = mm[config_start:config_start + config_len].decode('utf-8')
        config = json.loads(config_json) if config_json else {}

        # Load weights: mmap → numpy view → cudaMemcpy to GPU
        params = model.parameters()
        if len(params) != n_params:
            raise ValueError(f"Param count mismatch: file={n_params}, model={len(params)}")

        for i, (param, _grad) in enumerate(params):
            shape, off, sz = entries[i]
            if shape != param.shape:
                raise ValueError(f"Shape mismatch param {i}: file={shape}, model={param.shape}")
            # Zero-copy: numpy array backed by mmap'd pages
            arr = np.frombuffer(mm[off:off + sz], dtype=np.float32).reshape(shape)
            tmp = GpuArray.from_numpy(arr)
            param.copy_from(tmp)
            tmp.free()

        # Load optimizer
        if optimizer is not None and n_optim > 0:
            optimizer.t = opt_t
            # Read optimizer index (m entries follow weight entries in the file)
            # We need to figure out m and v offsets from the data layout
            # m starts after weights (aligned), v starts after m (aligned)
            m_off_base = entries[-1][1] + entries[-1][2]
            m_off_base = _align64(m_off_base)

            for i in range(len(optimizer.m)):
                shape = optimizer.m[i].shape
                sz = int(np.prod(shape)) * 4
                arr = np.frombuffer(mm[m_off_base:m_off_base + sz],
                                    dtype=np.float32).reshape(shape)
                tmp = GpuArray.from_numpy(arr)
                optimizer.m[i].copy_from(tmp)
                tmp.free()
                m_off_base += sz

            v_off_base = _align64(m_off_base)
            for i in range(len(optimizer.v)):
                shape = optimizer.v[i].shape
                sz = int(np.prod(shape)) * 4
                arr = np.frombuffer(mm[v_off_base:v_off_base + sz],
                                    dtype=np.float32).reshape(shape)
                tmp = GpuArray.from_numpy(arr)
                optimizer.v[i].copy_from(tmp)
                tmp.free()
                v_off_base += sz

        mm.close()

    meta = {'config': config, 'step': step}
    return meta
