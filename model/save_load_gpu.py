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


# Temp files of an in-progress save: "<dir>/.tmp-ckpt.<pid>.<final name>".
# Hidden (leading dot) so `step_*.npz` / `*.npz` globs and `ls` never pick one
# up as a checkpoint; still ends in ".npz" so zip/npz helpers accept the name.
CKPT_TMP_PREFIX = ".tmp-ckpt."


def checkpoint_final_path(path):
    """The file name np.savez(path) would have written: '.npz' appended if absent."""
    path = os.fspath(path)
    return path if path.endswith('.npz') else path + '.npz'


def checkpoint_tmp_path(path, pid=None):
    """Temp file used while writing checkpoint `path`: same directory (so that
    os.replace is a rename on one filesystem), hidden, tagged with the writer's pid."""
    final = checkpoint_final_path(path)
    d, base = os.path.split(final)
    return os.path.join(d, f"{CKPT_TMP_PREFIX}{os.getpid() if pid is None else pid}.{base}")


def is_checkpoint_tmp(path):
    """True for the temp file of an unfinished save (never a loadable checkpoint)."""
    return os.path.basename(os.fspath(path)).startswith(CKPT_TMP_PREFIX)


def _fsync_path(path, directory=False):
    fd = os.open(path, os.O_RDONLY | (os.O_DIRECTORY if directory else 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_npz(path, arrays, post_write=None):
    """Write `arrays` as an .npz so that the final name only ever holds a complete
    file: np.savez into a temp file in the same directory, optional
    `post_write(tmp_path)` (e.g. append one more zip member), fsync, os.replace
    onto the final name, fsync the directory.

    A crash or kill at any point leaves the final name either absent or holding
    the complete previous or the complete new checkpoint. On an exception the temp
    file is removed and the exception re-raised; after SIGKILL / power loss the
    temp file stays behind (see clean_stale_checkpoint_tmp).

    Disk: while saving, the directory holds the old file AND the temp copy
    (GPT-2 Large: 8.6 GB extra, transiently). Returns the final path.
    """
    final = checkpoint_final_path(path)
    d = os.path.dirname(final) or '.'
    os.makedirs(d, exist_ok=True)
    tmp = checkpoint_tmp_path(final)
    try:
        # A file object, not a name: np.savez appends '.npz' to names only.
        with open(tmp, 'wb') as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        if post_write is not None:
            post_write(tmp)
            _fsync_path(tmp)
        os.replace(tmp, final)
    except BaseException:
        try:
            os.remove(tmp)
        except FileNotFoundError:
            pass
        raise
    try:
        _fsync_path(d, directory=True)   # make the rename itself durable
    except OSError as e:
        # The checkpoint is complete under its final name; only the durability of
        # the rename across a power loss is not confirmed (e.g. a filesystem
        # without directory fsync). Not a reason to fail the save.
        print(f"  [Checkpoint] WARNING: directory fsync of {d} failed: {e!r}")
    return final


def clean_stale_checkpoint_tmp(checkpoint_dir):
    """Deal with temp files left by a save that was killed. Returns log lines.

    A temp file whose writer pid is gone is deleted. One whose pid is alive (and
    is not this process) may belong to a run that is saving right now, so it is
    left alone and reported. Temp files are never loadable checkpoints.
    """
    msgs = []
    try:
        names = sorted(os.listdir(checkpoint_dir))
    except (FileNotFoundError, NotADirectoryError):
        return msgs
    for name in names:
        if not name.startswith(CKPT_TMP_PREFIX):
            continue
        full = os.path.join(checkpoint_dir, name)
        if not os.path.isfile(full):
            continue
        pid_s = name[len(CKPT_TMP_PREFIX):].split('.', 1)[0]
        pid = int(pid_s) if pid_s.isdigit() else None
        alive = False
        if pid is not None and pid != os.getpid():
            try:
                os.kill(pid, 0)
                alive = True
            except ProcessLookupError:
                alive = False
            except PermissionError:
                alive = True
        size_mb = os.path.getsize(full) / 1e6
        if alive:
            msgs.append(f"  [Checkpoint] WARNING: temp file {full} ({size_mb:.1f} MB) belongs to "
                        f"live pid {pid} (another run saving into this directory?); left alone")
            continue
        try:
            os.remove(full)
            msgs.append(f"  [Checkpoint] Removed stale temp file {full} ({size_mb:.1f} MB) left by "
                        f"an interrupted save (pid {pid_s}, not running); it was never a checkpoint")
        except OSError as e:
            msgs.append(f"  [Checkpoint] WARNING: could not remove stale temp file {full}: {e!r}")
    return msgs


def save_checkpoint(model, path, config=None, step=None, optimizer=None, post_write=None):
    """
    Save model weights (and optionally optimizer state) to binary .npz file.

    Args:
        model:     GPU model with parameters() returning [(GpuArray, GpuArray), ...]
        path:      File path (.npz extension recommended)
        config:    Optional model config dict
        step:      Optional training step number
        optimizer: Optional AdamWGpu optimizer (saves momentum buffers)
        post_write: Optional callable(tmp_path), run on the complete temp file
                   before it is renamed onto `path` (the trainer appends its
                   best_val_loss member there).

    Atomic (see atomic_write_npz): `path` is never left half-written.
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

    atomic_write_npz(path, arrays, post_write=post_write)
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
    if is_checkpoint_tmp(path):
        raise ValueError(f"{path} is the temp file of an interrupted checkpoint save, "
                         f"not a checkpoint")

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
