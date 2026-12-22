"""Shared helpers for the WMMA flash-attention NaN regression tests
(test_flash_attention_packed_docs.py, test_flash_attention_odd_seq.py).

Library override. gpu_array.py hard-codes <repo>/cuda/tensor_ops_cuda.so and
has no override of its own, so load_gpu(lib=...) redirects that one
ctypes.CDLL call (and only that one) to another build, e.g. a patched .so
built in a scratch dir. Nothing in the repo is modified.
  --lib PATH  or  WMMA_TEST_LIB=PATH   library to test (default: the repo's)
  --repo DIR  or  LLM_APP_ROOT=DIR     repo root (default: parent of this
                                       file's dir if it holds gpu_array.py)
"""
import ctypes
import os
import sys

import numpy as np

_DEFAULT_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def add_common_args(ap):
    ap.add_argument("--lib", default=os.environ.get("WMMA_TEST_LIB"),
                    help="tensor_ops_cuda.so to test (default: <repo>/cuda/tensor_ops_cuda.so)")
    ap.add_argument("--repo", default=os.environ.get("LLM_APP_ROOT"),
                    help="repo root holding gpu_array.py")
    ap.add_argument("--expect-fail", action="store_true",
                    help="self-check against the UNFIXED library: every trigger case must fail")


def load_gpu(lib=None, repo=None):
    """Import gpu_array against `lib`. Returns (gpu_array module, resolved lib path)."""
    if repo is None:
        parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        repo = parent if os.path.exists(os.path.join(parent, "gpu_array.py")) else _DEFAULT_REPO
    repo = os.path.abspath(repo)
    default_so = os.path.join(repo, "cuda", "tensor_ops_cuda.so")
    target = os.path.abspath(lib) if lib else default_so
    if not os.path.exists(target):
        raise SystemExit("library not found: %s" % target)
    if "gpu_array" in sys.modules:
        raise SystemExit("gpu_array already imported; cannot redirect the library")
    sys.path.insert(0, repo)
    real_cdll = ctypes.CDLL
    seen = []

    def _cdll(name, *a, **kw):
        if isinstance(name, str) and os.path.basename(name) == "tensor_ops_cuda.so":
            seen.append(name)
            name = target
        return real_cdll(name, *a, **kw)

    ctypes.CDLL = _cdll
    try:
        import gpu_array
    finally:
        ctypes.CDLL = real_cdll
    if len(seen) != 1:
        raise SystemExit("expected exactly one tensor_ops_cuda.so load, saw %r" % (seen,))
    loaded = getattr(gpu_array._lib, "_name", None)
    if loaded != target:
        raise SystemExit("library redirect failed: loaded %r, wanted %r" % (loaded, target))
    print("library under test: %s" % target)
    return gpu_array, target


def mask(B, H, S, doc_ids):
    """(BH, S, S) bool: key j visible from query i. Batch row of bh is bh // H."""
    m = np.tril(np.ones((S, S), dtype=bool))[None].repeat(B * H, axis=0)
    if doc_ids is not None:
        d = doc_ids.reshape(B, S)
        m &= np.repeat(d[:, :, None] == d[:, None, :], H, axis=0)
    return m


def reference(Q, K, V, dO, scale, msk):
    """FP64 attention forward + backward. Returns O, dQ, dK, dV."""
    Q, K, V, dO = (x.astype(np.float64) for x in (Q, K, V, dO))
    s = np.where(msk, np.matmul(Q, K.transpose(0, 2, 1)) * scale, -np.inf)
    s -= s.max(axis=-1, keepdims=True)
    P = np.exp(s)
    P /= P.sum(axis=-1, keepdims=True)
    O = np.matmul(P, V)
    dP = np.matmul(dO, V.transpose(0, 2, 1))
    dS = P * (dP - (dP * P).sum(axis=-1, keepdims=True))
    return (O, np.matmul(dS, K) * scale, np.matmul(dS.transpose(0, 2, 1), Q) * scale,
            np.matmul(P.transpose(0, 2, 1), dO))


# Absolute floor for the relative error, as a fraction of the norm of the
# tensor that sets the natural scale (dO for gradients, V for O). Without it a
# reference that is exactly or nearly 0 (S=1: softmax over one key has dS = 0,
# so dQ = dK = 0; a 1-token document likewise) turns FP16 rounding noise into
# a huge "relative" error. Expected noise at S=1 is ~2.5e-4 * ||dO|| (reviewer
# emulation), i.e. ~2.5e-3 after this floor, against a 2e-2 tolerance. The
# floor only binds when ||ref|| < FLOOR_FRAC * ||scale tensor||; rel() reports
# whether it did so the output shows where the check was loosened.
FLOOR_FRAC = 0.1


def rel(a, ref, scale_norm):
    """Returns (error, floor_used). error = ||a-ref|| / max(||ref||, FLOOR_FRAC*scale_norm)."""
    rn = float(np.linalg.norm(ref))
    floor = FLOOR_FRAC * float(scale_norm)
    den = max(rn, floor, 1e-300)
    return float(np.linalg.norm(a.astype(np.float64) - ref)) / den, rn < floor


def fmt(e_f):
    e, floored = e_f
    return "%.2e%s" % (e, "(floor)" if floored else "")
