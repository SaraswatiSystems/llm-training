"""A CUDA OOM must abort loudly, never print a number.

Before this gate (bug-silent-cuda-oom, found 2026-09-21 by benchmark-verifier):
CUDA_CHECK fprintf'd and fell through, cudaMalloc returned NULL, VRAMPool stored
`_alloc_size[None]` and handed `None` back as a device pointer -- so a run that
never allocated its memory still printed
    Step 1/30 | Loss: 9.5842 | Grad: 0.00 | 24299 tok/s | GPU: 0.0GB free

The assertions below are deliberately about OUTPUT, not just exit status: the
danger is a benchmark-shaped line, so the test fails if "tok/s" appears at all.

vLLM-safe by construction: each case makes ONE bounded allocation request for
memory that cudaMemGetInfo already reports as free, in a subprocess. It never
loops to exhaustion and never evicts a co-resident process.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# One oversized request, sized from what the driver says is free.
_CHILD = """
import sys
sys.path.insert(0, {root!r})
from gpu_array import _lib, _pool
free = _lib.cuda_mem_free()
# Ask for more than exists: guaranteed to fail, guaranteed not to evict anyone.
_pool.malloc(int(free) + (4 << 30))
print("tok/s")  # must never be reached
"""


def _run_child(code):
    return subprocess.run([sys.executable, "-c", code],
                          capture_output=True, text=True, timeout=300, cwd=ROOT)


def test_oom_raises_and_prints_no_number():
    r = _run_child(_CHILD.format(root=ROOT))
    assert r.returncode != 0, (
        f"process exited 0 on an impossible allocation\nstdout: {r.stdout}")
    assert "MemoryError" in r.stderr, (
        f"expected MemoryError, got:\n{r.stderr[-2000:]}")
    assert "tok/s" not in r.stdout, (
        f"OOMed run still emitted benchmark-shaped output:\n{r.stdout}")


def test_pool_not_poisoned_after_failed_malloc():
    """The failed alloc must not enter pool bookkeeping.

    Regression guard for the specific mechanism: _alloc_size[None] = bkt makes a
    later free(None) push None onto the free list, after which every malloc of
    that bucket returns None as a cache HIT with _hits climbing normally.
    """
    code = """
import sys
sys.path.insert(0, {root!r})
from gpu_array import _lib, _pool
free = _lib.cuda_mem_free()
try:
    _pool.malloc(int(free) + (4 << 30))
except MemoryError:
    pass
assert None not in _pool._alloc_size, "None leaked into VRAMPool._alloc_size"
for bkt, lst in _pool._free.items():
    assert None not in lst, f"None leaked into VRAMPool free list for bucket {{bkt}}"
# A normal allocation must still work afterwards.
p = _pool.malloc(1024)
assert p, "pool unusable after a failed allocation"
print("POOL_CLEAN")
""".format(root=ROOT)
    r = _run_child(code)
    assert r.returncode == 0, f"pool check failed:\nstdout:{r.stdout}\nstderr:{r.stderr[-2000:]}"
    assert "POOL_CLEAN" in r.stdout


if __name__ == "__main__":
    test_oom_raises_and_prints_no_number()
    print("OOM fails loudly and prints no number")
    test_pool_not_poisoned_after_failed_malloc()
    print("VRAMPool not poisoned by a failed malloc")
    print("PASS")
