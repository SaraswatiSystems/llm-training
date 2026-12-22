/* smem_poison.cu -- TEST-ONLY helper for test_flash_attention_odd_seq.py.
 *
 * Fills the dynamic shared memory of every SM with a chosen 16-bit pattern
 * (default FP16 quiet NaN 0x7E00), so that the next kernel that runs with the
 * same dynamic shared-memory size starts from poisoned "stale" contents.
 *
 * NOT part of the training or serving libraries. It is built by the test into
 * a temp dir (nvcc -shared -Xcompiler -fPIC -O3 -arch=sm_86) and must never be
 * added to cuda/Makefile.cuda or linked into cuda/tensor_ops_cuda.so.
 *
 * Size and launch shape mirror the WMMA backward wrappers in
 * cuda/tensor_ops_cuda.cu (cuda_wmma_flash_attention_backward_dev and
 * cuda_wmma_flash_attention_backward_fp16qkv_dev, as of 2026-12-18):
 *   threads = 512, no static __shared__, one `extern __shared__ char[]`,
 *   smem_bytes = 4*(64*dk)*sizeof(half)      Q_s K_s V_s dO_s
 *              + 64*64*sizeof(float)          S_s
 *              + 64*64*sizeof(half)           Ph_dSh   <- the stale-read buffer
 *              + 64*dk*sizeof(float)          dQ_s
 *              + 3*64*sizeof(float)           D_s m_s l_s
 *   = 74496 bytes at dk=64; Ph_dSh = bytes [49152, 57344).
 * 74496 B > 50 KB, so only one such block fits on an SM at a time (100 KB of
 * shared memory per SM on sm_86).
 */
#include <cuda_runtime.h>

#define POISON_BR 64
#define POISON_BC 64
#define POISON_THREADS 512

extern "C" int smem_poison_bwd_bytes(int dk) {
    return (POISON_BR * dk + POISON_BC * dk + POISON_BC * dk + POISON_BR * dk) * 2
         + (POISON_BR * POISON_BC) * 4
         + (POISON_BR * POISON_BC) * 2
         + (POISON_BR * dk) * 4
         + (POISON_BR + POISON_BR + POISON_BR) * 4;
}

__global__ void smem_poison_kernel(int n_half, unsigned short pattern, int passes,
                                   unsigned long long* verified) {
    extern __shared__ unsigned short smem_poison[];
    volatile unsigned short* s = smem_poison;
    int tid = threadIdx.x;
    /* Several passes: keeps each block alive long enough that the whole first
     * wave (one block per SM) is resident at once, so no SM is skipped. */
    for (int p = 0; p < passes; p++) {
        for (int i = tid; i < n_half; i += blockDim.x) s[i] = pattern;
        __syncthreads();
    }
    /* Read back: proves the stores happened (and stops them being elided). */
    unsigned int good = 0;
    for (int i = tid; i < n_half; i += blockDim.x) good += (s[i] == pattern);
    if (good) atomicAdd(verified, (unsigned long long)good);
}

/* Poison `blocks` blocks of `smem_bytes` dynamic shared memory each, on the
 * default stream, and wait for completion. Returns the number of 16-bit words
 * read back as `pattern` (expected blocks * smem_bytes/2), or -(cudaError) on
 * failure. The caller must have synchronised its own streams first. */
extern "C" long long smem_poison_run(int blocks, int smem_bytes, unsigned int pattern, int passes) {
    cudaError_t e;
    unsigned long long* d_cnt = 0;
    unsigned long long h_cnt = 0;
    if (blocks <= 0 || smem_bytes <= 0 || (smem_bytes & 1)) return -(long long)cudaErrorInvalidValue;
    if ((e = cudaDeviceSynchronize()) != cudaSuccess) return -(long long)e;
    if ((e = cudaMalloc(&d_cnt, sizeof(h_cnt))) != cudaSuccess) return -(long long)e;
    if ((e = cudaMemset(d_cnt, 0, sizeof(h_cnt))) != cudaSuccess) goto fail;
    if ((e = cudaFuncSetAttribute(smem_poison_kernel,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  smem_bytes)) != cudaSuccess) goto fail;
    smem_poison_kernel<<<blocks, POISON_THREADS, smem_bytes, 0>>>(
        smem_bytes / 2, (unsigned short)pattern, passes, d_cnt);
    if ((e = cudaGetLastError()) != cudaSuccess) goto fail;
    if ((e = cudaDeviceSynchronize()) != cudaSuccess) goto fail;
    if ((e = cudaMemcpy(&h_cnt, d_cnt, sizeof(h_cnt), cudaMemcpyDeviceToHost)) != cudaSuccess) goto fail;
    cudaFree(d_cnt);
    return (long long)h_cnt;
fail:
    cudaFree(d_cnt);
    return -(long long)e;
}
