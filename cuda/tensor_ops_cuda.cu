/**
 * tensor_ops_cuda.cu — CUDA GPU Kernels for Tensor Operations (Phase 5)
 *
 * All GPU compute uses float32 for performance (RTX 3090: 35.6 TFLOPS FP32).
 * The Python ctypes layer handles float64 <-> float32 conversion.
 *
 * Architecture:
 *   - Simple GPU memory manager: allocate/free/transfer via exported C functions
 *   - cuBLAS for matmul (sgemm for 2D, stridedBatched for 3D/4D)
 *   - Custom kernels for activations, softmax, layernorm, cross-entropy
 *   - All extern "C" functions operate on host float* arrays (copy to/from GPU internally)
 *     OR on device pointers when using the persistent buffer API
 *
 * Build:
 *   nvcc -shared -Xcompiler -fPIC -O3 -o tensor_ops_cuda.so tensor_ops_cuda.cu -lcublas
 */

#include <cuda_runtime.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BLOCK_SIZE 256
#define MAX_THREADS_PER_BLOCK 1024

/* ================================================================
 * Error checking macro
 * ================================================================ */
/* Sticky error flag (fail loudly on out-of-memory).
 *
 * CUDA_CHECK used to fprintf and fall through, so a failed cudaMalloc returned
 * NULL and training carried on printing plausible numbers from a run that never
 * allocated its memory (found 2026-09-21 in a benchmark re-run; the tell was
 * "Grad: 0.00" next to a healthy-looking tok/s).
 *
 * The store below sits INSIDE the already-existing failure branch, so a healthy
 * run executes zero extra instructions and zero extra syncs. Python polls it at
 * the one sync point that already exists per step (GpuOps.sync). Per-launch
 * cudaGetLastError (0.3-0.9 ms/step) and per-launch stream syncs (1.5-2.5x
 * regression) were both measured/estimated and rejected — see
 * docs/optimisation.md, "Fail-Loud CUDA Errors". */
static cudaError_t g_sticky_err = cudaSuccess;
static char g_sticky_msg[512] = {0};

#define STICKY_RECORD(fmt, ...) do { \
    if (g_sticky_err == cudaSuccess) { \
        g_sticky_err = cudaErrorUnknown; \
        snprintf(g_sticky_msg, sizeof(g_sticky_msg), fmt, __VA_ARGS__); \
    } \
} while(0)

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        if (g_sticky_err == cudaSuccess) { \
            g_sticky_err = err; \
            snprintf(g_sticky_msg, sizeof(g_sticky_msg), "CUDA error at %s:%d: %s", \
                     __FILE__, __LINE__, cudaGetErrorString(err)); \
        } \
    } \
} while(0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t status = (call); \
    if (status != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error at %s:%d: status=%d\n", \
                __FILE__, __LINE__, (int)status); \
        STICKY_RECORD("cuBLAS error at %s:%d: status=%d", \
                      __FILE__, __LINE__, (int)status); \
    } \
} while(0)

/* ================================================================
 * cuBLAS handle (lazy init)
 * ================================================================ */
static cublasHandle_t cublas_handle = NULL;
static cublasLtHandle_t cublaslt_handle = NULL;

#define CUBLASLT_CHECK(call) do { \
    cublasStatus_t err = (call); \
    if (err != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLASLt error %d at %s:%d\n", err, __FILE__, __LINE__); \
        exit(1); \
    } \
} while(0)

static void ensure_cublaslt() {
    if (cublaslt_handle == NULL) {
        CUBLASLT_CHECK(cublasLtCreate(&cublaslt_handle));
    }
}

/* Stream, workspace, and graph state — declared here (before autotuner uses them) */
static cudaStream_t _stream = 0;  /* 0 = default stream until create_stream() */
static cudaStream_t _stream2 = 0; /* secondary stream for pipelined optimizer */
static cudaEvent_t _event = NULL; /* inter-stream sync event */

/* Per-group events for optimizer-forward overlap (6.52) */
#define MAX_PIPE_EVENTS 16
static cudaEvent_t _pipe_events[MAX_PIPE_EVENTS] = {0};
static int _n_pipe_events = 0;
static cudaGraph_t _graph = NULL;
static cudaGraphExec_t _graph_exec = NULL;

static void* _cublas_workspace = NULL;
static size_t _cublas_workspace_size = 32 * 1024 * 1024;  /* 32MB workspace */

/* Pinned host memory for async D2H readbacks (grad norm, loss) */
static float* _pinned_grad_norm = NULL;

/* ================================================================
 * cuBLASLt Algorithm Autotuner — cache best algo per (M,N,K,op) key.
 *
 * On first call for a given shape, benchmarks the top heuristic
 * algorithms and caches the winner. Subsequent calls reuse the cached
 * algo, bypassing the heuristic entirely.
 * ================================================================ */
#define ALGO_CACHE_SIZE 256

struct AlgoCacheKey {
    int M, N, K;
    int opA, opB;  /* cublasOperation_t values */
    int epilogue;  /* cublasLtEpilogue_t value */
};

struct AlgoCacheEntry {
    AlgoCacheKey key;
    cublasLtMatmulAlgo_t algo;
    int valid;
};

static AlgoCacheEntry _algo_cache[ALGO_CACHE_SIZE];
static int _algo_cache_count = 0;
static int _autotune_enabled = 0;

static int _algo_cache_find(int M, int N, int K, int opA, int opB, int epi) {
    for (int i = 0; i < _algo_cache_count; i++) {
        AlgoCacheEntry* e = &_algo_cache[i];
        if (e->valid && e->key.M == M && e->key.N == N && e->key.K == K &&
            e->key.opA == opA && e->key.opB == opB && e->key.epilogue == epi)
            return i;
    }
    return -1;
}

/* Benchmark algorithms and return the best one. Returns 1 if found, 0 if none. */
static int _autotune_matmul(
    cublasLtMatmulDesc_t matmulDesc,
    cublasLtMatrixLayout_t layoutA, cublasLtMatrixLayout_t layoutB,
    cublasLtMatrixLayout_t layoutC,
    const void* A, const void* B, void* C,
    const void* alpha, const void* beta,
    int M, int N, int K, int opA, int opB, int epi,
    cublasLtMatmulAlgo_t* out_algo
) {
    ensure_cublaslt();

    cublasLtMatmulHeuristicResult_t results[8];
    int n_results = 0;
    cublasLtMatmulPreference_t pref;
    CUBLASLT_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    CUBLASLT_CHECK(cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &_cublas_workspace_size, sizeof(_cublas_workspace_size)));

    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
        cublaslt_handle, matmulDesc, layoutA, layoutB, layoutC, layoutC,
        pref, 8, results, &n_results);
    cublasLtMatmulPreferenceDestroy(pref);

    if (st != CUBLAS_STATUS_SUCCESS || n_results == 0) return 0;
    if (n_results == 1) { *out_algo = results[0].algo; return 1; }

    /* Benchmark each algorithm */
    cudaEvent_t start_ev, stop_ev;
    cudaEventCreate(&start_ev);
    cudaEventCreate(&stop_ev);

    float best_time = 1e30f;
    int best_idx = 0;
    int warmup_runs = 2, bench_runs = 5;

    for (int a = 0; a < n_results && a < 8; a++) {
        /* Warmup */
        for (int w = 0; w < warmup_runs; w++) {
            cublasLtMatmul(cublaslt_handle, matmulDesc, alpha,
                A, layoutA, B, layoutB, beta, C, layoutC, C, layoutC,
                &results[a].algo, _cublas_workspace, _cublas_workspace_size, _stream);
        }
        cudaStreamSynchronize(_stream);

        /* Benchmark */
        cudaEventRecord(start_ev, _stream);
        for (int r = 0; r < bench_runs; r++) {
            cublasLtMatmul(cublaslt_handle, matmulDesc, alpha,
                A, layoutA, B, layoutB, beta, C, layoutC, C, layoutC,
                &results[a].algo, _cublas_workspace, _cublas_workspace_size, _stream);
        }
        cudaEventRecord(stop_ev, _stream);
        cudaEventSynchronize(stop_ev);

        float ms = 0;
        cudaEventElapsedTime(&ms, start_ev, stop_ev);
        ms /= bench_runs;

        if (ms < best_time) {
            best_time = ms;
            best_idx = a;
        }
    }

    cudaEventDestroy(start_ev);
    cudaEventDestroy(stop_ev);

    *out_algo = results[best_idx].algo;

    /* Cache it */
    if (_algo_cache_count < ALGO_CACHE_SIZE) {
        AlgoCacheEntry* e = &_algo_cache[_algo_cache_count++];
        e->key = {M, N, K, opA, opB, epi};
        e->algo = results[best_idx].algo;
        e->valid = 1;
    }
    return 1;
}

/* Get cached algo or autotune. Returns pointer to algo or NULL (use default). */
static cublasLtMatmulAlgo_t* _get_algo(
    cublasLtMatmulDesc_t matmulDesc,
    cublasLtMatrixLayout_t layoutA, cublasLtMatrixLayout_t layoutB,
    cublasLtMatrixLayout_t layoutC,
    const void* A, const void* B, void* C,
    const void* alpha, const void* beta,
    int M, int N, int K, int opA, int opB, int epi
) {
    if (!_autotune_enabled) return NULL;

    int idx = _algo_cache_find(M, N, K, opA, opB, epi);
    if (idx >= 0) return &_algo_cache[idx].algo;

    /* First time seeing this shape — autotune */
    static cublasLtMatmulAlgo_t found_algo;
    if (_autotune_matmul(matmulDesc, layoutA, layoutB, layoutC,
                          A, B, C, alpha, beta, M, N, K, opA, opB, epi, &found_algo)) {
        idx = _algo_cache_find(M, N, K, opA, opB, epi);
        if (idx >= 0) return &_algo_cache[idx].algo;
    }
    return NULL;
}

/* ================================================================
 * CUDA Stream & Graph — all kernels/cuBLAS go through _stream.
 * Graph capture records the stream, then replays with 1 launch.
 * (_stream, _stream2, _event, _graph, _graph_exec, _cublas_workspace
 *  declared above before autotuner section)
 * ================================================================ */

static void ensure_cublas() {
    if (cublas_handle == NULL) {
        CUBLAS_CHECK(cublasCreate(&cublas_handle));
        /* Enable TF32 tensor cores on Ampere+ by default for ~2x FP32 speedup */
        CUBLAS_CHECK(cublasSetMathMode(cublas_handle, CUBLAS_TF32_TENSOR_OP_MATH));
        if (_stream) CUBLAS_CHECK(cublasSetStream(cublas_handle, _stream));
        /* Pre-allocate cuBLAS workspace to avoid internal cudaMalloc per matmul */
        CUDA_CHECK(cudaMalloc(&_cublas_workspace, _cublas_workspace_size));
        CUBLAS_CHECK(cublasSetWorkspace(cublas_handle, _cublas_workspace, _cublas_workspace_size));
    }
}

/* ================================================================
 * GPU Memory Manager — simple allocate/free/transfer API
 *
 * For Phase 5: each operation allocates temp GPU memory, computes,
 * and copies back. Phase 6 will add persistent device buffers.
 * ================================================================ */

extern "C" {

void* cuda_malloc(size_t bytes) {
    void* d_ptr = NULL;
    cudaError_t err = cudaMalloc(&d_ptr, bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s:%d: cudaMalloc(%zu) failed: %s\n",
                __FILE__, __LINE__, bytes, cudaGetErrorString(err));
        if (g_sticky_err == cudaSuccess) {
            g_sticky_err = err;
            snprintf(g_sticky_msg, sizeof(g_sticky_msg),
                     "cudaMalloc(%zu bytes) failed: %s", bytes, cudaGetErrorString(err));
        }
        return NULL;  /* caller (VRAMPool.malloc) raises MemoryError */
    }
    return d_ptr;
}

/* Return and CLEAR the sticky error. Returns 0 when clean, non-zero otherwise;
 * the message is copied into buf. Polled once per step from GpuOps.sync(). */
int cuda_last_error(char* buf, int buflen) {
    if (g_sticky_err == cudaSuccess) {
        if (buf && buflen > 0) buf[0] = '\0';
        return 0;
    }
    if (buf && buflen > 0) {
        snprintf(buf, (size_t)buflen, "%s", g_sticky_msg);
    }
    int code = (int)g_sticky_err;
    g_sticky_err = cudaSuccess;
    g_sticky_msg[0] = '\0';
    return code;
}

void cuda_free(void* d_ptr) {
    if (d_ptr) CUDA_CHECK(cudaFree(d_ptr));
}

void cuda_memcpy_h2d(void* d_dst, const void* h_src, size_t bytes) {
    CUDA_CHECK(cudaMemcpy(d_dst, h_src, bytes, cudaMemcpyHostToDevice));
}

void cuda_memcpy_d2h(void* h_dst, const void* d_src, size_t bytes) {
    CUDA_CHECK(cudaMemcpy(h_dst, d_src, bytes, cudaMemcpyDeviceToHost));
}

void cuda_sync() {
    if (_stream) {
        CUDA_CHECK(cudaStreamSynchronize(_stream));
    } else {
        CUDA_CHECK(cudaDeviceSynchronize());
    }
}

/* ---- CUDA Stream & Graph API ---- */

void cuda_create_stream() {
    if (_stream == 0) {
        CUDA_CHECK(cudaStreamCreate(&_stream));
        if (cublas_handle) {
            CUBLAS_CHECK(cublasSetStream(cublas_handle, _stream));
        }
    }
}

void cuda_enable_autotune() {
    _autotune_enabled = 1;
}

/* Get the current CUDA stream (for sharing with CUTLASS or other libraries) */
void* cuda_get_stream() {
    return (void*)_stream;
}

/* Secondary stream for pipelined optimizer (overlaps with backward on _stream) */
void cuda_create_stream2() {
    if (_stream2 == 0) {
        CUDA_CHECK(cudaStreamCreate(&_stream2));
    }
    if (_event == NULL) {
        CUDA_CHECK(cudaEventCreateWithFlags(&_event, cudaEventDisableTiming));
    }
}

void cuda_stream2_sync() {
    if (_stream2) {
        CUDA_CHECK(cudaStreamSynchronize(_stream2));
    }
}

/* Record event on _stream (after backward for a layer completes) */
void cuda_record_event() {
    if (_event && _stream) {
        CUDA_CHECK(cudaEventRecord(_event, _stream));
    }
}

/* Make _stream2 wait until _stream's recorded event completes */
void cuda_stream2_wait_event() {
    if (_event && _stream2) {
        CUDA_CHECK(cudaStreamWaitEvent(_stream2, _event, 0));
    }
}

/* ---- Per-group events for optimizer-forward overlap (6.52) ---- */

/* Create N per-group events for fine-grained stream sync */
void cuda_create_pipe_events(int n) {
    if (n > MAX_PIPE_EVENTS) n = MAX_PIPE_EVENTS;
    for (int i = _n_pipe_events; i < n; i++) {
        CUDA_CHECK(cudaEventCreateWithFlags(&_pipe_events[i], cudaEventDisableTiming));
    }
    _n_pipe_events = n;
}

/* Initialize all pipe events by recording on main stream (makes them "already done") */
void cuda_init_pipe_events() {
    for (int i = 0; i < _n_pipe_events; i++) {
        CUDA_CHECK(cudaEventRecord(_pipe_events[i], _stream));
    }
}

/* Record event idx on _stream2 (after optimizer group idx finishes) */
void cuda_record_event_stream2(int idx) {
    if (idx < _n_pipe_events && _stream2) {
        CUDA_CHECK(cudaEventRecord(_pipe_events[idx], _stream2));
    }
}

/* Make _stream (main) wait for pipe event idx (optimizer group done) */
void cuda_stream1_wait_pipe_event(int idx) {
    if (idx < _n_pipe_events && _stream) {
        CUDA_CHECK(cudaStreamWaitEvent(_stream, _pipe_events[idx], 0));
    }
}

void cuda_graph_begin_capture() {
    if (!_stream) cuda_create_stream();
    CUDA_CHECK(cudaStreamBeginCapture(_stream, cudaStreamCaptureModeGlobal));
}

void cuda_graph_end_capture() {
    CUDA_CHECK(cudaStreamEndCapture(_stream, &_graph));
    if (_graph_exec) {
        cudaGraphExecUpdateResultInfo updateResult;
        cudaError_t err = cudaGraphExecUpdate(_graph_exec, _graph, &updateResult);
        if (err != cudaSuccess || updateResult.result != cudaGraphExecUpdateSuccess) {
            CUDA_CHECK(cudaGraphExecDestroy(_graph_exec));
            CUDA_CHECK(cudaGraphInstantiate(&_graph_exec, _graph, 0));
        }
    } else {
        CUDA_CHECK(cudaGraphInstantiate(&_graph_exec, _graph, 0));
    }
    CUDA_CHECK(cudaGraphDestroy(_graph));
    _graph = NULL;
}

void cuda_graph_launch() {
    CUDA_CHECK(cudaGraphLaunch(_graph_exec, _stream));
}

void cuda_graph_destroy() {
    if (_graph_exec) {
        CUDA_CHECK(cudaGraphExecDestroy(_graph_exec));
        _graph_exec = NULL;
    }
}

int cuda_graph_is_captured() {
    return (_graph_exec != NULL) ? 1 : 0;
}

/* Query GPU info */
int cuda_device_count() {
    int count = 0;
    cudaGetDeviceCount(&count);
    return count;
}

size_t cuda_mem_free() {
    size_t free_mem = 0, total_mem = 0;
    /* A corrupt context makes cudaMemGetInfo fail; returning 0 here is what
     * produced the misleading "GPU: 0.0GB free" beside a plausible tok/s. */
    cudaError_t err = cudaMemGetInfo(&free_mem, &total_mem);
    if (err != cudaSuccess) {
        STICKY_RECORD("cudaMemGetInfo failed: %s", cudaGetErrorString(err));
        return 0;
    }
    return free_mem;
}

size_t cuda_mem_total() {
    size_t free_mem = 0, total_mem = 0;
    cudaMemGetInfo(&free_mem, &total_mem);
    return total_mem;
}

/* Pinned (page-locked) host memory for fast DMA transfers */
void* cuda_host_alloc(size_t bytes) {
    void* h_ptr = NULL;
    CUDA_CHECK(cudaHostAlloc(&h_ptr, bytes, cudaHostAllocDefault));
    return h_ptr;
}

void cuda_host_free(void* h_ptr) {
    if (h_ptr) CUDA_CHECK(cudaFreeHost(h_ptr));
}

} /* extern "C" */

/* ================================================================
 * Matrix Multiplication — cuBLAS sgemm (float32)
 *
 * cuBLAS uses column-major. For row-major C = A @ B:
 *   Treat as C^T = B^T @ A^T in column-major
 *   cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
 *               N, M, K, &alpha, d_B, N, d_A, K, &beta, d_C, N)
 * ================================================================ */

extern "C" void cuda_matmul_2d(
    const float* h_A, const float* h_B, float* h_C,
    int M, int K, int N
) {
    ensure_cublas();

    size_t size_A = (size_t)M * K * sizeof(float);
    size_t size_B = (size_t)K * N * sizeof(float);
    size_t size_C = (size_t)M * N * sizeof(float);

    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, size_A));
    CUDA_CHECK(cudaMalloc(&d_B, size_B));
    CUDA_CHECK(cudaMalloc(&d_C, size_C));

    CUDA_CHECK(cudaMemcpy(d_A, h_A, size_A, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, size_B, cudaMemcpyHostToDevice));

    float alpha = 1.0f, beta = 0.0f;
    /* Row-major C = A @ B  =>  col-major: C^T = B^T @ A^T */
    CUBLAS_CHECK(cublasSgemm(cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        N, M, K,
        &alpha, d_B, N, d_A, K,
        &beta, d_C, N));

    CUDA_CHECK(cudaMemcpy(h_C, d_C, size_C, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
}

extern "C" void cuda_matmul_batched(
    const float* h_A, const float* h_B, float* h_C,
    int batch, int M, int K, int N
) {
    ensure_cublas();

    size_t size_A = (size_t)batch * M * K * sizeof(float);
    size_t size_B = (size_t)batch * K * N * sizeof(float);
    size_t size_C = (size_t)batch * M * N * sizeof(float);

    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, size_A));
    CUDA_CHECK(cudaMalloc(&d_B, size_B));
    CUDA_CHECK(cudaMalloc(&d_C, size_C));

    CUDA_CHECK(cudaMemcpy(d_A, h_A, size_A, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, size_B, cudaMemcpyHostToDevice));

    float alpha = 1.0f, beta = 0.0f;
    long long int stride_A = (long long int)M * K;
    long long int stride_B = (long long int)K * N;
    long long int stride_C = (long long int)M * N;

    /* Row-major batched: C[b] = A[b] @ B[b] */
    CUBLAS_CHECK(cublasSgemmStridedBatched(cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        d_B, N, stride_B,
        d_A, K, stride_A,
        &beta,
        d_C, N, stride_C,
        batch));

    CUDA_CHECK(cudaMemcpy(h_C, d_C, size_C, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
}

/* ================================================================
 * GELU Activation Kernel
 *
 * gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
 * Fully element-wise => perfect GPU parallelism.
 * ================================================================ */

__global__ void gelu_kernel(const float* x, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = x[idx];
        float c = 0.7978845608028654f; /* sqrt(2/pi) */
        float inner = c * (v + 0.044715f * v * v * v);
        out[idx] = 0.5f * v * (1.0f + tanhf(inner));
    }
}

extern "C" void cuda_gelu(const float* h_x, float* h_out, int n) {
    size_t bytes = (size_t)n * sizeof(float);
    float *d_x, *d_out;
    CUDA_CHECK(cudaMalloc(&d_x, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMemcpy(d_x, h_x, bytes, cudaMemcpyHostToDevice));

    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    gelu_kernel<<<grid, BLOCK_SIZE, 0, _stream>>>(d_x, d_out, n);

    CUDA_CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_out));
}

__global__ void gelu_backward_kernel(
    const float* x, const float* grad_out, float* out, int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = x[idx];
        float c = 0.7978845608028654f;
        float inner = c * (v + 0.044715f * v * v * v);
        float t = tanhf(inner);
        float sech2 = 1.0f - t * t;
        float dinner = c * (1.0f + 3.0f * 0.044715f * v * v);
        float dgelu = 0.5f * (1.0f + t) + 0.5f * v * sech2 * dinner;
        out[idx] = grad_out[idx] * dgelu;
    }
}

extern "C" void cuda_gelu_backward(
    const float* h_x, const float* h_grad_out, float* h_out, int n
) {
    size_t bytes = (size_t)n * sizeof(float);
    float *d_x, *d_grad_out, *d_out;
    CUDA_CHECK(cudaMalloc(&d_x, bytes));
    CUDA_CHECK(cudaMalloc(&d_grad_out, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMemcpy(d_x, h_x, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_grad_out, h_grad_out, bytes, cudaMemcpyHostToDevice));

    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    gelu_backward_kernel<<<grid, BLOCK_SIZE, 0, _stream>>>(d_x, d_grad_out, d_out, n);

    CUDA_CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_grad_out));
    CUDA_CHECK(cudaFree(d_out));
}

/* ================================================================
 * Softmax Kernel — per-row with shared memory reduction
 *
 * One block per row. Threads cooperate for max-find, exp-sum, normalize.
 * ================================================================ */

__global__ void softmax_kernel(
    const float* logits, float* out, int rows, int cols
) {
    extern __shared__ float shmem[];
    int row = blockIdx.x;
    int tid = threadIdx.x;

    if (row >= rows) return;

    const float* row_in = logits + row * cols;
    float* row_out = out + row * cols;

    /* Step 1: Find max (parallel reduction) */
    float local_max = -1e30f;
    for (int j = tid; j < cols; j += blockDim.x) {
        float val = row_in[j];
        if (val > local_max) local_max = val;
    }
    shmem[tid] = local_max;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && shmem[tid + s] > shmem[tid])
            shmem[tid] = shmem[tid + s];
        __syncthreads();
    }
    float row_max = shmem[0];
    __syncthreads();

    /* Step 2-3: exp and sum */
    float local_sum = 0.0f;
    for (int j = tid; j < cols; j += blockDim.x) {
        float e = expf(row_in[j] - row_max);
        row_out[j] = e;
        local_sum += e;
    }
    shmem[tid] = local_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shmem[tid] += shmem[tid + s];
        __syncthreads();
    }
    float total = shmem[0];
    __syncthreads();

    /* Step 4: Normalize */
    float inv_total = 1.0f / total;
    for (int j = tid; j < cols; j += blockDim.x) {
        row_out[j] *= inv_total;
    }
}

extern "C" void cuda_softmax(
    const float* h_logits, float* h_out, int rows, int cols
) {
    size_t bytes = (size_t)rows * cols * sizeof(float);
    float *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMemcpy(d_in, h_logits, bytes, cudaMemcpyHostToDevice));

    int threads = (cols < BLOCK_SIZE) ? cols : BLOCK_SIZE;
    /* Round up to next power of 2 for reduction */
    int t = 1;
    while (t < threads) t <<= 1;
    if (t > MAX_THREADS_PER_BLOCK) t = MAX_THREADS_PER_BLOCK;
    threads = t;

    size_t shmem_bytes = threads * sizeof(float);
    softmax_kernel<<<rows, threads, shmem_bytes, _stream>>>(d_in, d_out, rows, cols);

    CUDA_CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
}

/* ================================================================
 * Sigmoid Kernel — numerically stable
 * ================================================================ */

__global__ void sigmoid_kernel(const float* x, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = x[idx];
        out[idx] = (v >= 0.0f) ? 1.0f / (1.0f + expf(-v))
                                : expf(v) / (1.0f + expf(v));
    }
}

extern "C" void cuda_sigmoid(const float* h_x, float* h_out, int n) {
    size_t bytes = (size_t)n * sizeof(float);
    float *d_x, *d_out;
    CUDA_CHECK(cudaMalloc(&d_x, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMemcpy(d_x, h_x, bytes, cudaMemcpyHostToDevice));

    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    sigmoid_kernel<<<grid, BLOCK_SIZE, 0, _stream>>>(d_x, d_out, n);

    CUDA_CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_out));
}

/* ================================================================
 * Layer Normalization — Forward
 *
 * One block per row (batch*seq position). Shared memory for reductions.
 * out = gamma * (x - mean) / sqrt(var + eps) + beta
 * ================================================================ */

__global__ void layer_norm_forward_kernel(
    const float* x, const float* gamma, const float* beta,
    float* out, float* mean_out, float* rstd_out,
    int outer, int D, float eps
) {
    extern __shared__ float shmem[];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= outer) return;

    const float* row_x = x + row * D;
    float* row_out = out + row * D;

    /* Compute mean */
    float local_sum = 0.0f;
    for (int j = tid; j < D; j += blockDim.x)
        local_sum += row_x[j];
    shmem[tid] = local_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shmem[tid] += shmem[tid + s];
        __syncthreads();
    }
    float mean = shmem[0] / D;
    __syncthreads();

    /* Compute variance */
    float local_var = 0.0f;
    for (int j = tid; j < D; j += blockDim.x) {
        float diff = row_x[j] - mean;
        local_var += diff * diff;
    }
    shmem[tid] = local_var;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shmem[tid] += shmem[tid + s];
        __syncthreads();
    }
    float rstd = 1.0f / sqrtf(shmem[0] / D + eps);
    __syncthreads();

    if (tid == 0) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
    }

    /* Normalize + affine */
    for (int j = tid; j < D; j += blockDim.x) {
        row_out[j] = gamma[j] * (row_x[j] - mean) * rstd + beta[j];
    }
}

/* ================================================================
 * LayerNorm Forward — Dual output (FP32 + FP16)
 * Computes in FP32, writes both FP32 (for backward cache) and FP16 (for matmul).
 * Eliminates the separate FP32→FP16 cast kernel before matmul.
 * Cost: one extra FP16 write per element (bandwidth-cheap vs separate kernel launch).
 * ================================================================ */
__global__ void layer_norm_forward_fp16out_kernel(
    const float* x, const float* gamma, const float* beta,
    float* out, __half* out_h, float* mean_out, float* rstd_out,
    int outer, int D, float eps
) {
    extern __shared__ float shmem[];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= outer) return;

    const float* row_x = x + row * D;
    float* row_out = out + row * D;
    __half* row_out_h = out_h + row * D;

    /* Compute mean */
    float local_sum = 0.0f;
    for (int j = tid; j < D; j += blockDim.x)
        local_sum += row_x[j];
    shmem[tid] = local_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shmem[tid] += shmem[tid + s];
        __syncthreads();
    }
    float mean = shmem[0] / D;
    __syncthreads();

    /* Compute variance */
    float local_var = 0.0f;
    for (int j = tid; j < D; j += blockDim.x) {
        float diff = row_x[j] - mean;
        local_var += diff * diff;
    }
    shmem[tid] = local_var;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shmem[tid] += shmem[tid + s];
        __syncthreads();
    }
    float rstd = 1.0f / sqrtf(shmem[0] / D + eps);
    __syncthreads();

    if (tid == 0) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
    }

    /* Normalize + affine → dual output (FP32 + FP16) */
    for (int j = tid; j < D; j += blockDim.x) {
        float val = gamma[j] * (row_x[j] - mean) * rstd + beta[j];
        row_out[j] = val;
        row_out_h[j] = __float2half(val);
    }
}

/* ================================================================
 * Fused Residual + LayerNorm Forward — Dual output (FP32 + FP16)
 * out = LN(x + residual) in FP32 (for backward cache)
 * out_h = same in FP16 (for forward matmul, skip cast)
 * residual_out stays FP32 (needed for backward residual path)
 * ================================================================ */
__global__ void fused_residual_layernorm_fp16out_kernel(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ out,
    __half* __restrict__ out_h,
    float* __restrict__ residual_out,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int outer, int D, float eps
) {
    extern __shared__ float shmem[];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= outer) return;

    const float* row_x = x + row * D;
    const float* row_r = residual + row * D;
    float* row_out = out + row * D;
    __half* row_out_h = out_h + row * D;
    float* row_res = residual_out + row * D;

    /* Add residual and compute mean */
    float local_sum = 0.0f;
    for (int j = tid; j < D; j += blockDim.x) {
        float val = row_x[j] + row_r[j];
        row_res[j] = val;
        local_sum += val;
    }
    shmem[tid] = local_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shmem[tid] += shmem[tid + s];
        __syncthreads();
    }
    float mean = shmem[0] / D;
    __syncthreads();

    /* Compute variance */
    float local_var = 0.0f;
    for (int j = tid; j < D; j += blockDim.x) {
        float diff = row_res[j] - mean;
        local_var += diff * diff;
    }
    shmem[tid] = local_var;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shmem[tid] += shmem[tid + s];
        __syncthreads();
    }
    float rstd = 1.0f / sqrtf(shmem[0] / D + eps);
    __syncthreads();

    if (tid == 0) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
    }

    /* Normalize + affine → dual output (FP32 + FP16) */
    for (int j = tid; j < D; j += blockDim.x) {
        float val = gamma[j] * (row_res[j] - mean) * rstd + beta[j];
        row_out[j] = val;
        row_out_h[j] = __float2half(val);
    }
}

extern "C" void cuda_layer_norm_forward(
    const float* h_x, const float* h_gamma, const float* h_beta,
    float* h_out, float* h_mean, float* h_rstd,
    int outer, int D, float eps
) {
    size_t size_x = (size_t)outer * D * sizeof(float);
    size_t size_params = (size_t)D * sizeof(float);
    size_t size_stats = (size_t)outer * sizeof(float);

    float *d_x, *d_gamma, *d_beta, *d_out, *d_mean, *d_rstd;
    CUDA_CHECK(cudaMalloc(&d_x, size_x));
    CUDA_CHECK(cudaMalloc(&d_gamma, size_params));
    CUDA_CHECK(cudaMalloc(&d_beta, size_params));
    CUDA_CHECK(cudaMalloc(&d_out, size_x));
    CUDA_CHECK(cudaMalloc(&d_mean, size_stats));
    CUDA_CHECK(cudaMalloc(&d_rstd, size_stats));

    CUDA_CHECK(cudaMemcpy(d_x, h_x, size_x, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gamma, h_gamma, size_params, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_beta, h_beta, size_params, cudaMemcpyHostToDevice));

    int threads = (D < BLOCK_SIZE) ? D : BLOCK_SIZE;
    int t = 1;
    while (t < threads) t <<= 1;
    if (t > MAX_THREADS_PER_BLOCK) t = MAX_THREADS_PER_BLOCK;
    threads = t;

    size_t shmem_bytes = threads * sizeof(float);
    layer_norm_forward_kernel<<<outer, threads, shmem_bytes, _stream>>>(
        d_x, d_gamma, d_beta, d_out, d_mean, d_rstd, outer, D, eps);

    CUDA_CHECK(cudaMemcpy(h_out, d_out, size_x, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_mean, d_mean, size_stats, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_rstd, d_rstd, size_stats, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_gamma));
    CUDA_CHECK(cudaFree(d_beta));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_mean));
    CUDA_CHECK(cudaFree(d_rstd));
}

/* ================================================================
 * Layer Normalization — Backward
 *
 * grad_x = rstd/D * (D*dxhat - sum(dxhat) - xhat*sum(dxhat*xhat))
 * grad_gamma += grad_out * xhat  (accumulated across rows)
 * grad_beta  += grad_out         (accumulated across rows)
 * ================================================================ */

__global__ void layer_norm_backward_kernel(
    const float* grad_out, const float* x,
    const float* gamma, const float* mean, const float* rstd,
    float* grad_x, float* grad_gamma, float* grad_beta,
    int outer, int D
) {
    extern __shared__ float shmem[];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= outer) return;

    const float* go = grad_out + row * D;
    const float* xi = x + row * D;
    float* gx = grad_x + row * D;
    float m = mean[row];
    float rs = rstd[row];

    /* First pass: accumulate grad_gamma, grad_beta, and compute sums for grad_x */
    float sum_dxhat = 0.0f;
    float sum_dxhat_xhat = 0.0f;

    for (int j = tid; j < D; j += blockDim.x) {
        float x_hat = (xi[j] - m) * rs;
        float dxhat = go[j] * gamma[j];
        sum_dxhat += dxhat;
        sum_dxhat_xhat += dxhat * x_hat;
        /* Atomic accumulate grad_gamma and grad_beta */
        atomicAdd(&grad_gamma[j], go[j] * x_hat);
        atomicAdd(&grad_beta[j], go[j]);
    }

    /* Reduce sum_dxhat in shared memory */
    float* sh_dxhat = shmem;
    float* sh_dxhat_xhat = shmem + blockDim.x;
    sh_dxhat[tid] = sum_dxhat;
    sh_dxhat_xhat[tid] = sum_dxhat_xhat;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sh_dxhat[tid] += sh_dxhat[tid + s];
            sh_dxhat_xhat[tid] += sh_dxhat_xhat[tid + s];
        }
        __syncthreads();
    }
    float total_dxhat = sh_dxhat[0];
    float total_dxhat_xhat = sh_dxhat_xhat[0];
    __syncthreads();

    /* Compute grad_x */
    float inv_D = 1.0f / D;
    for (int j = tid; j < D; j += blockDim.x) {
        float x_hat = (xi[j] - m) * rs;
        float dxhat = go[j] * gamma[j];
        gx[j] = rs * inv_D * (D * dxhat - total_dxhat - x_hat * total_dxhat_xhat);
    }
}

/* Fused LN backward + residual gradient accumulation.
   Same as layer_norm_backward_kernel but also does: grad_residual[i] += grad_x[i]
   This eliminates a separate add_ kernel launch after LN backward. */
__global__ void layer_norm_backward_residual_kernel(
    const float* grad_out, const float* x,
    const float* gamma, const float* mean, const float* rstd,
    float* grad_x, float* grad_gamma, float* grad_beta,
    float* grad_residual,  /* in-place: grad_residual[i] += grad_x[i] */
    int outer, int D
) {
    extern __shared__ float shmem[];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= outer) return;

    const float* go = grad_out + row * D;
    const float* xi = x + row * D;
    float* gx = grad_x + row * D;
    float* gr = grad_residual + row * D;
    float m = mean[row];
    float rs = rstd[row];

    float sum_dxhat = 0.0f;
    float sum_dxhat_xhat = 0.0f;

    for (int j = tid; j < D; j += blockDim.x) {
        float x_hat = (xi[j] - m) * rs;
        float dxhat = go[j] * gamma[j];
        sum_dxhat += dxhat;
        sum_dxhat_xhat += dxhat * x_hat;
        atomicAdd(&grad_gamma[j], go[j] * x_hat);
        atomicAdd(&grad_beta[j], go[j]);
    }

    float* sh_dxhat = shmem;
    float* sh_dxhat_xhat = shmem + blockDim.x;
    sh_dxhat[tid] = sum_dxhat;
    sh_dxhat_xhat[tid] = sum_dxhat_xhat;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sh_dxhat[tid] += sh_dxhat[tid + s];
            sh_dxhat_xhat[tid] += sh_dxhat_xhat[tid + s];
        }
        __syncthreads();
    }
    float total_dxhat = sh_dxhat[0];
    float total_dxhat_xhat = sh_dxhat_xhat[0];
    __syncthreads();

    float inv_D = 1.0f / D;
    for (int j = tid; j < D; j += blockDim.x) {
        float x_hat = (xi[j] - m) * rs;
        float dxhat = go[j] * gamma[j];
        float gx_val = rs * inv_D * (D * dxhat - total_dxhat - x_hat * total_dxhat_xhat);
        gx[j] = gx_val;
        gr[j] += gx_val;  /* fused residual gradient accumulation */
    }
}

extern "C" void cuda_layer_norm_backward(
    const float* h_grad_out, const float* h_x,
    const float* h_gamma, const float* h_mean, const float* h_rstd,
    float* h_grad_x, float* h_grad_gamma, float* h_grad_beta,
    int outer, int D
) {
    size_t size_x = (size_t)outer * D * sizeof(float);
    size_t size_params = (size_t)D * sizeof(float);
    size_t size_stats = (size_t)outer * sizeof(float);

    float *d_grad_out, *d_x, *d_gamma, *d_mean, *d_rstd;
    float *d_grad_x, *d_grad_gamma, *d_grad_beta;

    CUDA_CHECK(cudaMalloc(&d_grad_out, size_x));
    CUDA_CHECK(cudaMalloc(&d_x, size_x));
    CUDA_CHECK(cudaMalloc(&d_gamma, size_params));
    CUDA_CHECK(cudaMalloc(&d_mean, size_stats));
    CUDA_CHECK(cudaMalloc(&d_rstd, size_stats));
    CUDA_CHECK(cudaMalloc(&d_grad_x, size_x));
    CUDA_CHECK(cudaMalloc(&d_grad_gamma, size_params));
    CUDA_CHECK(cudaMalloc(&d_grad_beta, size_params));

    CUDA_CHECK(cudaMemcpy(d_grad_out, h_grad_out, size_x, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, h_x, size_x, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gamma, h_gamma, size_params, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mean, h_mean, size_stats, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rstd, h_rstd, size_stats, cudaMemcpyHostToDevice));

    /* Zero grad accumulators */
    CUDA_CHECK(cudaMemset(d_grad_gamma, 0, size_params));
    CUDA_CHECK(cudaMemset(d_grad_beta, 0, size_params));

    int threads = (D < BLOCK_SIZE) ? D : BLOCK_SIZE;
    int t = 1;
    while (t < threads) t <<= 1;
    if (t > MAX_THREADS_PER_BLOCK) t = MAX_THREADS_PER_BLOCK;
    threads = t;

    size_t shmem_bytes = 2 * threads * sizeof(float);
    layer_norm_backward_kernel<<<outer, threads, shmem_bytes, _stream>>>(
        d_grad_out, d_x, d_gamma, d_mean, d_rstd,
        d_grad_x, d_grad_gamma, d_grad_beta, outer, D);

    CUDA_CHECK(cudaMemcpy(h_grad_x, d_grad_x, size_x, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_grad_gamma, d_grad_gamma, size_params, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_grad_beta, d_grad_beta, size_params, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_grad_out));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_gamma));
    CUDA_CHECK(cudaFree(d_mean));
    CUDA_CHECK(cudaFree(d_rstd));
    CUDA_CHECK(cudaFree(d_grad_x));
    CUDA_CHECK(cudaFree(d_grad_gamma));
    CUDA_CHECK(cudaFree(d_grad_beta));
}

/* ================================================================
 * Cross-Entropy Loss — Fused softmax + NLL + gradient
 *
 * One block per sample. Shared memory for max-find and exp-sum.
 * Returns per-sample losses in loss_out, gradient in grad_out.
 * ================================================================ */

__global__ void cross_entropy_kernel(
    const float* logits, const int* targets,
    float* loss_out, float* grad_out,
    int N, int V, int n_valid
) {
    /* n_valid: number of rows with target >= 0 (the mean's divisor). A row
     * with target < 0 is ignored: loss 0 and a zero gradient row. Callers
     * without ignored targets pass n_valid = N. */
    extern __shared__ float shmem[];
    int sample = blockIdx.x;
    int tid = threadIdx.x;
    if (sample >= N) return;

    const float* row = logits + sample * V;
    float* grow = grad_out + sample * V;
    int target = targets[sample];

    /* Find max */
    float local_max = -1e30f;
    for (int j = tid; j < V; j += blockDim.x) {
        float val = row[j];
        if (val > local_max) local_max = val;
    }
    shmem[tid] = local_max;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && shmem[tid + s] > shmem[tid])
            shmem[tid] = shmem[tid + s];
        __syncthreads();
    }
    float row_max = shmem[0];
    __syncthreads();

    /* Exp and sum */
    float local_sum = 0.0f;
    for (int j = tid; j < V; j += blockDim.x) {
        float e = expf(row[j] - row_max);
        grow[j] = e;
        local_sum += e;
    }
    shmem[tid] = local_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shmem[tid] += shmem[tid + s];
        __syncthreads();
    }
    float total = shmem[0];
    __syncthreads();

    float inv_total = 1.0f / total;
    float inv_N = 1.0f / n_valid;

    /* Ignored row (target < 0): all barriers are behind us, and every thread
     * of this block takes the same branch. */
    if (target < 0) {
        if (tid == 0) loss_out[sample] = 0.0f;
        for (int j = tid; j < V; j += blockDim.x) grow[j] = 0.0f;
        return;
    }

    /* Compute loss using numerically stable log-softmax:
     * loss = -(logit[target] - max) + log(sum_exp)
     * Avoids log(0) when exp(logit[target] - max) underflows to 0. */
    if (tid == 0) {
        loss_out[sample] = -(row[target] - row_max) + logf(total);
    }

    /* Gradient: softmax / N, with -1/N at target.  The thread that owns
     * column `target` applies the -1/N itself: a separate write from thread 0
     * raced with the owner's scaling (no barrier between them) and gave a
     * lost or unscaled target term on some rows. */
    for (int j = tid; j < V; j += blockDim.x) {
        float g = grow[j] * inv_total * inv_N;
        if (j == target) g = __fsub_rn(g, inv_N);
        grow[j] = g;
    }
}

/* ================================================================
 * Fused LM Head + Cross-Entropy Kernel
 *
 * Computes logits = x @ W^T + bias (tiled), online softmax, CE loss,
 * and grad_x = grad_logit @ W — ALL without materializing the (BS, V)
 * logits tensor in VRAM.
 *
 * At V=8192, B=16, S=256: saves 128MB logits write + 128MB read = 256MB.
 *
 * Each block handles one sample (one row of x).
 * 256 threads, each handles V/256 vocab entries.
 *
 * Pass 1: Online softmax — each thread computes dot products for its
 *         V entries, tracks per-thread (max, sum_exp), then reduces.
 * Pass 2: Grad_x — recompute logits, compute softmax * W, accumulate.
 *
 * x: (BS, D) FP32
 * W_h: (V, D) FP16 — LM head weight (row-major, = token_weight_fp16)
 * bias: (V,) FP32
 * targets: (BS,) int32
 * grad_x: (BS, D) FP32 — output gradient
 * loss_out: (BS,) FP32 — per-sample losses
 * ================================================================ */

__global__ void fused_lm_head_ce_kernel(
    const float* __restrict__ x,          /* (BS, D) */
    const __half* __restrict__ W_h,       /* (V, D) — row-major */
    const float* __restrict__ bias,       /* (V,) */
    const int* __restrict__ targets,      /* (BS,) */
    float* __restrict__ grad_x,           /* (BS, D) */
    float* __restrict__ loss_out,         /* (BS,) */
    int BS, int D, int V
) {
    int row = blockIdx.x;
    if (row >= BS) return;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    int target = targets[row];
    const float* x_row = x + row * D;

    /* Shared memory layout: 2*nwarps floats for online softmax reduction */
    extern __shared__ float shmem[];
    int nwarps = nthreads / 32;

    /* ---- Pass 1: Online softmax over logits ---- */
    float m = -1e30f;   /* per-thread running max */
    float denom = 0.0f;  /* per-thread running sum_exp */
    float target_logit = -1e30f;

    /* Each thread processes vocab entries v = tid, tid+nthreads, tid+2*nthreads, ... */
    for (int v = tid; v < V; v += nthreads) {
        const __half* w_row = W_h + (size_t)v * D;
        float logit = bias[v];
        for (int k = 0; k < D; k++) {
            logit += x_row[k] * __half2float(w_row[k]);
        }

        /* Online softmax update */
        float m_new = fmaxf(m, logit);
        denom = denom * __expf(m - m_new) + __expf(logit - m_new);
        m = m_new;

        if (v == target) target_logit = logit;
    }

    /* Reduce (m, denom) across threads — warp shuffle + cross-warp */
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float m2 = __shfl_xor_sync(0xFFFFFFFF, m, offset);
        float d2 = __shfl_xor_sync(0xFFFFFFFF, denom, offset);
        float m_new = fmaxf(m, m2);
        denom = denom * __expf(m - m_new) + d2 * __expf(m2 - m_new);
        m = m_new;
    }
    int warp_id = tid / 32;
    int lane = tid & 31;
    float* sh_m = shmem;
    float* sh_d = shmem + nwarps;
    if (lane == 0) { sh_m[warp_id] = m; sh_d[warp_id] = denom; }
    __syncthreads();
    if (warp_id == 0) {
        m = (lane < nwarps) ? sh_m[lane] : -1e30f;
        denom = (lane < nwarps) ? sh_d[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float m2 = __shfl_xor_sync(0xFFFFFFFF, m, offset);
            float d2 = __shfl_xor_sync(0xFFFFFFFF, denom, offset);
            float m_new = fmaxf(m, m2);
            denom = denom * __expf(m - m_new) + d2 * __expf(m2 - m_new);
            m = m_new;
        }
        if (lane == 0) { sh_m[0] = m; sh_d[0] = denom; }
    }
    __syncthreads();
    m = sh_m[0];
    denom = sh_d[0];

    /* Broadcast target_logit — only one thread has it */
    /* Use atomicMax-like pattern via shared memory */
    shmem[0] = -1e30f;
    __syncthreads();
    if (target_logit > -1e30f) {
        shmem[0] = target_logit;  /* only 1 thread writes, no race */
    }
    __syncthreads();
    target_logit = shmem[0];

    /* Loss = -log(softmax[target]) = -(target_logit - m) + log(denom) */
    if (tid == 0) {
        loss_out[row] = -(target_logit - m) + logf(denom + 1e-12f);
    }

    /* ---- Pass 2: Compute grad_x ---- */
    /* grad_logit[v] = softmax[v] / N - (v == target) / N
     * grad_x[row, k] = sum_v { grad_logit[v] * W[v, k] }
     *
     * Each thread recomputes logits for its V entries and accumulates
     * grad_x contribution over the D dimension.
     *
     * Problem: threads own different V entries but need to write to same D positions.
     * Solution: each thread accumulates a local D-vector, then we write to global. */
    float inv_N = 1.0f / (float)BS;
    float inv_d = 1.0f / (denom + 1e-12f);

    /* Zero grad_x for this row */
    for (int k = tid; k < D; k += nthreads) {
        grad_x[row * D + k] = 0.0f;
    }
    __syncthreads();

    /* Each thread processes its V entries and atomically adds to grad_x */
    for (int v = tid; v < V; v += nthreads) {
        const __half* w_row = W_h + (size_t)v * D;
        /* Recompute logit */
        float logit = bias[v];
        for (int k = 0; k < D; k++) {
            logit += x_row[k] * __half2float(w_row[k]);
        }
        float softmax_v = __expf(logit - m) * inv_d;
        float grad_logit_v = softmax_v * inv_N;
        if (v == target) grad_logit_v -= inv_N;

        /* Accumulate grad_x[row, :] += grad_logit_v * W[v, :] */
        for (int k = 0; k < D; k++) {
            atomicAdd(&grad_x[row * D + k], grad_logit_v * __half2float(w_row[k]));
        }
    }
}

extern "C" float cuda_cross_entropy_forward(
    const float* h_logits, const int* h_targets,
    float* h_grad_out,
    int N, int V
) {
    size_t size_logits = (size_t)N * V * sizeof(float);
    size_t size_targets = (size_t)N * sizeof(int);
    size_t size_loss = (size_t)N * sizeof(float);

    float *d_logits, *d_grad_out, *d_loss;
    int *d_targets;

    CUDA_CHECK(cudaMalloc(&d_logits, size_logits));
    CUDA_CHECK(cudaMalloc(&d_targets, size_targets));
    CUDA_CHECK(cudaMalloc(&d_grad_out, size_logits));
    CUDA_CHECK(cudaMalloc(&d_loss, size_loss));

    CUDA_CHECK(cudaMemcpy(d_logits, h_logits, size_logits, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_targets, h_targets, size_targets, cudaMemcpyHostToDevice));

    int threads = (V < BLOCK_SIZE) ? V : BLOCK_SIZE;
    int t = 1;
    while (t < threads) t <<= 1;
    if (t > MAX_THREADS_PER_BLOCK) t = MAX_THREADS_PER_BLOCK;
    threads = t;

    int n_valid = 0;
    for (int i = 0; i < N; i++) if (h_targets[i] >= 0) n_valid++;
    if (n_valid < 1) n_valid = 1;

    size_t shmem_bytes = threads * sizeof(float);
    cross_entropy_kernel<<<N, threads, shmem_bytes, _stream>>>(
        d_logits, d_targets, d_loss, d_grad_out, N, V, n_valid);

    /* Copy gradient back */
    CUDA_CHECK(cudaMemcpy(h_grad_out, d_grad_out, size_logits, cudaMemcpyDeviceToHost));

    /* Sum per-sample losses on GPU, copy back */
    float* h_loss = (float*)malloc(size_loss);
    CUDA_CHECK(cudaMemcpy(h_loss, d_loss, size_loss, cudaMemcpyDeviceToHost));

    float total_loss = 0.0f;
    for (int i = 0; i < N; i++) total_loss += h_loss[i];
    total_loss /= n_valid;

    free(h_loss);
    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_targets));
    CUDA_CHECK(cudaFree(d_grad_out));
    CUDA_CHECK(cudaFree(d_loss));

    return total_loss;
}

/* ================================================================
 * Reduction operations
 * ================================================================ */

__global__ void sum_last_dim_kernel(const float* x, float* out, int outer, int inner) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < outer) {
        const float* r = x + row * inner;
        float s = 0.0f;
        for (int j = 0; j < inner; j++) s += r[j];
        out[row] = s;
    }
}

extern "C" void cuda_sum_last_dim(const float* h_x, float* h_out, int outer, int inner) {
    size_t size_x = (size_t)outer * inner * sizeof(float);
    size_t size_out = (size_t)outer * sizeof(float);

    float *d_x, *d_out;
    CUDA_CHECK(cudaMalloc(&d_x, size_x));
    CUDA_CHECK(cudaMalloc(&d_out, size_out));
    CUDA_CHECK(cudaMemcpy(d_x, h_x, size_x, cudaMemcpyHostToDevice));

    int grid = (outer + BLOCK_SIZE - 1) / BLOCK_SIZE;
    sum_last_dim_kernel<<<grid, BLOCK_SIZE, 0, _stream>>>(d_x, d_out, outer, inner);

    CUDA_CHECK(cudaMemcpy(h_out, d_out, size_out, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_out));
}

__global__ void mean_last_dim_kernel(const float* x, float* out, int outer, int inner) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < outer) {
        const float* r = x + row * inner;
        float s = 0.0f;
        for (int j = 0; j < inner; j++) s += r[j];
        out[row] = s / inner;
    }
}

extern "C" void cuda_mean_last_dim(const float* h_x, float* h_out, int outer, int inner) {
    size_t size_x = (size_t)outer * inner * sizeof(float);
    size_t size_out = (size_t)outer * sizeof(float);

    float *d_x, *d_out;
    CUDA_CHECK(cudaMalloc(&d_x, size_x));
    CUDA_CHECK(cudaMalloc(&d_out, size_out));
    CUDA_CHECK(cudaMemcpy(d_x, h_x, size_x, cudaMemcpyHostToDevice));

    int grid = (outer + BLOCK_SIZE - 1) / BLOCK_SIZE;
    mean_last_dim_kernel<<<grid, BLOCK_SIZE, 0, _stream>>>(d_x, d_out, outer, inner);

    CUDA_CHECK(cudaMemcpy(h_out, d_out, size_out, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_out));
}

/* ================================================================
 * Device-Pointer API — Persistent GPU Buffer Operations
 *
 * These functions operate directly on pre-allocated GPU memory,
 * eliminating per-call cudaMalloc/cudaMemcpy/cudaFree overhead.
 * Used by the GpuArray Python class for persistent GPU training.
 * ================================================================ */

/* --- Element-wise kernels --- */

__global__ void add_kernel(const float* a, const float* b, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = a[idx] + b[idx];
}

__global__ void add_inplace_kernel(float* a, const float* b, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) a[idx] += b[idx];
}

__global__ void add_bias_kernel(float* x, const float* bias, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * cols) x[idx] += bias[idx % cols];
}

__global__ void mul_kernel(const float* a, const float* b, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = a[idx] * b[idx];
}

__global__ void scale_kernel(float* x, float s, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) x[idx] *= s;
}

__global__ void sub_kernel(const float* a, const float* b, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = a[idx] - b[idx];
}

/* --- Embedding gather/scatter --- */

__global__ void embedding_gather_kernel(
    const float* weight, const int* ids, float* out,
    int batch_seq, int d_model
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_seq * d_model) {
        int i = idx / d_model;
        int j = idx % d_model;
        out[idx] = weight[ids[i] * d_model + j];
    }
}

__global__ void embedding_scatter_add_kernel(
    float* grad_weight, const int* ids, const float* grad_out,
    int batch_seq, int d_model
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_seq * d_model) {
        int i = idx / d_model;
        int j = idx % d_model;
        atomicAdd(&grad_weight[ids[i] * d_model + j], grad_out[idx]);
    }
}

__global__ void pos_embedding_add_kernel(
    float* x, const float* pos_weight,
    int B, int S, int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * S * D;
    if (idx < total) {
        int s = (idx / D) % S;
        int j = idx % D;
        x[idx] += pos_weight[s * D + j];
    }
}

/* --- Causal mask fill --- */

__global__ void masked_fill_kernel(float* x, int total_rows, int S, float fill_val) {
    /* Causal mask for batched attention: fill j > (i % S) with fill_val.
     * x is (batch*S, S), each block of S rows gets its own causal mask. */
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_rows * S) {
        int i = (idx / S) % S;  /* row within the S×S block */
        int j = idx % S;
        if (j > i) x[idx] = fill_val;
    }
}

/* Fused causal mask + softmax: applies causal mask and softmax in one pass.
 * Avoids writing masked scores to VRAM and reading them back.
 * Input: scores (total_rows, S) where total_rows = BH*S, output: probs (total_rows, S)
 * Causal: position i attends to j<=i within each S×S block. */
__global__ void causal_softmax_kernel(
        const float* __restrict__ scores, float* __restrict__ probs,
        int total_rows, int S) {
    int row = blockIdx.x;
    if (row >= total_rows) return;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;

    int seq_pos = row % S;
    const float* row_in = scores + row * S;
    float* row_out = probs + row * S;

    /* Pass 1: Online softmax — compute (max, exp_sum) in a single pass.
     * Use -1e30f (not -INFINITY) to avoid NaN from inf-inf in merges. */
    float m = -1e30f;
    float d = 0.0f;
    for (int j = tid; j <= seq_pos; j += nthreads) {
        float val = row_in[j];
        float m_new = fmaxf(m, val);
        d = d * __expf(m - m_new) + __expf(val - m_new);
        m = m_new;
    }

    /* Warp-level reduction of (m, d) pairs using shuffles (no __syncthreads) */
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float m2 = __shfl_xor_sync(0xFFFFFFFF, m, offset);
        float d2 = __shfl_xor_sync(0xFFFFFFFF, d, offset);
        float m_new = fmaxf(m, m2);
        d = d * __expf(m - m_new) + d2 * __expf(m2 - m_new);
        m = m_new;
    }

    /* Cross-warp reduction via shared memory (only 1 __syncthreads) */
    int warp_id = tid / 32;
    int lane = tid & 31;
    int nwarps = nthreads / 32;

    extern __shared__ float shmem[];
    float* sh_m = shmem;
    float* sh_d = shmem + nwarps;

    if (lane == 0) {
        sh_m[warp_id] = m;
        sh_d[warp_id] = d;
    }
    __syncthreads();

    /* First warp merges all warp results */
    if (warp_id == 0) {
        m = (lane < nwarps) ? sh_m[lane] : -1e30f;
        d = (lane < nwarps) ? sh_d[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float m2 = __shfl_xor_sync(0xFFFFFFFF, m, offset);
            float d2 = __shfl_xor_sync(0xFFFFFFFF, d, offset);
            float m_new = fmaxf(m, m2);
            d = d * __expf(m - m_new) + d2 * __expf(m2 - m_new);
            m = m_new;
        }
        if (lane == 0) {
            sh_m[0] = m;
            sh_d[0] = d;
        }
    }
    __syncthreads();

    m = sh_m[0];
    d = sh_d[0];

    /* Pass 2: Normalize and write output */
    float inv_d = 1.0f / (d + 1e-12f);
    for (int j = tid; j <= seq_pos; j += nthreads) {
        row_out[j] = __expf(row_in[j] - m) * inv_d;
    }
    /* Zero masked positions */
    for (int j = seq_pos + 1 + tid; j < S; j += nthreads) {
        row_out[j] = 0.0f;
    }
}

/* Packed causal softmax: block-diagonal causal mask for sequence packing.
 * Like causal_softmax but additionally masks across document boundaries.
 * doc_ids: (B*S,) int array — document ID per position.
 * Position i attends to j only if j <= i AND doc_ids[b*S+j] == doc_ids[b*S+i].
 * total_rows = BH*S, H = number of attention heads. */
__global__ void packed_causal_softmax_kernel(
        const float* __restrict__ scores, float* __restrict__ probs,
        const int* __restrict__ doc_ids,
        int total_rows, int S, int H) {
    extern __shared__ float shmem[];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= total_rows) return;

    int bh = row / S;
    int b = bh / H;
    int seq_pos = row % S;  /* query position within sequence */
    int my_doc = doc_ids[b * S + seq_pos];

    const float* row_in = scores + row * S;
    float* row_out = probs + row * S;

    /* Step 1: Find max of valid (non-masked) positions */
    float local_max = -1e30f;
    for (int j = tid; j <= seq_pos; j += blockDim.x) {
        if (doc_ids[b * S + j] == my_doc) {
            float val = row_in[j];
            if (val > local_max) local_max = val;
        }
    }
    shmem[tid] = local_max;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && shmem[tid + s] > shmem[tid])
            shmem[tid] = shmem[tid + s];
        __syncthreads();
    }
    float row_max = shmem[0];
    __syncthreads();

    /* Step 2: Compute exp and sum (only valid positions) */
    float local_sum = 0.0f;
    for (int j = tid; j <= seq_pos; j += blockDim.x) {
        if (doc_ids[b * S + j] == my_doc) {
            float e = expf(row_in[j] - row_max);
            row_out[j] = e;
            local_sum += e;
        } else {
            row_out[j] = 0.0f;
        }
    }
    /* Zero out positions after seq_pos */
    for (int j = seq_pos + 1 + tid; j < S; j += blockDim.x) {
        row_out[j] = 0.0f;
    }
    shmem[tid] = local_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shmem[tid] += shmem[tid + s];
        __syncthreads();
    }
    float total_sum = shmem[0];
    __syncthreads();

    /* Step 3: Normalize */
    float inv_sum = 1.0f / (total_sum + 1e-12f);
    for (int j = tid; j <= seq_pos; j += blockDim.x) {
        row_out[j] *= inv_sum;
    }
}

/* --- Dropout --- */

__global__ void dropout_forward_kernel(
    const float* x, float* out, float* mask,
    float rate, float scale, unsigned long long seed, int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        /* Simple hash-based PRNG for each element */
        unsigned long long h = seed + (unsigned long long)idx;
        h ^= h >> 33; h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ULL;
        h ^= h >> 33;
        float r = (float)(h & 0xFFFFFF) / 16777216.0f;
        float m = (r >= rate) ? scale : 0.0f;
        mask[idx] = m;
        out[idx] = x[idx] * m;
    }
}

/* --- Reduction: sum of squares (for gradient norm) --- */

__global__ void sum_squares_kernel(const float* x, float* out, int n) {
    extern __shared__ float shmem[];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    float val = (idx < n) ? x[idx] * x[idx] : 0.0f;
    shmem[tid] = val;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shmem[tid] += shmem[tid + s];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(out, shmem[0]);
}

/* --- Sum over batch+seq dims: (B,S,D) -> (D,) --- */

/* sum_axis01: reduce (BS, D) → (D,) by summing over BS dimension.
 * 2D grid: blockIdx.x = col_block (32 cols each), blockIdx.y = row_block.
 * Each block: 256 threads = 8 warps, all work on same 32 columns.
 * Warp i handles rows [warp_i, warp_i + nwarps, ...] within this row block.
 * Coalesced reads: warp threads read consecutive columns in same row. */
__global__ void sum_axis01_kernel(const float* __restrict__ x,
                                    float* __restrict__ out, int BS, int D,
                                    int rows_per_block) {
    int col = blockIdx.x * 32 + (threadIdx.x & 31);
    if (col >= D) return;

    int row_start = blockIdx.y * rows_per_block;
    int row_end = row_start + rows_per_block;
    if (row_end > BS) row_end = BS;

    int nwarps = blockDim.x / 32;   /* 8 */
    int warp_id = threadIdx.x / 32;

    float s = 0.0f;
    for (int row = row_start + warp_id; row < row_end; row += nwarps) {
        s += x[row * D + col];
    }

    /* Reduce across warps via shared memory */
    __shared__ float shmem[256];
    shmem[threadIdx.x] = s;
    __syncthreads();

    if (warp_id == 0) {
        float sum = shmem[threadIdx.x];
        for (int w = 1; w < nwarps; w++) {
            sum += shmem[w * 32 + (threadIdx.x & 31)];
        }
        atomicAdd(&out[col], sum);
    }
}

/* --- Softmax backward: d_scores = probs * (d_attn - dot(d_attn, probs)) --- */

__global__ void softmax_backward_kernel(
    const float* grad, const float* probs, float* d_scores,
    int rows, int cols
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= rows) return;
    int nthreads = blockDim.x;

    const float* g = grad + row * cols;
    const float* p = probs + row * cols;
    float* ds = d_scores + row * cols;

    /* Compute dot = sum(grad * probs) — warp shuffle reduction */
    float local_dot = 0.0f;
    for (int j = tid; j < cols; j += nthreads)
        local_dot += g[j] * p[j];

    /* Intra-warp reduction */
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        local_dot += __shfl_xor_sync(0xFFFFFFFF, local_dot, offset);

    /* Cross-warp reduction (only 2 syncthreads vs log2(N) in tree reduction) */
    int warp_id = tid / 32;
    int lane = tid & 31;
    int nwarps = nthreads / 32;
    extern __shared__ float shmem[];

    if (lane == 0) shmem[warp_id] = local_dot;
    __syncthreads();

    if (warp_id == 0) {
        float sum = (lane < nwarps) ? shmem[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_xor_sync(0xFFFFFFFF, sum, offset);
        if (lane == 0) shmem[0] = sum;
    }
    __syncthreads();

    float dot = shmem[0];

    /* d_scores = probs * (grad - dot) */
    for (int j = tid; j < cols; j += nthreads)
        ds[j] = p[j] * (g[j] - dot);
}

/* --- AdamW fused update kernel --- */

__global__ void adamw_update_kernel(
    float* param, const float* grad, float* m, float* v,
    float lr, float beta1, float beta2, float eps,
    float weight_decay, float bc1, float bc2, int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float g = grad[idx];
        float mi = beta1 * m[idx] + (1.0f - beta1) * g;
        float vi = beta2 * v[idx] + (1.0f - beta2) * g * g;
        m[idx] = mi;
        v[idx] = vi;
        float m_hat = mi / bc1;
        float v_hat = vi / bc2;
        float p = param[idx];
        p -= lr * m_hat / (sqrtf(v_hat) + eps);
        p -= lr * weight_decay * p;
        param[idx] = p;
    }
}

/* --- Fused Residual Add + Layer Norm Forward --- */
/* out = LN(x + residual), saves one VRAM round-trip vs separate add + LN */
__global__ void fused_residual_layernorm_kernel(
    const float* __restrict__ x,        /* input to add */
    const float* __restrict__ residual,  /* residual to add */
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ out,
    float* __restrict__ residual_out,    /* x + residual (needed for backward) */
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int outer, int D, float eps
) {
    extern __shared__ float shmem[];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= outer) return;

    const float* row_x = x + row * D;
    const float* row_r = residual + row * D;
    float* row_out = out + row * D;
    float* row_res = residual_out + row * D;

    /* Add residual and compute mean */
    float local_sum = 0.0f;
    for (int j = tid; j < D; j += blockDim.x) {
        float val = row_x[j] + row_r[j];
        row_res[j] = val;  /* store sum for backward */
        local_sum += val;
    }
    shmem[tid] = local_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shmem[tid] += shmem[tid + s];
        __syncthreads();
    }
    float mean = shmem[0] / D;
    __syncthreads();

    /* Compute variance */
    float local_var = 0.0f;
    for (int j = tid; j < D; j += blockDim.x) {
        float diff = row_res[j] - mean;
        local_var += diff * diff;
    }
    shmem[tid] = local_var;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shmem[tid] += shmem[tid + s];
        __syncthreads();
    }
    float rstd = 1.0f / sqrtf(shmem[0] / D + eps);
    __syncthreads();

    if (tid == 0) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
    }

    /* Normalize + affine */
    for (int j = tid; j < D; j += blockDim.x) {
        row_out[j] = gamma[j] * (row_res[j] - mean) * rstd + beta[j];
    }
}

/* --- Sum over batch dimension: (B, S, D) → accumulate into (S, D) --- */
/* Used for positional embedding backward: sum grad over batch, add to d_pos */
__global__ void sum_over_batch_acc_kernel(
    const float* __restrict__ src,  /* (B, S, D) */
    float* __restrict__ dst,         /* (S, D) — accumulated */
    int B, int S, int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int SD = S * D;
    if (idx >= SD) return;

    float sum = 0.0f;
    for (int b = 0; b < B; b++) {
        sum += src[b * SD + idx];
    }
    dst[idx] += sum;
}

/* --- Multi-tensor fused AdamW: clip + update + zero_grad in one kernel --- */

/* Binary search: find which param group a global element index belongs to.
 * offsets[i] = cumulative sum of sizes[0..i-1], offsets[n_params] = total_elems.
 * Returns param index pi such that offsets[pi] <= global_idx < offsets[pi+1]. */
__device__ int find_param(const int* offsets, int n_params, int global_idx) {
    int lo = 0, hi = n_params - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (global_idx < offsets[mid + 1])
            hi = mid;
        else
            lo = mid + 1;
    }
    return lo;
}

/* Phase 1: sum of squares across all parameter gradients */
__global__ void multi_grad_norm_kernel(
    const float* const* grad_ptrs, const int* offsets,
    int n_params, int total_elems, float* norm_sq_out
) {
    extern __shared__ float shmem[];
    int tid = threadIdx.x;
    int global_idx = blockIdx.x * blockDim.x + tid;

    float local_sum = 0.0f;
    if (global_idx < total_elems) {
        int pi = find_param(offsets, n_params, global_idx);
        int offset = global_idx - offsets[pi];
        float g = grad_ptrs[pi][offset];
        local_sum = g * g;
    }

    shmem[tid] = local_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shmem[tid] += shmem[tid + s];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(norm_sq_out, shmem[0]);
}

/* --- Per-param kernels: no binary search, direct pointers, perfect coalescing --- */

/* Per-param grad norm: direct pointer, atomicAdd into shared accumulator */
__global__ void grad_norm_direct_kernel(const float* __restrict__ grad, int size,
                                         float* norm_sq_out) {
    extern __shared__ float shmem[];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    float val = (idx < size) ? grad[idx] : 0.0f;
    shmem[tid] = val * val;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shmem[tid] += shmem[tid + s];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(norm_sq_out, shmem[0]);
}

/* Per-param AdamW: direct pointers, reads grad_scale from GPU */
__global__ void adamw_direct_kernel(
    float* __restrict__ param, float* __restrict__ grad,
    float* __restrict__ m, float* __restrict__ v, int size,
    float lr, float beta1, float beta2, float eps,
    float weight_decay, float bc1, float bc2,
    const float* __restrict__ d_norm_sq, float max_norm,
    __half* fp16_out  /* NULL if no FP16 copy */
) {
    __shared__ float s_grad_scale;
    if (threadIdx.x == 0) {
        float total_norm = sqrtf(*d_norm_sq);
        s_grad_scale = (max_norm > 0.0f && total_norm > max_norm)
                     ? max_norm / (total_norm + 1e-6f) : 1.0f;
    }
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad_scale = s_grad_scale;
    float g = grad[idx] * grad_scale;
    float mi = beta1 * m[idx] + (1.0f - beta1) * g;
    float vi = beta2 * v[idx] + (1.0f - beta2) * g * g;
    m[idx] = mi;
    v[idx] = vi;
    float m_hat = mi / bc1;
    float v_hat = vi / bc2;
    float p = param[idx];
    p -= lr * m_hat / (sqrtf(v_hat) + eps);
    p -= lr * weight_decay * p;
    param[idx] = p;
    grad[idx] = 0.0f;
    if (fp16_out) fp16_out[idx] = __float2half(p);
}

/* Phase 2: fused AdamW update + grad clipping + zero_grad for all params */
__global__ void multi_adamw_kernel(
    float* const* param_ptrs, float* const* grad_ptrs,
    float* const* m_ptrs, float* const* v_ptrs,
    const int* offsets, int n_params, int total_elems,
    float lr, float beta1, float beta2, float eps,
    float weight_decay, float bc1, float bc2,
    float grad_scale,
    __half* const* fp16_ptrs,  /* optional FP16 weight copies (NULL entries = skip) */
    int has_fp16
) {
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= total_elems) return;

    int pi = find_param(offsets, n_params, global_idx);
    int offset = global_idx - offsets[pi];

    float g = grad_ptrs[pi][offset] * grad_scale;
    float mi = beta1 * m_ptrs[pi][offset] + (1.0f - beta1) * g;
    float vi = beta2 * v_ptrs[pi][offset] + (1.0f - beta2) * g * g;
    m_ptrs[pi][offset] = mi;
    v_ptrs[pi][offset] = vi;
    float m_hat = mi / bc1;
    float v_hat = vi / bc2;
    float p = param_ptrs[pi][offset];
    p -= lr * m_hat / (sqrtf(v_hat) + eps);
    p -= lr * weight_decay * p;
    param_ptrs[pi][offset] = p;
    grad_ptrs[pi][offset] = 0.0f;  /* zero_grad */

    /* Fused FP32→FP16 cast: write FP16 copy if pointer is non-NULL */
    if (has_fp16 && fp16_ptrs[pi] != NULL) {
        fp16_ptrs[pi][offset] = __float2half(p);
    }
}

/* GPU-resident grad norm version: reads d_norm_sq from GPU memory,
 * computes grad_scale on-device. No D2H copy needed before launch. */
__global__ void multi_adamw_kernel_gpu_norm(
    float* const* param_ptrs, float* const* grad_ptrs,
    float* const* m_ptrs, float* const* v_ptrs,
    const int* offsets, int n_params, int total_elems,
    float lr, float beta1, float beta2, float eps,
    float weight_decay, float bc1, float bc2,
    const float* d_norm_sq, float max_norm,
    __half* const* fp16_ptrs, int has_fp16,
    float prescale  /* gradients are stored multiplied by 1/prescale; 1.0f = as before */
) {
    /* Compute grad_scale from GPU-resident norm (shared mem, 1 sqrtf per block) */
    __shared__ float s_grad_scale;
    if (threadIdx.x == 0) {
        float total_norm = sqrtf(*d_norm_sq) * prescale;
        s_grad_scale = prescale * ((max_norm > 0.0f && total_norm > max_norm)
                     ? max_norm / (total_norm + 1e-6f) : 1.0f);
    }
    __syncthreads();
    float grad_scale = s_grad_scale;

    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= total_elems) return;

    int pi = find_param(offsets, n_params, global_idx);
    int offset = global_idx - offsets[pi];

    float g = grad_ptrs[pi][offset] * grad_scale;
    float mi = beta1 * m_ptrs[pi][offset] + (1.0f - beta1) * g;
    float vi = beta2 * v_ptrs[pi][offset] + (1.0f - beta2) * g * g;
    m_ptrs[pi][offset] = mi;
    v_ptrs[pi][offset] = vi;
    float m_hat = mi / bc1;
    float v_hat = vi / bc2;
    float p = param_ptrs[pi][offset];
    p -= lr * m_hat / (sqrtf(v_hat) + eps);
    p -= lr * weight_decay * p;
    param_ptrs[pi][offset] = p;
    grad_ptrs[pi][offset] = 0.0f;  /* zero_grad */

    /* Fused FP32→FP16 cast: write FP16 copy if pointer is non-NULL */
    if (has_fp16 && fp16_ptrs[pi] != NULL) {
        fp16_ptrs[pi][offset] = __float2half(p);
    }
}

/* FP16 m/v variant: momentum and variance stored as __half to halve VRAM.
 * Compute stays in FP32 for numerical stability; only storage is FP16.
 * Saves 2 * n_params * sizeof(float-half) = 50% of optimizer state memory. */
__global__ void multi_adamw_kernel_gpu_norm_fp16mv(
    float* const* param_ptrs, float* const* grad_ptrs,
    __half* const* m_ptrs, __half* const* v_ptrs,
    const int* offsets, int n_params, int total_elems,
    float lr, float beta1, float beta2, float eps,
    float weight_decay, float bc1, float bc2,
    const float* d_norm_sq, float max_norm,
    __half* const* fp16_ptrs, int has_fp16,
    float prescale  /* gradients are stored multiplied by 1/prescale; 1.0f = as before */
) {
    __shared__ float s_grad_scale;
    if (threadIdx.x == 0) {
        float total_norm = sqrtf(*d_norm_sq) * prescale;
        s_grad_scale = prescale * ((max_norm > 0.0f && total_norm > max_norm)
                     ? max_norm / (total_norm + 1e-6f) : 1.0f);
    }
    __syncthreads();
    float grad_scale = s_grad_scale;

    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= total_elems) return;

    int pi = find_param(offsets, n_params, global_idx);
    int offset = global_idx - offsets[pi];

    float g = grad_ptrs[pi][offset] * grad_scale;
    float mi = beta1 * __half2float(m_ptrs[pi][offset]) + (1.0f - beta1) * g;
    float vi = beta2 * __half2float(v_ptrs[pi][offset]) + (1.0f - beta2) * g * g;
    m_ptrs[pi][offset] = __float2half(mi);
    v_ptrs[pi][offset] = __float2half(vi);
    float m_hat = mi / bc1;
    float v_hat = vi / bc2;
    float p = param_ptrs[pi][offset];
    p -= lr * m_hat / (sqrtf(v_hat) + eps);
    p -= lr * weight_decay * p;
    param_ptrs[pi][offset] = p;
    grad_ptrs[pi][offset] = 0.0f;

    if (has_fp16 && fp16_ptrs[pi] != NULL) {
        fp16_ptrs[pi][offset] = __float2half(p);
    }
}

/* ---- BF16 m/v with stochastic rounding ----
 * BF16 keeps FP32's 8-bit exponent, so v cannot underflow the way it does in
 * FP16 (FP16 Adam moments: v -> 0, update = lr*m/eps).
 * But BF16's 8-bit mantissa is too coarse for round-to-nearest: its half-ulp
 * (3.9e-3 relative) exceeds Adam's per-step dv/v = (1-beta2)*(g^2/v - 1) ~ 1e-3,
 * so under RTN every decaying update rounds back to the stored value and v
 * becomes a monotone running max -> the effective LR only ever ratchets down
 * (BF16 round-to-nearest moments, rejected analytically 2026-09-15).
 * Stochastic rounding fixes exactly that: E[stored] == val, so v decays in
 * expectation and the residual is zero-mean noise (~0.4% rms on v, ~0.2% on
 * sqrt(v_hat)), which averages out over steps. */

/* FP32 -> BF16 with stochastic rounding. BF16 is the top 16 bits of the FP32
 * word, so this is add-then-truncate on the raw bits; r must be uniform in
 * [0, 2^16). NaN/Inf are truncated, never perturbed (adding into the mantissa
 * of a max-exponent value could flip Inf <-> NaN). */
__device__ __forceinline__ __nv_bfloat16 f2bf16_sr(float val, unsigned int r) {
    unsigned int x = __float_as_uint(val);
    if ((x & 0x7F800000u) == 0x7F800000u) {
        return __ushort_as_bfloat16((unsigned short)(x >> 16));
    }
    unsigned int out = (x + (r & 0xFFFFu)) & 0xFFFF0000u;
    return __ushort_as_bfloat16((unsigned short)(out >> 16));
}

/* One murmur-style mix per thread; the two halves give independent draws for
 * m and v. Keyed on (element index, step) so the rounding is deterministic for
 * a given step -- reproducible runs, no RNG state to carry or checkpoint. */
__device__ __forceinline__ unsigned int sr_hash(unsigned int idx, unsigned int step) {
    unsigned int h = idx * 0x9E3779B1u ^ step * 0x85EBCA6Bu;
    h ^= h >> 16; h *= 0x7feb352du;
    h ^= h >> 15; h *= 0x846ca68bu;
    h ^= h >> 16;
    return h;
}

/* BF16 m/v variant of multi_adamw_kernel_gpu_norm. Storage is BF16 (half the
 * VRAM of FP32 m/v: -2.88 GB on Large); all arithmetic stays FP32, identical to
 * the FP32 kernel. Takes `step` for the SR hash -- the only extra argument. */
__global__ void multi_adamw_kernel_gpu_norm_bf16mv(
    float* const* param_ptrs, float* const* grad_ptrs,
    __nv_bfloat16* const* m_ptrs, __nv_bfloat16* const* v_ptrs,
    const int* offsets, int n_params, int total_elems,
    float lr, float beta1, float beta2, float eps,
    float weight_decay, float bc1, float bc2,
    const float* d_norm_sq, float max_norm,
    __half* const* fp16_ptrs, int has_fp16, int step,
    float prescale  /* gradients are stored multiplied by 1/prescale; 1.0f = as before */
) {
    __shared__ float s_grad_scale;
    if (threadIdx.x == 0) {
        float total_norm = sqrtf(*d_norm_sq) * prescale;
        s_grad_scale = prescale * ((max_norm > 0.0f && total_norm > max_norm)
                     ? max_norm / (total_norm + 1e-6f) : 1.0f);
    }
    __syncthreads();
    float grad_scale = s_grad_scale;

    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= total_elems) return;

    int pi = find_param(offsets, n_params, global_idx);
    int offset = global_idx - offsets[pi];

    float g = grad_ptrs[pi][offset] * grad_scale;
    float mi = beta1 * __bfloat162float(m_ptrs[pi][offset]) + (1.0f - beta1) * g;
    float vi = beta2 * __bfloat162float(v_ptrs[pi][offset]) + (1.0f - beta2) * g * g;

    unsigned int h = sr_hash((unsigned int)global_idx, (unsigned int)step);
    m_ptrs[pi][offset] = f2bf16_sr(mi, h >> 16);
    v_ptrs[pi][offset] = f2bf16_sr(vi, h & 0xFFFFu);

    float m_hat = mi / bc1;
    float v_hat = vi / bc2;
    float p = param_ptrs[pi][offset];
    p -= lr * m_hat / (sqrtf(v_hat) + eps);
    p -= lr * weight_decay * p;
    param_ptrs[pi][offset] = p;
    grad_ptrs[pi][offset] = 0.0f;

    if (has_fp16 && fp16_ptrs[pi] != NULL) {
        fp16_ptrs[pi][offset] = __float2half(p);
    }
}

/* FP16 m/v variant for pipelined/per-group path (pre-computed grad_scale) */
__global__ void multi_adamw_kernel_fp16mv(
    float* const* param_ptrs, float* const* grad_ptrs,
    __half* const* m_ptrs, __half* const* v_ptrs,
    const int* offsets, int n_params, int total_elems,
    float lr, float beta1, float beta2, float eps,
    float weight_decay, float bc1, float bc2,
    float grad_scale,
    __half* const* fp16_ptrs, int has_fp16
) {
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= total_elems) return;

    int pi = find_param(offsets, n_params, global_idx);
    int offset = global_idx - offsets[pi];

    float g = grad_ptrs[pi][offset] * grad_scale;
    float mi = beta1 * __half2float(m_ptrs[pi][offset]) + (1.0f - beta1) * g;
    float vi = beta2 * __half2float(v_ptrs[pi][offset]) + (1.0f - beta2) * g * g;
    m_ptrs[pi][offset] = __float2half(mi);
    v_ptrs[pi][offset] = __float2half(vi);
    float m_hat = mi / bc1;
    float v_hat = vi / bc2;
    float p = param_ptrs[pi][offset];
    p -= lr * m_hat / (sqrtf(v_hat) + eps);
    p -= lr * weight_decay * p;
    param_ptrs[pi][offset] = p;
    grad_ptrs[pi][offset] = 0.0f;

    if (has_fp16 && fp16_ptrs[pi] != NULL) {
        fp16_ptrs[pi][offset] = __float2half(p);
    }
}

/* Single-launch fused optimizer: grad_norm + clip + AdamW + zero_grad + FP16 cast.
 * Uses cooperative groups for grid-wide sync between norm reduction and update phases.
 * Replaces the 2-kernel + D2H copy approach. */
__global__ void fused_adamw_single_kernel(
    float* const* param_ptrs, float* const* grad_ptrs,
    float* const* m_ptrs, float* const* v_ptrs,
    const int* offsets, int n_params, int total_elems,
    float lr, float beta1, float beta2, float eps,
    float weight_decay, float bc1, float bc2,
    float max_norm,
    __half* const* fp16_ptrs, int has_fp16,
    float* norm_sq_out  /* single float for grid-wide reduction */
) {
    cg::grid_group grid = cg::this_grid();
    extern __shared__ float shmem[];
    int tid = threadIdx.x;
    int grid_stride = gridDim.x * blockDim.x;

    /* Phase 1: compute grad norm squared (grid-stride loop) */
    float local_sum = 0.0f;
    for (int idx = blockIdx.x * blockDim.x + tid; idx < total_elems; idx += grid_stride) {
        int pi = find_param(offsets, n_params, idx);
        int offset = idx - offsets[pi];
        float g = grad_ptrs[pi][offset];
        local_sum += g * g;
    }

    /* Block-level reduction */
    shmem[tid] = local_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shmem[tid] += shmem[tid + s];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(norm_sq_out, shmem[0]);

    /* Grid-wide sync: all blocks have contributed to norm_sq_out */
    grid.sync();

    /* Phase 2: compute clip scale from norm */
    float total_norm = sqrtf(*norm_sq_out);
    float grad_scale = 1.0f;
    if (max_norm > 0.0f && total_norm > max_norm) {
        grad_scale = max_norm / (total_norm + 1e-6f);
    }

    /* Phase 3: fused AdamW update (grid-stride loop) */
    for (int idx = blockIdx.x * blockDim.x + tid; idx < total_elems; idx += grid_stride) {
        int pi = find_param(offsets, n_params, idx);
        int offset = idx - offsets[pi];

        float g = grad_ptrs[pi][offset] * grad_scale;
        float mi = beta1 * m_ptrs[pi][offset] + (1.0f - beta1) * g;
        float vi = beta2 * v_ptrs[pi][offset] + (1.0f - beta2) * g * g;
        m_ptrs[pi][offset] = mi;
        v_ptrs[pi][offset] = vi;
        float m_hat = mi / bc1;
        float v_hat = vi / bc2;
        float p = param_ptrs[pi][offset];
        p -= lr * m_hat / (sqrtf(v_hat) + eps);
        p -= lr * weight_decay * p;
        param_ptrs[pi][offset] = p;
        grad_ptrs[pi][offset] = 0.0f;

        if (has_fp16 && fp16_ptrs[pi] != NULL) {
            fp16_ptrs[pi][offset] = __float2half(p);
        }
    }
}

/* --- einsum('bsi,bsj->ij') for weight gradients: sum over B*S of outer products --- */
/* Equivalent to: (B*S, I)^T @ (B*S, J) -> (I, J) */
/* This is just matmul_tn: C = A^T @ B */

/* ================================================================
 * Extern "C" device-pointer functions
 * ================================================================ */

extern "C" {

/* Memory ops */
void cuda_memset_dev(void* d_ptr, int value, size_t bytes) {
    CUDA_CHECK(cudaMemset(d_ptr, value, bytes));
}

void cuda_memcpy_d2d(void* d_dst, const void* d_src, size_t bytes) {
    CUDA_CHECK(cudaMemcpy(d_dst, d_src, bytes, cudaMemcpyDeviceToDevice));
}

/* Element-wise */
void cuda_add_dev(const float* d_a, const float* d_b, float* d_out, int n) {
    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    add_kernel<<<grid, BLOCK_SIZE, 0, _stream>>>(d_a, d_b, d_out, n);
}

void cuda_add_inplace_dev(float* d_a, const float* d_b, int n) {
    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    add_inplace_kernel<<<grid, BLOCK_SIZE, 0, _stream>>>(d_a, d_b, n);
}

void cuda_add_bias_dev(float* d_x, const float* d_bias, int rows, int cols) {
    int n = rows * cols;
    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    add_bias_kernel<<<grid, BLOCK_SIZE, 0, _stream>>>(d_x, d_bias, rows, cols);
}

void cuda_mul_dev(const float* d_a, const float* d_b, float* d_out, int n) {
    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    mul_kernel<<<grid, BLOCK_SIZE, 0, _stream>>>(d_a, d_b, d_out, n);
}

void cuda_scale_dev(float* d_x, float s, int n) {
    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    scale_kernel<<<grid, BLOCK_SIZE, 0, _stream>>>(d_x, s, n);
}

void cuda_sub_dev(const float* d_a, const float* d_b, float* d_out, int n) {
    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    sub_kernel<<<grid, BLOCK_SIZE, 0, _stream>>>(d_a, d_b, d_out, n);
}

/* Activations on device */
void cuda_gelu_dev(const float* d_x, float* d_out, int n) {
    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    gelu_kernel<<<grid, BLOCK_SIZE, 0, _stream>>>(d_x, d_out, n);
}

void cuda_gelu_backward_dev(const float* d_x, const float* d_grad, float* d_out, int n) {
    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    gelu_backward_kernel<<<grid, BLOCK_SIZE, 0, _stream>>>(d_x, d_grad, d_out, n);
}

void cuda_softmax_dev(const float* d_in, float* d_out, int rows, int cols) {
    int threads = (cols < BLOCK_SIZE) ? cols : BLOCK_SIZE;
    int t = 1;
    while (t < threads) t <<= 1;
    if (t > MAX_THREADS_PER_BLOCK) t = MAX_THREADS_PER_BLOCK;
    threads = t;
    size_t shmem_bytes = threads * sizeof(float);
    softmax_kernel<<<rows, threads, shmem_bytes, _stream>>>(d_in, d_out, rows, cols);
}

void cuda_sigmoid_dev(const float* d_x, float* d_out, int n) {
    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    sigmoid_kernel<<<grid, BLOCK_SIZE, 0, _stream>>>(d_x, d_out, n);
}

/* Layer norm on device */
void cuda_layer_norm_forward_dev(
    const float* d_x, const float* d_gamma, const float* d_beta,
    float* d_out, float* d_mean, float* d_rstd,
    int outer, int D, float eps
) {
    int threads = (D < BLOCK_SIZE) ? D : BLOCK_SIZE;
    int t = 1;
    while (t < threads) t <<= 1;
    if (t > MAX_THREADS_PER_BLOCK) t = MAX_THREADS_PER_BLOCK;
    threads = t;
    size_t shmem_bytes = threads * sizeof(float);
    layer_norm_forward_kernel<<<outer, threads, shmem_bytes, _stream>>>(
        d_x, d_gamma, d_beta, d_out, d_mean, d_rstd, outer, D, eps);
}

/* LayerNorm forward with FP16 output — eliminates separate FP32→FP16 cast */
void cuda_layer_norm_forward_fp16out_dev(
    const float* d_x, const float* d_gamma, const float* d_beta,
    float* d_out, __half* d_out_h, float* d_mean, float* d_rstd,
    int outer, int D, float eps
) {
    int threads = (D < BLOCK_SIZE) ? D : BLOCK_SIZE;
    int t = 1;
    while (t < threads) t <<= 1;
    if (t > MAX_THREADS_PER_BLOCK) t = MAX_THREADS_PER_BLOCK;
    threads = t;
    size_t shmem_bytes = threads * sizeof(float);
    layer_norm_forward_fp16out_kernel<<<outer, threads, shmem_bytes, _stream>>>(
        d_x, d_gamma, d_beta, d_out, d_out_h, d_mean, d_rstd, outer, D, eps);
}

void cuda_layer_norm_backward_dev(
    const float* d_grad_out, const float* d_x,
    const float* d_gamma, const float* d_mean, const float* d_rstd,
    float* d_grad_x, float* d_grad_gamma, float* d_grad_beta,
    int outer, int D
) {
    int threads = (D < BLOCK_SIZE) ? D : BLOCK_SIZE;
    int t = 1;
    while (t < threads) t <<= 1;
    if (t > MAX_THREADS_PER_BLOCK) t = MAX_THREADS_PER_BLOCK;
    threads = t;
    size_t shmem_bytes = 2 * threads * sizeof(float);
    layer_norm_backward_kernel<<<outer, threads, shmem_bytes, _stream>>>(
        d_grad_out, d_x, d_gamma, d_mean, d_rstd,
        d_grad_x, d_grad_gamma, d_grad_beta, outer, D);
}

/* Fused LN backward + residual gradient add on device */
void cuda_layer_norm_backward_residual_dev(
    const float* d_grad_out, const float* d_x,
    const float* d_gamma, const float* d_mean, const float* d_rstd,
    float* d_grad_x, float* d_grad_gamma, float* d_grad_beta,
    float* d_grad_residual,
    int outer, int D
) {
    int threads = (D < BLOCK_SIZE) ? D : BLOCK_SIZE;
    int t = 1;
    while (t < threads) t <<= 1;
    if (t > MAX_THREADS_PER_BLOCK) t = MAX_THREADS_PER_BLOCK;
    threads = t;
    size_t shmem_bytes = 2 * threads * sizeof(float);
    layer_norm_backward_residual_kernel<<<outer, threads, shmem_bytes, _stream>>>(
        d_grad_out, d_x, d_gamma, d_mean, d_rstd,
        d_grad_x, d_grad_gamma, d_grad_beta, d_grad_residual, outer, D);
}

/* Cross entropy on device */
float cuda_cross_entropy_forward_dev(
    const float* d_logits, const int* d_targets,
    float* d_grad_out, float* d_loss,
    int N, int V, int n_valid
) {
    if (n_valid < 1) n_valid = 1;
    int threads = (V < BLOCK_SIZE) ? V : BLOCK_SIZE;
    int t = 1;
    while (t < threads) t <<= 1;
    if (t > MAX_THREADS_PER_BLOCK) t = MAX_THREADS_PER_BLOCK;
    threads = t;
    size_t shmem_bytes = threads * sizeof(float);
    cross_entropy_kernel<<<N, threads, shmem_bytes, _stream>>>(
        d_logits, d_targets, d_loss, d_grad_out, N, V, n_valid);

    /* Copy per-sample losses to host and sum */
    float* h_loss = (float*)malloc(N * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_loss, d_loss, N * sizeof(float), cudaMemcpyDeviceToHost));
    float total_loss = 0.0f;
    for (int i = 0; i < N; i++) total_loss += h_loss[i];
    total_loss /= n_valid;
    free(h_loss);
    return total_loss;
}

/* --- Async cross-entropy: loss stays on GPU, no D2H sync --- */

/* Simple sum-reduction kernel: sum N floats, divide by denom, store to *out */
__global__ void reduce_mean_kernel(const float* __restrict__ data, float* out, int N, int denom) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < N; i += blockDim.x)
        sum += data[i];
    sdata[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) *out = sdata[0] / (float)denom;
}

/* Static pinned buffer for deferred loss readback */
static float* _pinned_loss = NULL;
static float* _d_loss_scalar = NULL;

void cuda_cross_entropy_forward_dev_async(
    const float* d_logits, const int* d_targets,
    float* d_grad_out, float* d_loss_buf,
    int N, int V, int n_valid
) {
    if (n_valid < 1) n_valid = 1;
    int threads = (V < BLOCK_SIZE) ? V : BLOCK_SIZE;
    int t = 1;
    while (t < threads) t <<= 1;
    if (t > MAX_THREADS_PER_BLOCK) t = MAX_THREADS_PER_BLOCK;
    threads = t;
    size_t shmem_bytes = threads * sizeof(float);
    cross_entropy_kernel<<<N, threads, shmem_bytes, _stream>>>(
        d_logits, d_targets, d_loss_buf, d_grad_out, N, V, n_valid);

    /* Reduce per-sample losses on GPU → single scalar */
    if (!_d_loss_scalar) {
        CUDA_CHECK(cudaMalloc(&_d_loss_scalar, sizeof(float)));
    }
    if (!_pinned_loss) {
        CUDA_CHECK(cudaMallocHost(&_pinned_loss, sizeof(float)));
    }
    int rthreads = 256;
    if (N < rthreads) { rthreads = 1; while (rthreads < N) rthreads <<= 1; }
    reduce_mean_kernel<<<1, rthreads, rthreads * sizeof(float), _stream>>>(
        d_loss_buf, _d_loss_scalar, N, n_valid);

    /* Async D2H of single float to pinned memory — CPU doesn't block */
    CUDA_CHECK(cudaMemcpyAsync(_pinned_loss, _d_loss_scalar, sizeof(float),
                                cudaMemcpyDeviceToHost, _stream));
    /* Loss available after next cuda_sync() via cuda_read_last_loss() */
}

float cuda_read_last_loss() {
    /* Read the loss from last async cross-entropy. Must be called after sync. */
    return _pinned_loss ? *_pinned_loss : 0.0f;
}

/* Device wrapper for fused LM head + CE */
float cuda_fused_lm_head_ce_dev(
    const float* d_x, const void* d_W_h, const float* d_bias,
    const int* d_targets, float* d_grad_x,
    int BS, int D, int V
) {
    /* Per-sample loss buffer (reusable) */
    static float* d_loss = NULL;
    static int d_loss_size = 0;
    if (BS > d_loss_size) {
        if (d_loss) CUDA_CHECK(cudaFree(d_loss));
        CUDA_CHECK(cudaMalloc(&d_loss, BS * sizeof(float)));
        d_loss_size = BS;
    }

    int threads = 256;
    int nwarps = threads / 32;
    size_t shmem = 2 * nwarps * sizeof(float);
    if (shmem < sizeof(float)) shmem = sizeof(float);

    fused_lm_head_ce_kernel<<<BS, threads, shmem, _stream>>>(
        d_x, (const __half*)d_W_h, d_bias, d_targets, d_grad_x, d_loss,
        BS, D, V);

    /* Sum per-sample losses on host */
    float* h_loss = (float*)malloc(BS * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_loss, d_loss, BS * sizeof(float), cudaMemcpyDeviceToHost));
    float total_loss = 0.0f;
    for (int i = 0; i < BS; i++) total_loss += h_loss[i];
    total_loss /= BS;
    free(h_loss);
    return total_loss;
}

/* Matmul on device — C = A @ B (row-major) */
void cuda_matmul_2d_dev(const float* d_A, const float* d_B, float* d_C,
                         int M, int K, int N) {
    ensure_cublas();
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSgemm(cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
        &alpha, d_B, N, d_A, K, &beta, d_C, N));
}

/* C = A @ B^T  (A is M×K, B stored as N×K, result M×N) */
void cuda_matmul_2d_nt_dev(const float* d_A, const float* d_B, float* d_C,
                             int M, int K, int N) {
    ensure_cublas();
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSgemm(cublas_handle,
        CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
        &alpha, d_B, K, d_A, K, &beta, d_C, N));
}

/* C = A^T @ B  (A stored as K×M, B is K×N, result M×N) */
void cuda_matmul_2d_tn_dev(const float* d_A, const float* d_B, float* d_C,
                             int M, int K, int N) {
    ensure_cublas();
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSgemm(cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_T, N, M, K,
        &alpha, d_B, N, d_A, M, &beta, d_C, N));
}

/* C += A^T @ B  (accumulate into C) */
void cuda_matmul_2d_tn_acc_dev(const float* d_A, const float* d_B, float* d_C,
                                int M, int K, int N) {
    ensure_cublas();
    float alpha = 1.0f, beta = 1.0f;
    CUBLAS_CHECK(cublasSgemm(cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_T, N, M, K,
        &alpha, d_B, N, d_A, M, &beta, d_C, N));
}

/* Batched matmul on device: C[b] = A[b] @ B[b] */
void cuda_matmul_batched_dev(const float* d_A, const float* d_B, float* d_C,
                              int batch, int M, int K, int N) {
    ensure_cublas();
    float alpha = 1.0f, beta = 0.0f;
    long long int stride_A = (long long int)M * K;
    long long int stride_B = (long long int)K * N;
    long long int stride_C = (long long int)M * N;
    CUBLAS_CHECK(cublasSgemmStridedBatched(cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
        &alpha, d_B, N, stride_B, d_A, K, stride_A,
        &beta, d_C, N, stride_C, batch));
}

/* Batched: C[b] = A[b] @ B[b]^T
 * A is (batch, M, K) row-major, B is (batch, N, K) row-major, C is (batch, M, N)
 * col-major: A_cm=(K,M), B_cm=(K,N), C_cm=(N,M)
 * C_cm = B_cm^T @ A_cm  =>  cublas(T, N, ..., d_B, K, strideB, d_A, K, strideA, ...)
 */
void cuda_matmul_batched_nt_dev(const float* d_A, const float* d_B, float* d_C,
                                 int batch, int M, int K, int N) {
    ensure_cublas();
    float alpha = 1.0f, beta = 0.0f;
    /* strides in cuBLAS order: first arg is d_B, second is d_A */
    long long int strideB_cublas = (long long int)N * K;  /* stride for d_B (first arg) */
    long long int strideA_cublas = (long long int)M * K;  /* stride for d_A (second arg) */
    long long int strideC = (long long int)M * N;
    CUBLAS_CHECK(cublasSgemmStridedBatched(cublas_handle,
        CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
        &alpha, d_B, K, strideB_cublas, d_A, K, strideA_cublas,
        &beta, d_C, N, strideC, batch));
}

/* Batched: C[b] = A[b]^T @ B[b]
 * A is (batch, K, M) row-major, B is (batch, K, N) row-major, C is (batch, M, N)
 * col-major: A_cm=(M,K), B_cm=(N,K), C_cm=(N,M)
 * C_cm = B_cm @ A_cm^T  =>  cublas(N, T, ..., d_B, N, strideB, d_A, M, strideA, ...)
 */
void cuda_matmul_batched_tn_dev(const float* d_A, const float* d_B, float* d_C,
                                 int batch, int M, int K, int N) {
    ensure_cublas();
    float alpha = 1.0f, beta = 0.0f;
    long long int strideB_cublas = (long long int)K * N;  /* stride for d_B (first arg) */
    long long int strideA_cublas = (long long int)K * M;  /* stride for d_A (second arg) */
    long long int strideC = (long long int)M * N;
    CUBLAS_CHECK(cublasSgemmStridedBatched(cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_T, N, M, K,
        &alpha, d_B, N, strideB_cublas, d_A, M, strideA_cublas,
        &beta, d_C, N, strideC, batch));
}

/* Scaled batched matmuls: C = alpha * op(A) @ op(B)
   Fuses the common pattern: matmul + scale into one cuBLAS call. */
void cuda_matmul_batched_nt_scaled_dev(const float* d_A, const float* d_B, float* d_C,
                                        int batch, int M, int K, int N, float alpha) {
    ensure_cublas();
    float beta = 0.0f;
    long long int strideB_cublas = (long long int)N * K;
    long long int strideA_cublas = (long long int)M * K;
    long long int strideC = (long long int)M * N;
    CUBLAS_CHECK(cublasSgemmStridedBatched(cublas_handle,
        CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
        &alpha, d_B, K, strideB_cublas, d_A, K, strideA_cublas,
        &beta, d_C, N, strideC, batch));
}

void cuda_matmul_batched_scaled_dev(const float* d_A, const float* d_B, float* d_C,
                                     int batch, int M, int K, int N, float alpha) {
    ensure_cublas();
    float beta = 0.0f;
    long long int stride_A = (long long int)M * K;
    long long int stride_B = (long long int)K * N;
    long long int stride_C = (long long int)M * N;
    CUBLAS_CHECK(cublasSgemmStridedBatched(cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
        &alpha, d_B, N, stride_B, d_A, K, stride_A,
        &beta, d_C, N, stride_C, batch));
}

void cuda_matmul_batched_tn_scaled_dev(const float* d_A, const float* d_B, float* d_C,
                                        int batch, int M, int K, int N, float alpha) {
    ensure_cublas();
    float beta = 0.0f;
    long long int strideB_cublas = (long long int)K * N;
    long long int strideA_cublas = (long long int)K * M;
    long long int strideC = (long long int)M * N;
    CUBLAS_CHECK(cublasSgemmStridedBatched(cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_T, N, M, K,
        &alpha, d_B, N, strideB_cublas, d_A, M, strideA_cublas,
        &beta, d_C, N, strideC, batch));
}

/* Embedding ops */
void cuda_embedding_gather_dev(const float* d_weight, const int* d_ids, float* d_out,
                                int batch_seq, int d_model) {
    int n = batch_seq * d_model;
    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    embedding_gather_kernel<<<grid, BLOCK_SIZE, 0, _stream>>>(d_weight, d_ids, d_out, batch_seq, d_model);
}

void cuda_embedding_scatter_add_dev(float* d_grad_weight, const int* d_ids,
                                     const float* d_grad_out,
                                     int batch_seq, int d_model) {
    int n = batch_seq * d_model;
    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    embedding_scatter_add_kernel<<<grid, BLOCK_SIZE, 0, _stream>>>(
        d_grad_weight, d_ids, d_grad_out, batch_seq, d_model);
}

void cuda_pos_embedding_add_dev(float* d_x, const float* d_pos_weight,
                                 int B, int S, int D) {
    int n = B * S * D;
    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    pos_embedding_add_kernel<<<grid, BLOCK_SIZE, 0, _stream>>>(d_x, d_pos_weight, B, S, D);
}

/* Masking */
void cuda_masked_fill_dev(float* d_x, int total_rows, int S, float fill_val) {
    int n = total_rows * S;
    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    masked_fill_kernel<<<grid, BLOCK_SIZE, 0, _stream>>>(d_x, total_rows, S, fill_val);
}

/* Fused causal mask + softmax: scores (total_rows, S) → probs (total_rows, S)
 * total_rows = BH * S. One thread block per row. */
void cuda_causal_softmax_dev(const float* d_scores, float* d_probs, int total_rows, int S) {
    int threads = (S < BLOCK_SIZE) ? S : BLOCK_SIZE;
    int t = 1;
    while (t < threads) t <<= 1;
    if (t > MAX_THREADS_PER_BLOCK) t = MAX_THREADS_PER_BLOCK;
    threads = t;
    /* Only need 2 * nwarps floats for cross-warp (m,d) reduction */
    int nwarps = threads / 32;
    if (nwarps < 1) nwarps = 1;
    size_t shmem_bytes = 2 * nwarps * sizeof(float);
    causal_softmax_kernel<<<total_rows, threads, shmem_bytes, _stream>>>(
        d_scores, d_probs, total_rows, S);
}

/* Packed causal softmax: scores (total_rows, S) → probs (total_rows, S)
 * total_rows = BH * S. doc_ids: (B*S,) int array of document IDs. */
void cuda_packed_causal_softmax_dev(const float* d_scores, float* d_probs,
                                     const int* d_doc_ids,
                                     int total_rows, int S, int H) {
    int threads = (S < BLOCK_SIZE) ? S : BLOCK_SIZE;
    int t = 1;
    while (t < threads) t <<= 1;
    if (t > MAX_THREADS_PER_BLOCK) t = MAX_THREADS_PER_BLOCK;
    threads = t;
    size_t shmem_bytes = threads * sizeof(float);
    packed_causal_softmax_kernel<<<total_rows, threads, shmem_bytes, _stream>>>(
        d_scores, d_probs, d_doc_ids, total_rows, S, H);
}

/* Dropout */
void cuda_dropout_forward_dev(const float* d_x, float* d_out, float* d_mask,
                               float rate, unsigned long long seed, int n) {
    float scale = 1.0f / (1.0f - rate);
    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    dropout_forward_kernel<<<grid, BLOCK_SIZE, 0, _stream>>>(d_x, d_out, d_mask, rate, scale, seed, n);
}

/* Reduction: sum of squares -> single float */
float cuda_sum_squares_dev(const float* d_x, int n) {
    float* d_out;
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float)));
    CUDA_CHECK(cudaMemset(d_out, 0, sizeof(float)));
    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    sum_squares_kernel<<<grid, BLOCK_SIZE, BLOCK_SIZE * sizeof(float), _stream>>>(d_x, d_out, n);
    float result;
    CUDA_CHECK(cudaMemcpy(&result, d_out, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_out));
    return result;
}

/* Sum over batch*seq: (BS, D) -> (D,), accumulated into d_out.
 * 2D grid: x=ceil(D/32), y=ceil(BS/rows_per_block). Coalesced reads. */
void cuda_sum_axis01_dev(const float* d_x, float* d_out, int BS, int D) {
    int col_blocks = (D + 31) / 32;
    /* Target ~128 row blocks to saturate SMs (RTX 3090 has 82 SMs) */
    int rows_per_block = (BS + 127) / 128;
    if (rows_per_block < 8) rows_per_block = 8;
    int row_blocks = (BS + rows_per_block - 1) / rows_per_block;
    dim3 grid(col_blocks, row_blocks);
    sum_axis01_kernel<<<grid, 256, 0, _stream>>>(d_x, d_out, BS, D, rows_per_block);
}

/* Softmax backward */
void cuda_softmax_backward_dev(const float* d_grad, const float* d_probs,
                                float* d_scores, int rows, int cols) {
    int threads = (cols < BLOCK_SIZE) ? cols : BLOCK_SIZE;
    int t = 1;
    while (t < threads) t <<= 1;
    if (t > MAX_THREADS_PER_BLOCK) t = MAX_THREADS_PER_BLOCK;
    threads = t;
    /* Only need nwarps floats for cross-warp dot reduction */
    int nwarps = threads / 32;
    if (nwarps < 1) nwarps = 1;
    size_t shmem_bytes = nwarps * sizeof(float);
    softmax_backward_kernel<<<rows, threads, shmem_bytes, _stream>>>(
        d_grad, d_probs, d_scores, rows, cols);
}

/* AdamW update */
void cuda_adamw_update_dev(float* d_param, const float* d_grad,
                            float* d_m, float* d_v,
                            float lr, float beta1, float beta2, float eps,
                            float weight_decay, float bc1, float bc2, int n) {
    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    adamw_update_kernel<<<grid, BLOCK_SIZE, 0, _stream>>>(
        d_param, d_grad, d_m, d_v, lr, beta1, beta2, eps,
        weight_decay, bc1, bc2, n);
}

/* ================================================================
 * 4D Transpose — swap axes 1 and 2 for attention head reshape
 *
 * Converts between (B, S, H, dk) and (B, H, S, dk) layouts.
 * This eliminates the CPU round-trip in multi-head attention.
 *
 * Index mapping for (B,A,C,D) → (B,C,A,D):
 *   flat_in  = b*A*C*D + a*C*D + c*D + d
 *   flat_out = b*C*A*D + c*A*D + a*D + d
 * ================================================================ */

/* Transpose axes 1,2: (B, dim1, dim2, dim3) → (B, dim2, dim1, dim3) */
__global__ void transpose_0213_kernel(const float* __restrict__ in,
                                       float* __restrict__ out,
                                       int B, int dim1, int dim2, int dim3) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * dim1 * dim2 * dim3;
    if (idx >= total) return;

    /* Decompose flat index into (b, a, c, d) for input layout (B, dim1, dim2, dim3) */
    int d = idx % dim3;
    int rem = idx / dim3;
    int c = rem % dim2;
    rem = rem / dim2;
    int a = rem % dim1;
    int b = rem / dim1;

    /* Output index for (B, dim2, dim1, dim3) layout */
    int out_idx = b * (dim2 * dim1 * dim3) + c * (dim1 * dim3) + a * dim3 + d;
    out[out_idx] = in[idx];
}

/* Transpose (B, dim1, dim2, dim3) → (B, dim2, dim1, dim3)
 * Used for: (B,S,H,dk) → (B,H,S,dk) and reverse */
void cuda_transpose_0213_dev(const float* d_in, float* d_out,
                              int B, int dim1, int dim2, int dim3) {
    int total = B * dim1 * dim2 * dim3;
    int grid = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;
    transpose_0213_kernel<<<grid, BLOCK_SIZE, 0, _stream>>>(d_in, d_out, B, dim1, dim2, dim3);
}

/* ================================================================
 * Mixed Precision — FP16 kernels and FP32↔FP16 conversion
 *
 * For mixed precision training:
 *   - Forward pass matmuls use FP16 (tensor cores: ~2x faster on Ampere)
 *   - Normalization, softmax, loss stay in FP32 for stability
 *   - Master weights + optimizer state in FP32
 *   - Gradients computed in FP16, loss scaled to prevent underflow
 * ================================================================ */

/* FP32 → FP16 conversion kernel */
__global__ void fp32_to_fp16_kernel(const float* __restrict__ in,
                                     __half* __restrict__ out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = __float2half(in[idx]);
    }
}

/* FP32 -> FP16 conversion with a pre-multiply: out = half(in * scale).
 * Used by the LM-head backward (power-of-two gradient scale): grad_logits
 * entries are <= 1/(B*S*accum) and mostly flush to zero or land in the FP16
 * subnormal range when cast unscaled. scale is a power of two chosen on the
 * host, so in*scale is exact in FP32 and the 1/scale folded into the GEMM
 * alpha undoes it exactly. */
__global__ void fp32_to_fp16_scaled_kernel(const float* __restrict__ in,
                                            __half* __restrict__ out, int n,
                                            float scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = __float2half(in[idx] * scale);
    }
}

/* FP16 → FP32 conversion kernel */
__global__ void fp16_to_fp32_kernel(const __half* __restrict__ in,
                                     float* __restrict__ out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = __half2float(in[idx]);
    }
}

/* Cast FP32 device buffer to FP16 device buffer */
void cuda_cast_fp32_to_fp16_dev(const float* d_in, void* d_out, int n) {
    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    fp32_to_fp16_kernel<<<grid, BLOCK_SIZE, 0, _stream>>>(d_in, (__half*)d_out, n);
}

/* Cast FP16 device buffer to FP32 device buffer */
void cuda_cast_fp16_to_fp32_dev(const void* d_in, float* d_out, int n) {
    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    fp16_to_fp32_kernel<<<grid, BLOCK_SIZE, 0, _stream>>>((__half*)d_in, d_out, n);
}

/* FP32 <-> BF16 conversion (checkpoint load/save and tests; RTN is fine here --
 * these are one-off casts, not the repeated read-modify-write that needs SR). */
__global__ void fp32_to_bf16_kernel(const float* __restrict__ in,
                                     __nv_bfloat16* __restrict__ out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = __float2bfloat16(in[idx]);
    }
}

__global__ void bf16_to_fp32_kernel(const __nv_bfloat16* __restrict__ in,
                                     float* __restrict__ out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = __bfloat162float(in[idx]);
    }
}

/* Cast FP32 device buffer to BF16 device buffer */
void cuda_cast_fp32_to_bf16_dev(const float* d_in, void* d_out, int n) {
    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    fp32_to_bf16_kernel<<<grid, BLOCK_SIZE, 0, _stream>>>(d_in, (__nv_bfloat16*)d_out, n);
}

/* Cast BF16 device buffer to FP32 device buffer */
void cuda_cast_bf16_to_fp32_dev(const void* d_in, float* d_out, int n) {
    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    bf16_to_fp32_kernel<<<grid, BLOCK_SIZE, 0, _stream>>>((__nv_bfloat16*)d_in, d_out, n);
}

/* ---- Static FP16 workspace (grows as needed, never freed) ----
 * Eliminates per-matmul cudaMalloc/cudaFree overhead. Only input
 * matrices are cast to FP16; output C stays FP32 via cublasGemmEx
 * mixed-type support (CUDA_R_16F inputs, CUDA_R_32F output). */
static __half* _fp16_ws = NULL;
static size_t  _fp16_ws_halfs = 0;

static __half* _get_fp16_ws(size_t n_halfs) {
    if (n_halfs > _fp16_ws_halfs) {
        if (_fp16_ws) CUDA_CHECK(cudaFree(_fp16_ws));
        /* Round up to 16MB chunks to avoid frequent reallocs */
        size_t chunk = 8 * 1024 * 1024;  /* 8M halfs = 16 MB */
        size_t alloc = ((n_halfs + chunk - 1) / chunk) * chunk;
        CUDA_CHECK(cudaMalloc(&_fp16_ws, alloc * sizeof(__half)));
        _fp16_ws_halfs = alloc;
    }
    return _fp16_ws;
}

/* Secondary FP16 workspace — used for cast caching in fused backward passes.
 * Activations cast into ws2 persist while ws1 is used for other operands. */
static __half* _fp16_ws2 = NULL;
static size_t  _fp16_ws2_halfs = 0;

static __half* _get_fp16_ws2(size_t n_halfs) {
    if (n_halfs > _fp16_ws2_halfs) {
        if (_fp16_ws2) CUDA_CHECK(cudaFree(_fp16_ws2));
        size_t chunk = 8 * 1024 * 1024;
        size_t alloc = ((n_halfs + chunk - 1) / chunk) * chunk;
        CUDA_CHECK(cudaMalloc(&_fp16_ws2, alloc * sizeof(__half)));
        _fp16_ws2_halfs = alloc;
    }
    return _fp16_ws2;
}

static void _cast_inputs_fp16(const float* d_A, const float* d_B,
                                __half** out_Ah, __half** out_Bh,
                                int sizeA, int sizeB) {
    __half* ws = _get_fp16_ws(sizeA + sizeB);
    *out_Ah = ws;
    *out_Bh = ws + sizeA;
    int gA = (sizeA + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int gB = (sizeB + BLOCK_SIZE - 1) / BLOCK_SIZE;
    fp32_to_fp16_kernel<<<gA, BLOCK_SIZE, 0, _stream>>>(d_A, *out_Ah, sizeA);
    fp32_to_fp16_kernel<<<gB, BLOCK_SIZE, 0, _stream>>>(d_B, *out_Bh, sizeB);
}

/* C(FP32) = A @ B  — FP16 tensor core compute, FP32 accumulate, FP32 output */
void cuda_matmul_2d_fp16_dev(const float* d_A, const float* d_B, float* d_C,
                              int M, int K, int N) {
    ensure_cublas();
    __half *d_Ah, *d_Bh;
    _cast_inputs_fp16(d_A, d_B, &d_Ah, &d_Bh, M * K, K * N);
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
        d_Bh, CUDA_R_16F, N,
        d_Ah, CUDA_R_16F, K,
        &beta,
        d_C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

/* C(FP32) = A @ B^T  — B stored as (N,K) */
void cuda_matmul_2d_fp16_nt_dev(const float* d_A, const float* d_B, float* d_C,
                                  int M, int K, int N) {
    ensure_cublas();
    __half *d_Ah, *d_Bh;
    _cast_inputs_fp16(d_A, d_B, &d_Ah, &d_Bh, M * K, N * K);
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(cublas_handle,
        CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
        d_Bh, CUDA_R_16F, K,
        d_Ah, CUDA_R_16F, K,
        &beta,
        d_C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

/* C(FP32) = A^T @ B  — A stored as (K,M), B is (K,N), result (M,N) */
void cuda_matmul_2d_fp16_tn_dev(const float* d_A, const float* d_B, float* d_C,
                                  int M, int K, int N) {
    ensure_cublas();
    __half *d_Ah, *d_Bh;
    _cast_inputs_fp16(d_A, d_B, &d_Ah, &d_Bh, K * M, K * N);
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_T, N, M, K, &alpha,
        d_Bh, CUDA_R_16F, N,
        d_Ah, CUDA_R_16F, M,
        &beta,
        d_C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

/* C(FP32) += A^T @ B  — accumulate into existing FP32 C */
void cuda_matmul_2d_fp16_tn_acc_dev(const float* d_A, const float* d_B, float* d_C,
                                      int M, int K, int N) {
    ensure_cublas();
    __half *d_Ah, *d_Bh;
    _cast_inputs_fp16(d_A, d_B, &d_Ah, &d_Bh, K * M, K * N);
    float alpha = 1.0f, beta = 1.0f;
    CUBLAS_CHECK(cublasGemmEx(cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_T, N, M, K, &alpha,
        d_Bh, CUDA_R_16F, N,
        d_Ah, CUDA_R_16F, M,
        &beta,
        d_C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

/* C(FP32) += A^T @ B with the gradient operand A cast as half(A * scale) and
 * alpha = 1/scale (beta = 1). Same GEMM as cuda_matmul_2d_fp16_tn_acc_dev;
 * only A is scaled (B is an activation of ordinary magnitude). scale must be
 * a power of two with |A * scale| inside the FP16 range. LM-head dWte only. */
void cuda_matmul_2d_fp16_tn_acc_scaled_dev(const float* d_A, const float* d_B, float* d_C,
                                             int M, int K, int N, float scale) {
    ensure_cublas();
    int sizeA = K * M, sizeB = K * N;
    __half* ws = _get_fp16_ws((size_t)sizeA + (size_t)sizeB);
    __half* d_Ah = ws;
    __half* d_Bh = ws + sizeA;
    int gA = (sizeA + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int gB = (sizeB + BLOCK_SIZE - 1) / BLOCK_SIZE;
    fp32_to_fp16_scaled_kernel<<<gA, BLOCK_SIZE, 0, _stream>>>(d_A, d_Ah, sizeA, scale);
    fp32_to_fp16_kernel<<<gB, BLOCK_SIZE, 0, _stream>>>(d_B, d_Bh, sizeB);
    float alpha = 1.0f / scale, beta = 1.0f;
    CUBLAS_CHECK(cublasGemmEx(cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_T, N, M, K, &alpha,
        d_Bh, CUDA_R_16F, N,
        d_Ah, CUDA_R_16F, M,
        &beta,
        d_C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

/* Batched FP16 matmul: C = A @ B for batch 3D arrays */
void cuda_matmul_batched_fp16_dev(const float* d_A, const float* d_B, float* d_C,
                                   int batch, int M, int K, int N) {
    ensure_cublas();
    int sizeA = batch * M * K, sizeB = batch * K * N;
    __half *d_Ah, *d_Bh;
    _cast_inputs_fp16(d_A, d_B, &d_Ah, &d_Bh, sizeA, sizeB);

    float alpha = 1.0f, beta = 0.0f;
    long long int strideA = (long long int)M * K;
    long long int strideB = (long long int)K * N;
    long long int strideC = (long long int)M * N;

    CUBLAS_CHECK(cublasGemmStridedBatchedEx(cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
        d_Bh, CUDA_R_16F, N, strideB,
        d_Ah, CUDA_R_16F, K, strideA,
        &beta,
        d_C, CUDA_R_32F, N, strideC,
        batch,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

/* Batched FP16 matmul: C = A @ B^T (NT variant) */
void cuda_matmul_batched_fp16_nt_dev(const float* d_A, const float* d_B, float* d_C,
                                      int batch, int M, int K, int N) {
    ensure_cublas();
    int sizeA = batch * M * K, sizeB = batch * N * K;
    __half *d_Ah, *d_Bh;
    _cast_inputs_fp16(d_A, d_B, &d_Ah, &d_Bh, sizeA, sizeB);

    float alpha = 1.0f, beta = 0.0f;
    long long int strideA = (long long int)M * K;
    long long int strideB = (long long int)N * K;
    long long int strideC = (long long int)M * N;

    CUBLAS_CHECK(cublasGemmStridedBatchedEx(cublas_handle,
        CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
        d_Bh, CUDA_R_16F, K, strideB,
        d_Ah, CUDA_R_16F, K, strideA,
        &beta,
        d_C, CUDA_R_32F, N, strideC,
        batch,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

/* Batched FP16 matmul: C = A^T @ B (TN variant) */
void cuda_matmul_batched_fp16_tn_dev(const float* d_A, const float* d_B, float* d_C,
                                      int batch, int M, int K, int N) {
    ensure_cublas();
    int sizeA = batch * K * M, sizeB = batch * K * N;
    __half *d_Ah, *d_Bh;
    _cast_inputs_fp16(d_A, d_B, &d_Ah, &d_Bh, sizeA, sizeB);

    float alpha = 1.0f, beta = 0.0f;
    long long int strideA = (long long int)K * M;
    long long int strideB = (long long int)K * N;
    long long int strideC = (long long int)M * N;

    CUBLAS_CHECK(cublasGemmStridedBatchedEx(cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_T, N, M, K, &alpha,
        d_Bh, CUDA_R_16F, N, strideB,
        d_Ah, CUDA_R_16F, M, strideA,
        &beta,
        d_C, CUDA_R_32F, N, strideC,
        batch,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

/* Batched FP16 scaled: C = alpha * (A @ B^T) — NT with scale */
void cuda_matmul_batched_fp16_nt_scaled_dev(const float* d_A, const float* d_B, float* d_C,
                                             int batch, int M, int K, int N, float alpha) {
    ensure_cublas();
    int sizeA = batch * M * K, sizeB = batch * N * K;
    __half *d_Ah, *d_Bh;
    _cast_inputs_fp16(d_A, d_B, &d_Ah, &d_Bh, sizeA, sizeB);

    float beta = 0.0f;
    long long int strideA = (long long int)M * K;
    long long int strideB = (long long int)N * K;
    long long int strideC = (long long int)M * N;

    CUBLAS_CHECK(cublasGemmStridedBatchedEx(cublas_handle,
        CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
        d_Bh, CUDA_R_16F, K, strideB,
        d_Ah, CUDA_R_16F, K, strideA,
        &beta,
        d_C, CUDA_R_32F, N, strideC,
        batch,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

/* Batched FP16 scaled: C = alpha * (A @ B) — NN with scale */
void cuda_matmul_batched_fp16_scaled_dev(const float* d_A, const float* d_B, float* d_C,
                                          int batch, int M, int K, int N, float alpha) {
    ensure_cublas();
    int sizeA = batch * M * K, sizeB = batch * K * N;
    __half *d_Ah, *d_Bh;
    _cast_inputs_fp16(d_A, d_B, &d_Ah, &d_Bh, sizeA, sizeB);

    float beta = 0.0f;
    long long int strideA = (long long int)M * K;
    long long int strideB = (long long int)K * N;
    long long int strideC = (long long int)M * N;

    CUBLAS_CHECK(cublasGemmStridedBatchedEx(cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
        d_Bh, CUDA_R_16F, N, strideB,
        d_Ah, CUDA_R_16F, K, strideA,
        &beta,
        d_C, CUDA_R_32F, N, strideC,
        batch,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

/* Batched FP16 scaled: C = alpha * (A^T @ B) — TN with scale */
void cuda_matmul_batched_fp16_tn_scaled_dev(const float* d_A, const float* d_B, float* d_C,
                                             int batch, int M, int K, int N, float alpha) {
    ensure_cublas();
    int sizeA = batch * K * M, sizeB = batch * K * N;
    __half *d_Ah, *d_Bh;
    _cast_inputs_fp16(d_A, d_B, &d_Ah, &d_Bh, sizeA, sizeB);

    float beta = 0.0f;
    long long int strideA = (long long int)K * M;
    long long int strideB = (long long int)K * N;
    long long int strideC = (long long int)M * N;

    CUBLAS_CHECK(cublasGemmStridedBatchedEx(cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_T, N, M, K, &alpha,
        d_Bh, CUDA_R_16F, N, strideB,
        d_Ah, CUDA_R_16F, M, strideA,
        &beta,
        d_C, CUDA_R_32F, N, strideC,
        batch,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

/* ============================================================
 * Mixed-precision matmul: A(FP32 activation) + B(pre-cast FP16 weight) → C(FP32)
 * Saves one FP32→FP16 cast per matmul by using pre-stored FP16 weights.
 * ============================================================ */

static void _cast_A_only_fp16(const float* d_A, __half** out_Ah, int sizeA) {
    __half* ws = _get_fp16_ws(sizeA);
    *out_Ah = ws;
    int g = (sizeA + BLOCK_SIZE - 1) / BLOCK_SIZE;
    fp32_to_fp16_kernel<<<g, BLOCK_SIZE, 0, _stream>>>(d_A, *out_Ah, sizeA);
}

/* C(FP32) = A(FP32) @ B(FP16) — B is pre-cast weight */
void cuda_matmul_2d_fp16mix_dev(const float* d_A, const void* d_Bh, float* d_C,
                                 int M, int K, int N) {
    ensure_cublas();
    __half* d_Ah;
    _cast_A_only_fp16(d_A, &d_Ah, M * K);
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
        (const __half*)d_Bh, CUDA_R_16F, N,
        d_Ah, CUDA_R_16F, K,
        &beta,
        d_C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

/* C(FP32) = (1/scale) * (half(A * scale) @ B(FP16)). Same GEMM as
 * cuda_matmul_2d_fp16mix_dev with the FP32 operand A scaled in the cast and
 * the scale undone in alpha. scale must be a power of two with |A * scale|
 * inside the FP16 range. LM-head dX only. */
void cuda_matmul_2d_fp16mix_scaled_dev(const float* d_A, const void* d_Bh, float* d_C,
                                        int M, int K, int N, float scale) {
    ensure_cublas();
    int sizeA = M * K;
    __half* d_Ah = _get_fp16_ws(sizeA);
    int g = (sizeA + BLOCK_SIZE - 1) / BLOCK_SIZE;
    fp32_to_fp16_scaled_kernel<<<g, BLOCK_SIZE, 0, _stream>>>(d_A, d_Ah, sizeA, scale);
    float alpha = 1.0f / scale, beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
        (const __half*)d_Bh, CUDA_R_16F, N,
        d_Ah, CUDA_R_16F, K,
        &beta,
        d_C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

/* C(FP32) = A(FP32) @ B(FP16)^T — B stored as (N,K), B is pre-cast weight */
void cuda_matmul_2d_fp16mix_nt_dev(const float* d_A, const void* d_Bh, float* d_C,
                                     int M, int K, int N) {
    ensure_cublas();
    __half* d_Ah;
    _cast_A_only_fp16(d_A, &d_Ah, M * K);
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(cublas_handle,
        CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
        (const __half*)d_Bh, CUDA_R_16F, K,
        d_Ah, CUDA_R_16F, K,
        &beta,
        d_C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

/* ============================================================
 * INT8 Tensor Core Matmul — 2x faster than FP16 on Ampere (284 TOPS)
 *
 * Per-tensor quantization: scale = 127.0 / absmax(tensor)
 * INT8 matmul via cublasLt: D = alpha * (A_int8 @ B_int8) + bias
 * where alpha = 1.0 / (scale_A * scale_B) for dequantization.
 * ============================================================ */

/* Absmax reduction: find max(|x[i]|) across all elements.
 * Result is accumulated via atomicMax on positive floats. */
__global__ void absmax_kernel(const float* __restrict__ x,
                               float* __restrict__ result, int n) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    float max_val = 0.0f;

    /* Grid-stride loop */
    for (int i = blockIdx.x * blockDim.x + tid; i < n;
         i += blockDim.x * gridDim.x) {
        float v = fabsf(x[i]);
        if (v > max_val) max_val = v;
    }
    sdata[tid] = max_val;
    __syncthreads();

    /* Block-level reduction */
    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s && sdata[tid + s] > sdata[tid])
            sdata[tid] = sdata[tid + s];
        __syncthreads();
    }
    /* Warp-level reduction */
    if (tid < 32) {
        volatile float* vs = sdata;
        if (blockDim.x >= 64 && vs[tid + 32] > vs[tid]) vs[tid] = vs[tid + 32];
        if (vs[tid + 16] > vs[tid]) vs[tid] = vs[tid + 16];
        if (vs[tid + 8] > vs[tid]) vs[tid] = vs[tid + 8];
        if (vs[tid + 4] > vs[tid]) vs[tid] = vs[tid + 4];
        if (vs[tid + 2] > vs[tid]) vs[tid] = vs[tid + 2];
        if (vs[tid + 1] > vs[tid]) vs[tid] = vs[tid + 1];
    }
    if (tid == 0) {
        /* atomicMax for positive floats: int bit pattern preserves ordering */
        atomicMax((int*)result, __float_as_int(sdata[0]));
    }
}

/* Quantize FP32 → INT8: reads absmax from GPU memory (no D2H copy).
 * out[i] = clamp(round(x[i] * 127.0 / *d_absmax), -128, 127) */
__global__ void quantize_int8_auto_kernel(const float* __restrict__ x,
                                            int8_t* __restrict__ out,
                                            const float* __restrict__ d_absmax,
                                            int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float amax = *d_absmax;
    float scale = (amax > 0.0f) ? 127.0f / amax : 1.0f;
    float v = roundf(x[i] * scale);
    v = fminf(fmaxf(v, -128.0f), 127.0f);
    out[i] = (int8_t)v;
}

/* Quantize FP32 → INT8 with pre-computed host scale */
__global__ void quantize_int8_kernel(const float* __restrict__ x,
                                      int8_t* __restrict__ out,
                                      float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = roundf(x[i] * scale);
    v = fminf(fmaxf(v, -128.0f), 127.0f);
    out[i] = (int8_t)v;
}

/* Dequantize INT32 → FP32 + bias, reading absmax_A from GPU memory.
 * out[i] = x_int32[i] * (absmax_A / 127.0) * (absmax_B / 127.0) + bias[col]
 * = x_int32[i] * inv_scale_B * (*d_absmax_A / 127.0) + bias[col] */
__global__ void dequant_bias_auto_kernel(const int32_t* __restrict__ x,
                                           const float* __restrict__ bias,
                                           float* __restrict__ out,
                                           const float* __restrict__ d_absmax_A,
                                           float inv_scale_B,
                                           int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    int col = i % cols;
    float inv_scale = (*d_absmax_A / 127.0f) * inv_scale_B;
    out[i] = (float)x[i] * inv_scale + bias[col];
}

/* Static INT8 workspace */
static int8_t* _int8_ws = NULL;
static int _int8_ws_size = 0;

static int8_t* _get_int8_ws(int size) {
    if (size > _int8_ws_size) {
        if (_int8_ws) cudaFree(_int8_ws);
        CUDA_CHECK(cudaMalloc(&_int8_ws, size));
        _int8_ws_size = size;
    }
    return _int8_ws;
}

/* Static INT32 output buffer */
static int32_t* _int32_ws = NULL;
static int _int32_ws_size = 0;

static int32_t* _get_int32_ws(int size) {
    if (size > _int32_ws_size) {
        if (_int32_ws) cudaFree(_int32_ws);
        CUDA_CHECK(cudaMalloc(&_int32_ws, (size_t)size * sizeof(int32_t)));
        _int32_ws_size = size;
    }
    return _int32_ws;
}

/* Static absmax buffer (single float on GPU) */
static float* _d_absmax = NULL;

/* Pre-quantize weight FP32 → INT8 (D2H copy OK here, runs once at init).
 * Returns scale = 127.0 / absmax(weight). */
void cuda_quantize_weight_int8_dev(const float* d_weight, int8_t* d_out,
                                     float* h_scale, int n) {
    if (!_d_absmax) {
        CUDA_CHECK(cudaMalloc(&_d_absmax, sizeof(float)));
    }
    CUDA_CHECK(cudaMemsetAsync(_d_absmax, 0, sizeof(float), _stream));

    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (grid > 256) grid = 256;
    absmax_kernel<<<grid, BLOCK_SIZE, BLOCK_SIZE * sizeof(float), _stream>>>(
        d_weight, _d_absmax, n);

    float absmax;
    CUDA_CHECK(cudaMemcpy(&absmax, _d_absmax, sizeof(float), cudaMemcpyDeviceToHost));
    if (absmax == 0.0f) absmax = 1.0f;

    float scale = 127.0f / absmax;
    *h_scale = scale;

    int qgrid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    quantize_int8_kernel<<<qgrid, BLOCK_SIZE, 0, _stream>>>(d_weight, d_out, scale, n);
}

/* Fused: quantize activation + INT8 matmul + dequantize + bias — ALL ON GPU.
 * C(FP32) = A(FP32, M,K) @ B_int8(K,N) + bias(N)
 * No D2H copy during forward! Absmax stays on GPU, read by kernels. */
void cuda_matmul_int8mix_bias_dev(const float* d_A, const int8_t* d_B_int8,
                                    float scale_B, const float* d_bias,
                                    float* d_C, int M, int K, int N) {
    ensure_cublaslt();
    if (!_d_absmax) {
        CUDA_CHECK(cudaMalloc(&_d_absmax, sizeof(float)));
    }

    int sizeA = M * K;
    int sizeC = M * N;

    /* 1. Compute absmax of activation A (on GPU) */
    CUDA_CHECK(cudaMemsetAsync(_d_absmax, 0, sizeof(float), _stream));
    int grid = (sizeA + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (grid > 256) grid = 256;
    absmax_kernel<<<grid, BLOCK_SIZE, BLOCK_SIZE * sizeof(float), _stream>>>(
        d_A, _d_absmax, sizeA);

    /* 2. Quantize A → INT8 (reads absmax from GPU, no D2H) */
    int8_t* d_A_int8 = _get_int8_ws(sizeA);
    int qgrid = (sizeA + BLOCK_SIZE - 1) / BLOCK_SIZE;
    quantize_int8_auto_kernel<<<qgrid, BLOCK_SIZE, 0, _stream>>>(
        d_A, d_A_int8, _d_absmax, sizeA);

    /* 3. INT8 matmul via cublasLt → INT32 output */
    int32_t* d_C32 = _get_int32_ws(sizeC);
    int32_t alpha_i = 1, beta_i = 0;

    cublasLtMatmulDesc_t matmulDesc;
    cublasLtMatrixLayout_t layoutA, layoutB, layoutC;

    CUBLASLT_CHECK(cublasLtMatmulDescCreate(&matmulDesc, CUBLAS_COMPUTE_32I, CUDA_R_32I));

    cublasOperation_t opN = CUBLAS_OP_N;
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSA,
                                                   &opN, sizeof(opN)));
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSB,
                                                   &opN, sizeof(opN)));

    /* Row-major trick: C^T = B^T @ A^T */
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutA, CUDA_R_8I, N, K, N));
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutB, CUDA_R_8I, K, M, K));
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutC, CUDA_R_32I, N, M, N));

    CUBLASLT_CHECK(cublasLtMatmul(cublaslt_handle, matmulDesc,
        &alpha_i, d_B_int8, layoutA, d_A_int8, layoutB,
        &beta_i, d_C32, layoutC, d_C32, layoutC,
        NULL, NULL, 0, _stream));

    /* 4. Dequantize + bias (reads absmax_A from GPU, no D2H) */
    float inv_scale_B = 1.0f / scale_B;  /* = absmax_B / 127.0 */
    int dgrid = (sizeC + BLOCK_SIZE - 1) / BLOCK_SIZE;
    dequant_bias_auto_kernel<<<dgrid, BLOCK_SIZE, 0, _stream>>>(
        d_C32, d_bias, d_C, _d_absmax, inv_scale_B, M, N);

    cublasLtMatrixLayoutDestroy(layoutA);
    cublasLtMatrixLayoutDestroy(layoutB);
    cublasLtMatrixLayoutDestroy(layoutC);
    cublasLtMatmulDescDestroy(matmulDesc);
}

/* ============================================================
 * cuBLASLt Epilogue Fusion: matmul + bias (+ optional GELU) in one kernel.
 * Eliminates separate add_bias and fused_bias_gelu kernel launches.
 * ============================================================ */

/* C(FP32) = A(FP32) @ B(FP16) + bias — bias fused into matmul via cuBLASLt epilogue
 * A is row-major (M, K), B is pre-cast FP16 row-major (K, N), bias is (N,)
 * Output C is row-major (M, N) with bias added per-row */
void cuda_matmul_bias_fp16mix_dev(const float* d_A, const void* d_Bh,
                                    const float* d_bias, float* d_C,
                                    int M, int K, int N) {
    ensure_cublas();
    ensure_cublaslt();

    __half* d_Ah;
    _cast_A_only_fp16(d_A, &d_Ah, M * K);

    cublasLtMatmulDesc_t matmulDesc;
    cublasLtMatrixLayout_t layoutA, layoutB, layoutC;
    float alpha = 1.0f, beta = 0.0f;

    /* cuBLAS is column-major: we compute C^T = B^T @ A^T
     * A row-major (M,K) → A^T col-major (K,M) with ld=K → in cuBLAS: second operand
     * B row-major (K,N) → B^T col-major (N,K) with ld=N → in cuBLAS: first operand
     * C row-major (M,N) → C^T col-major (N,M) with ld=N */
    CUBLASLT_CHECK(cublasLtMatmulDescCreate(&matmulDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t opN = CUBLAS_OP_N;
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));

    /* Epilogue: add bias after matmul */
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &d_bias, sizeof(d_bias)));
    cublasDataType_t biasType = CUDA_R_32F;
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &biasType, sizeof(biasType)));

    /* Layout for B^T as first operand: (N, K) col-major, ld=N */
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutB, CUDA_R_16F, N, K, N));
    /* Layout for A^T as second operand: (K, M) col-major, ld=K */
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutA, CUDA_R_16F, K, M, K));
    /* Layout for C^T: (N, M) col-major, ld=N */
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutC, CUDA_R_32F, N, M, N));

    cublasLtMatmulAlgo_t* algo = _get_algo(matmulDesc, layoutB, layoutA, layoutC,
        d_Bh, d_Ah, d_C, &alpha, &beta,
        M, N, K, CUBLAS_OP_N, CUBLAS_OP_N, (int)CUBLASLT_EPILOGUE_BIAS);

    CUBLASLT_CHECK(cublasLtMatmul(cublaslt_handle, matmulDesc,
        &alpha,
        d_Bh, layoutB,   /* first operand: B^T */
        d_Ah, layoutA,   /* second operand: A^T */
        &beta,
        d_C, layoutC,    /* C initial (not used, beta=0) */
        d_C, layoutC,    /* D output = alpha*A*B + beta*C + bias */
        algo,            /* autotuned algo (NULL if autotune disabled) */
        _cublas_workspace, _cublas_workspace_size,
        _stream));

    cublasLtMatmulDescDestroy(matmulDesc);
    cublasLtMatrixLayoutDestroy(layoutA);
    cublasLtMatrixLayoutDestroy(layoutB);
    cublasLtMatrixLayoutDestroy(layoutC);
}

/* C(FP32) = GELU(A(FP32) @ B(FP16) + bias) — matmul + bias + GELU in one kernel
 * Same as above but with GELU activation fused into epilogue */
void cuda_matmul_bias_gelu_fp16mix_dev(const float* d_A, const void* d_Bh,
                                         const float* d_bias, float* d_C,
                                         float* d_pre_gelu,
                                         int M, int K, int N) {
    ensure_cublas();
    ensure_cublaslt();

    __half* d_Ah;
    _cast_A_only_fp16(d_A, &d_Ah, M * K);

    cublasLtMatmulDesc_t matmulDesc;
    cublasLtMatrixLayout_t layoutA, layoutB, layoutC;
    float alpha = 1.0f, beta = 0.0f;

    CUBLASLT_CHECK(cublasLtMatmulDescCreate(&matmulDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t opN = CUBLAS_OP_N;
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));

    /* Epilogue: bias + GELU, save pre-GELU for backward */
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_GELU_AUX_BIAS;
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &d_bias, sizeof(d_bias)));
    cublasDataType_t biasType = CUDA_R_32F;
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &biasType, sizeof(biasType)));
    /* Aux buffer for pre-GELU values (needed for backward) */
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, &d_pre_gelu, sizeof(d_pre_gelu)));
    int64_t aux_ld = (int64_t)N;
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, &aux_ld, sizeof(aux_ld)));

    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutB, CUDA_R_16F, N, K, N));
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutA, CUDA_R_16F, K, M, K));
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutC, CUDA_R_32F, N, M, N));

    cublasLtMatmulAlgo_t* algo = _get_algo(matmulDesc, layoutB, layoutA, layoutC,
        d_Bh, d_Ah, d_C, &alpha, &beta,
        M, N, K, CUBLAS_OP_N, CUBLAS_OP_N, (int)CUBLASLT_EPILOGUE_GELU_AUX_BIAS);

    CUBLASLT_CHECK(cublasLtMatmul(cublaslt_handle, matmulDesc,
        &alpha,
        d_Bh, layoutB,
        d_Ah, layoutA,
        &beta,
        d_C, layoutC,
        d_C, layoutC,
        algo,
        _cublas_workspace, _cublas_workspace_size,
        _stream));

    cublasLtMatmulDescDestroy(matmulDesc);
    cublasLtMatrixLayoutDestroy(layoutA);
    cublasLtMatrixLayoutDestroy(layoutB);
    cublasLtMatrixLayoutDestroy(layoutC);
}

/* ============================================================
 * FP16-native matmul variants: A is already FP16 (from LN FP16 output)
 * Skip _cast_A_only_fp16 entirely — saves one kernel launch per matmul.
 * ============================================================ */

/* C(FP32) = A_h(FP16) @ B_h(FP16) + bias — A already FP16 */
void cuda_matmul_bias_fp16native_dev(const void* d_Ah, const void* d_Bh,
                                      const float* d_bias, float* d_C,
                                      int M, int K, int N) {
    ensure_cublas();
    ensure_cublaslt();

    cublasLtMatmulDesc_t matmulDesc;
    cublasLtMatrixLayout_t layoutA, layoutB, layoutC;
    float alpha = 1.0f, beta = 0.0f;

    CUBLASLT_CHECK(cublasLtMatmulDescCreate(&matmulDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t opN = CUBLAS_OP_N;
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));

    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &d_bias, sizeof(d_bias)));
    cublasDataType_t biasType = CUDA_R_32F;
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &biasType, sizeof(biasType)));

    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutB, CUDA_R_16F, N, K, N));
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutA, CUDA_R_16F, K, M, K));
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutC, CUDA_R_32F, N, M, N));

    cublasLtMatmulAlgo_t* algo = _get_algo(matmulDesc, layoutB, layoutA, layoutC,
        d_Bh, (const __half*)d_Ah, d_C, &alpha, &beta,
        M, N, K, CUBLAS_OP_N, CUBLAS_OP_N, (int)CUBLASLT_EPILOGUE_BIAS);

    CUBLASLT_CHECK(cublasLtMatmul(cublaslt_handle, matmulDesc,
        &alpha,
        d_Bh, layoutB,
        (const __half*)d_Ah, layoutA,
        &beta,
        d_C, layoutC,
        d_C, layoutC,
        algo,
        _cublas_workspace, _cublas_workspace_size,
        _stream));

    cublasLtMatmulDescDestroy(matmulDesc);
    cublasLtMatrixLayoutDestroy(layoutA);
    cublasLtMatrixLayoutDestroy(layoutB);
    cublasLtMatrixLayoutDestroy(layoutC);
}

/* C(FP32) = GELU(A_h(FP16) @ B_h(FP16) + bias) — A already FP16 */
void cuda_matmul_bias_gelu_fp16native_dev(const void* d_Ah, const void* d_Bh,
                                            const float* d_bias, float* d_C,
                                            float* d_pre_gelu,
                                            int M, int K, int N) {
    ensure_cublas();
    ensure_cublaslt();

    cublasLtMatmulDesc_t matmulDesc;
    cublasLtMatrixLayout_t layoutA, layoutB, layoutC;
    float alpha = 1.0f, beta = 0.0f;

    CUBLASLT_CHECK(cublasLtMatmulDescCreate(&matmulDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t opN = CUBLAS_OP_N;
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));

    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_GELU_AUX_BIAS;
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &d_bias, sizeof(d_bias)));
    cublasDataType_t biasType = CUDA_R_32F;
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &biasType, sizeof(biasType)));
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, &d_pre_gelu, sizeof(d_pre_gelu)));
    int64_t aux_ld = (int64_t)N;
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, &aux_ld, sizeof(aux_ld)));

    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutB, CUDA_R_16F, N, K, N));
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutA, CUDA_R_16F, K, M, K));
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutC, CUDA_R_32F, N, M, N));

    cublasLtMatmulAlgo_t* algo = _get_algo(matmulDesc, layoutB, layoutA, layoutC,
        d_Bh, (const __half*)d_Ah, d_C, &alpha, &beta,
        M, N, K, CUBLAS_OP_N, CUBLAS_OP_N, (int)CUBLASLT_EPILOGUE_GELU_AUX_BIAS);

    CUBLASLT_CHECK(cublasLtMatmul(cublaslt_handle, matmulDesc,
        &alpha,
        d_Bh, layoutB,
        (const __half*)d_Ah, layoutA,
        &beta,
        d_C, layoutC,
        d_C, layoutC,
        algo,
        _cublas_workspace, _cublas_workspace_size,
        _stream));

    cublasLtMatmulDescDestroy(matmulDesc);
    cublasLtMatrixLayoutDestroy(layoutA);
    cublasLtMatrixLayoutDestroy(layoutB);
    cublasLtMatrixLayoutDestroy(layoutC);
}

/* ============================================================
 * FP16-OUTPUT matmul variants: compute in FP32, output FP16.
 * Halves activation cache memory with zero copy overhead.
 * Used for forward-pass activations; backward still outputs FP32.
 * ============================================================ */

/* C_h(FP16) = A_h(FP16) @ B_h(FP16) + bias — FP16 in, FP16 out, FP32 compute
 * Uses cublasGemmEx (simpler) + separate bias add kernel for FP16 output. */
__global__ void add_bias_fp16_kernel(const float* bias, __half* out, int M, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    int col = idx % N;
    out[idx] = __float2half(__half2float(out[idx]) + bias[col]);
}

void cuda_matmul_bias_fp16out_dev(const void* d_Ah, const void* d_Bh,
                                   const float* d_bias, void* d_Ch,
                                   int M, int K, int N) {
    ensure_cublas();
    float alpha = 1.0f, beta = 0.0f;
    /* C(FP16) = A(FP16) @ B(FP16), compute in FP32 */
    CUBLAS_CHECK(cublasGemmEx(cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
        &alpha,
        d_Bh, CUDA_R_16F, N,
        d_Ah, CUDA_R_16F, K,
        &beta,
        d_Ch, CUDA_R_16F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    /* Add bias in-place */
    int total = M * N;
    int blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;
    add_bias_fp16_kernel<<<blocks, BLOCK_SIZE, 0, _stream>>>(d_bias, (__half*)d_Ch, M, N);
}

/* C_h(FP16) = A_h(FP16) @ B_h(FP16) — NO bias. For use with fused_bias_split_qkv. */
void cuda_matmul_fp16out_dev(const void* d_Ah, const void* d_Bh, void* d_Ch,
                              int M, int K, int N) {
    ensure_cublas();
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
        &alpha,
        d_Bh, CUDA_R_16F, N,
        d_Ah, CUDA_R_16F, K,
        &beta,
        d_Ch, CUDA_R_16F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

/* Fused: read FP16 QKV matmul output (BS, 3D) + add bias + split + transpose →
 * write FP32 Q/K/V heads (B,H,S,dk) for flash attention AND FP16 Q_h/K_h/V_h for cache.
 * 1 kernel replaces: add_bias_fp16 + split_qkv_transpose_fp16 + 3× fp16_to_fp32.
 * Single pass: 1 read from VRAM, 2 writes (FP32 heads + FP16 cache). */
__global__ void fused_bias_split_qkv_fp16_kernel(
        const __half* __restrict__ qkv_h,     /* (BS, 3D) FP16 from matmul */
        const float*  __restrict__ bias,       /* (3D,) FP32 */
        float*  __restrict__ Q_fp32, float*  __restrict__ K_fp32, float*  __restrict__ V_fp32,
        __half* __restrict__ Q_fp16, __half* __restrict__ K_fp16, __half* __restrict__ V_fp16,
        int B, int S, int H, int dk) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int D = H * dk;
    int BS = B * S;
    int total = BS * D;
    if (idx >= total) return;

    int d = idx % dk;
    int rem = idx / dk;
    int h = rem % H;
    int row = rem / H;
    int b = row / S;
    int s = row % S;

    /* Source: qkv_h[row][h*dk + d] for Q, +D for K, +2D for V */
    int src_base = row * 3 * D + h * dk + d;
    int bias_base = h * dk + d;

    /* Dest: heads[b][h][s][d] */
    int dst = ((b * H + h) * S + s) * dk + d;

    /* Read FP16, add bias in FP32 registers, write both FP32 and FP16 */
    float q = __half2float(qkv_h[src_base])         + bias[bias_base];
    float k = __half2float(qkv_h[src_base + D])     + bias[bias_base + D];
    float v = __half2float(qkv_h[src_base + 2 * D]) + bias[bias_base + 2 * D];

    Q_fp32[dst] = q;  K_fp32[dst] = k;  V_fp32[dst] = v;
    Q_fp16[dst] = __float2half(q);  K_fp16[dst] = __float2half(k);  V_fp16[dst] = __float2half(v);
}

void cuda_fused_bias_split_qkv_fp16_dev(
        const void* qkv_h, const float* bias,
        float* Q_fp32, float* K_fp32, float* V_fp32,
        void* Q_fp16, void* K_fp16, void* V_fp16,
        int B, int S, int H, int dk) {
    int total = B * S * H * dk;
    int blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;
    fused_bias_split_qkv_fp16_kernel<<<blocks, BLOCK_SIZE, 0, _stream>>>(
        (const __half*)qkv_h, bias,
        Q_fp32, K_fp32, V_fp32,
        (__half*)Q_fp16, (__half*)K_fp16, (__half*)V_fp16,
        B, S, H, dk);
}

/* C_h(FP16) = GELU(A_h(FP16) @ B_h(FP16) + bias), pre_gelu(FP32) saved — FP16 out
 * Uses cublasGemmEx for matmul + separate fused bias+GELU kernel */
__global__ void bias_gelu_fp16out_kernel(const float* bias, __half* out, float* pre_gelu, int M, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    int col = idx % N;
    float x = __half2float(out[idx]) + bias[col];
    pre_gelu[idx] = x;
    /* GELU approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))) */
    float x3 = x * x * x;
    float t = tanhf(0.7978845608f * (x + 0.044715f * x3));
    out[idx] = __float2half(0.5f * x * (1.0f + t));
}

void cuda_matmul_bias_gelu_fp16out_dev(const void* d_Ah, const void* d_Bh,
                                        const float* d_bias, void* d_Ch,
                                        float* d_pre_gelu,
                                        int M, int K, int N) {
    ensure_cublas();
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
        &alpha,
        d_Bh, CUDA_R_16F, N,
        d_Ah, CUDA_R_16F, K,
        &beta,
        d_Ch, CUDA_R_16F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    int total = M * N;
    int blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;
    bias_gelu_fp16out_kernel<<<blocks, BLOCK_SIZE, 0, _stream>>>(d_bias, (__half*)d_Ch, d_pre_gelu, M, N);
}

/* ============================================================ */

/* C(FP32) = (A(FP32) @ B(FP16)^T) * GELU'(AUX) — fused matmul_nt + DGELU backward
 * Used for FFN backward: d_hidden_pre = (grad @ W2^T) * GELU'(hidden_pre)
 * B stored as (N,K) row-major (NT layout), AUX = hidden_pre from forward.
 *
 * Row-major: C(M,N) = A(M,K) @ B(N,K)^T
 * Col-major: C_col(N,M) = B_col^T(N,K) @ A_col(K,M)
 *   B_col stored as (K,N) col-major with ld=K → TRANSA=T */
void cuda_matmul_dgelu_fp16mix_nt_dev(const float* d_A, const void* d_Bh,
                                        const float* d_aux, float* d_C,
                                        int M, int K, int N) {
    ensure_cublas();
    ensure_cublaslt();

    __half* d_Ah;
    _cast_A_only_fp16(d_A, &d_Ah, M * K);

    cublasLtMatmulDesc_t matmulDesc;
    cublasLtMatrixLayout_t layoutA, layoutB, layoutC;
    float alpha = 1.0f, beta = 0.0f;

    CUBLASLT_CHECK(cublasLtMatmulDescCreate(&matmulDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t opT = CUBLAS_OP_T;
    cublasOperation_t opN = CUBLAS_OP_N;
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));

    /* Epilogue: DGELU — multiply result by GELU'(aux) */
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_DGELU;
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, &d_aux, sizeof(d_aux)));
    int64_t aux_ld = (int64_t)N;
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, &aux_ld, sizeof(aux_ld)));

    /* B is (N,K) row-major → col-major (K,N) with ld=K, transposed by CUBLAS_OP_T */
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutB, CUDA_R_16F, K, N, K));
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutA, CUDA_R_16F, K, M, K));
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutC, CUDA_R_32F, N, M, N));

    cublasLtMatmulAlgo_t* algo = _get_algo(matmulDesc, layoutB, layoutA, layoutC,
        d_Bh, d_Ah, d_C, &alpha, &beta,
        M, N, K, CUBLAS_OP_T, CUBLAS_OP_N, (int)CUBLASLT_EPILOGUE_DGELU);

    CUBLASLT_CHECK(cublasLtMatmul(cublaslt_handle, matmulDesc,
        &alpha,
        d_Bh, layoutB,
        d_Ah, layoutA,
        &beta,
        d_C, layoutC,
        d_C, layoutC,
        algo,
        _cublas_workspace, _cublas_workspace_size,
        _stream));

    cublasLtMatmulDescDestroy(matmulDesc);
    cublasLtMatrixLayoutDestroy(layoutA);
    cublasLtMatrixLayoutDestroy(layoutB);
    cublasLtMatrixLayoutDestroy(layoutC);
}

/* C(FP32) += A^T(K,M) @ B(K,N) with bias gradient: bgrad(N) = colReduce(B)
 * Fuses weight gradient accumulation + bias gradient computation into one cuBLASLt call.
 *
 * Row-major: C(M,N) += A(K,M)^T @ B(K,N), bgrad(N) = sum(B, axis=0)
 * Col-major: C_col(N,M) += B_col(N,K) @ A_col(M,K)^T
 *   TRANSA=N on B_col, TRANSB=T on A_col
 *   BGRADB epilogue: bgrad = colReduction of input B in col-major sense
 *   B_col is (N,K), colReduction sums over K (rows in col-major) → bgrad(N) */
void cuda_matmul_tn_acc_bgrad_dev(const float* d_A, const float* d_B, float* d_C,
                                    float* d_bgrad, int M, int K, int N) {
    ensure_cublas();
    ensure_cublaslt();

    __half *d_Ah, *d_Bh;
    _cast_inputs_fp16(d_A, d_B, &d_Ah, &d_Bh, K * M, K * N);

    cublasLtMatmulDesc_t matmulDesc;
    cublasLtMatrixLayout_t layoutA, layoutB, layoutC;
    float alpha = 1.0f, beta = 1.0f;  /* accumulate into C */

    CUBLASLT_CHECK(cublasLtMatmulDescCreate(&matmulDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t opN = CUBLAS_OP_N;
    cublasOperation_t opT = CUBLAS_OP_T;
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opT, sizeof(opT)));

    /* BGRADB epilogue: compute bias gradient as column reduction of B (first operand) */
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BGRADB;
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &d_bgrad, sizeof(d_bgrad)));
    cublasDataType_t biasType = CUDA_R_32F;
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &biasType, sizeof(biasType)));

    /* Col-major layouts: B_col(N,K) @ A_col(M,K)^T → C_col(N,M) */
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutB, CUDA_R_16F, N, K, N));   /* first operand (TRANSA=N) */
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutA, CUDA_R_16F, M, K, M));   /* second operand (TRANSB=T) */
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutC, CUDA_R_32F, N, M, N));

    cublasLtMatmulAlgo_t* algo = _get_algo(matmulDesc, layoutB, layoutA, layoutC,
        d_Bh, d_Ah, d_C, &alpha, &beta,
        M, N, K, CUBLAS_OP_N, CUBLAS_OP_T, (int)CUBLASLT_EPILOGUE_BGRADB);

    CUBLASLT_CHECK(cublasLtMatmul(cublaslt_handle, matmulDesc,
        &alpha,
        d_Bh, layoutB,
        d_Ah, layoutA,
        &beta,
        d_C, layoutC,
        d_C, layoutC,
        algo,
        _cublas_workspace, _cublas_workspace_size,
        _stream));

    cublasLtMatmulDescDestroy(matmulDesc);
    cublasLtMatrixLayoutDestroy(layoutA);
    cublasLtMatrixLayoutDestroy(layoutB);
    cublasLtMatrixLayoutDestroy(layoutC);
}

/* C(FP32) = A(FP32) @ B(FP16)^T + bias — B stored as (N,K), transposed
 * Used for LM head: logits = x @ token_weight^T + bias
 *
 * Row-major: C(M,N) = A(M,K) @ B(N,K)^T
 * Column-major view: C_col(N,M) = B_col^T @ A_col
 *   where B_col is stored as (K,N) with ld=K, A_col is stored as (K,M) with ld=K
 *   TRANSA=T on B_col: (K,N)→(N,K), then (N,K)@(K,M)→(N,M) ✓ */
void cuda_matmul_bias_fp16mix_nt_dev(const float* d_A, const void* d_Bh,
                                       const float* d_bias, float* d_C,
                                       int M, int K, int N) {
    ensure_cublas();
    ensure_cublaslt();

    __half* d_Ah;
    _cast_A_only_fp16(d_A, &d_Ah, M * K);

    cublasLtMatmulDesc_t matmulDesc;
    cublasLtMatrixLayout_t layoutA, layoutB, layoutC;
    float alpha = 1.0f, beta = 0.0f;

    CUBLASLT_CHECK(cublasLtMatmulDescCreate(&matmulDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t opT = CUBLAS_OP_T;
    cublasOperation_t opN = CUBLAS_OP_N;
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));

    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &d_bias, sizeof(d_bias)));
    cublasDataType_t biasType = CUDA_R_32F;
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &biasType, sizeof(biasType)));

    /* B_col stored as (K, N) col-major, ld=K — will be transposed by CUBLAS_OP_T */
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutB, CUDA_R_16F, K, N, K));
    /* A_col stored as (K, M) col-major, ld=K */
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutA, CUDA_R_16F, K, M, K));
    /* C_col: (N, M) col-major, ld=N */
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutC, CUDA_R_32F, N, M, N));

    cublasLtMatmulAlgo_t* algo = _get_algo(matmulDesc, layoutB, layoutA, layoutC,
        d_Bh, d_Ah, d_C, &alpha, &beta,
        M, N, K, CUBLAS_OP_T, CUBLAS_OP_N, (int)CUBLASLT_EPILOGUE_BIAS);

    CUBLASLT_CHECK(cublasLtMatmul(cublaslt_handle, matmulDesc,
        &alpha,
        d_Bh, layoutB,
        d_Ah, layoutA,
        &beta,
        d_C, layoutC,
        d_C, layoutC,
        algo,
        _cublas_workspace, _cublas_workspace_size,
        _stream));

    cublasLtMatmulDescDestroy(matmulDesc);
    cublasLtMatrixLayoutDestroy(layoutA);
    cublasLtMatrixLayoutDestroy(layoutB);
    cublasLtMatrixLayoutDestroy(layoutC);
}

/* Set cuBLAS math mode: 0=default, 1=TF32 tensor ops, 2=pedantic (no TF32) */
void cuda_set_math_mode(int mode) {
    ensure_cublas();
    switch (mode) {
        case 0: CUBLAS_CHECK(cublasSetMathMode(cublas_handle, CUBLAS_DEFAULT_MATH)); break;
        case 1: CUBLAS_CHECK(cublasSetMathMode(cublas_handle, CUBLAS_TF32_TENSOR_OP_MATH)); break;
        case 2: CUBLAS_CHECK(cublasSetMathMode(cublas_handle, CUBLAS_PEDANTIC_MATH)); break;
    }
}

/* Loss scale kernel: scale all gradients by a factor */
__global__ void scale_loss_kernel(float* __restrict__ grad, float scale, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) grad[idx] *= scale;
}

void cuda_scale_loss_dev(float* d_grad, float scale, int n) {
    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    scale_loss_kernel<<<grid, BLOCK_SIZE, 0, _stream>>>(d_grad, scale, n);
}

/* Check for inf/nan in a buffer — returns 1 if any inf/nan found */
__global__ void check_inf_nan_kernel(const float* __restrict__ data, int* result, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float val = data[idx];
        if (isinf(val) || isnan(val)) {
            atomicOr(result, 1);
        }
    }
}

int cuda_check_inf_nan_dev(const float* d_data, int n) {
    int* d_result;
    CUDA_CHECK(cudaMalloc(&d_result, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_result, 0, sizeof(int)));
    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    check_inf_nan_kernel<<<grid, BLOCK_SIZE, 0, _stream>>>(d_data, d_result, n);
    int result;
    CUDA_CHECK(cudaMemcpy(&result, d_result, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_result));
    return result;
}

/* ================================================================
 * Flash Attention — Tiled SRAM-resident attention with online softmax
 *
 * Your idea: keep all intermediate data in GPU shared memory (SRAM)
 * instead of writing S×S scores matrix to VRAM. Uses online softmax
 * to compute correct results tile-by-tile without materializing the
 * full attention matrix.
 *
 * Forward:  Q,K,V → O  (no S×S matrix ever touches VRAM)
 * Backward: recomputes attention tiles from Q,K,V,M,L → dQ,dK,dV
 *
 * Enhancements over basic implementation:
 *   1. Warp-level reductions (max/sum via __shfl_down_sync)
 *   2. Causal mask tile-skipping (skip ~50% of KV tiles)
 *   3. Vectorized float4 loads where aligned
 *   4. Separate warps for rows → full SM utilization
 * ================================================================ */

#define FA_BR 32   /* Query tile rows */
#define FA_BC 32   /* Key tile cols */

/*
 * Flash Attention Forward Kernel
 *
 * Each thread block handles FA_BR rows of output for one (batch, head).
 * Threads: 32 warps × 32 lanes = 1024 threads.
 *   - warp_id (0..31) → which Q row within the tile
 *   - lane_id (0..31) → parallel work within that row
 *
 * Shared memory layout:
 *   Q_s[FA_BR × dk]     — query tile (loaded once, pre-scaled)
 *   K_s[FA_BC × dk]     — key tile (reloaded each iteration)
 *   V_s[FA_BC × dk]     — value tile (reloaded each iteration)
 *   S_s[FA_BR × FA_BC]  — score tile (computed in SRAM, never written to VRAM)
 *   O_s[FA_BR × dk]     — output accumulator
 *   m_s[FA_BR]          — running row max
 *   l_s[FA_BR]          — running row sum-of-exp
 */
__global__ void flash_attention_forward_kernel(
    const float* __restrict__ Q,    /* (BH, S, dk) */
    const float* __restrict__ K,    /* (BH, S, dk) */
    const float* __restrict__ V,    /* (BH, S, dk) */
    float* __restrict__ O,          /* (BH, S, dk) */
    float* __restrict__ L_out,      /* (BH, S) — row sum-of-exp for backward */
    float* __restrict__ M_out,      /* (BH, S) — row max for backward */
    int S, int dk, float scale
) {
    int bh = blockIdx.x;       /* batch_idx * H + head_idx */
    int q_tile = blockIdx.y;   /* which tile of Q rows */
    int q_start = q_tile * FA_BR;
    if (q_start >= S) return;
    int q_len = min(FA_BR, S - q_start);

    int tid = threadIdx.x;
    int warp_id = tid / 32;    /* 0..31, maps to Q row within tile */
    int lane_id = tid % 32;    /* 0..31, parallel within row */

    /* Shared memory */
    extern __shared__ float smem[];
    float* Q_s = smem;                                    /* FA_BR × dk */
    float* K_s = Q_s + FA_BR * dk;                        /* FA_BC × dk */
    float* V_s = K_s + FA_BC * dk;                        /* FA_BC × dk */
    float* S_s = V_s + FA_BC * dk;                        /* FA_BR × FA_BC */
    float* O_s = S_s + FA_BR * FA_BC;                     /* FA_BR × dk */
    float* m_s = O_s + FA_BR * dk;                        /* FA_BR */
    float* l_s = m_s + FA_BR;                              /* FA_BR */

    /* ---- Load Q tile (once, pre-scaled) ---- */
    const float* Q_bh = Q + bh * S * dk;
    for (int i = tid; i < FA_BR * dk; i += blockDim.x) {
        int r = i / dk, d = i % dk;
        Q_s[i] = (r < q_len) ? Q_bh[(q_start + r) * dk + d] * scale : 0.0f;
    }
    /* Initialize output accumulator and statistics */
    for (int i = tid; i < FA_BR * dk; i += blockDim.x) {
        O_s[i] = 0.0f;
    }
    if (tid < FA_BR) {
        m_s[tid] = -INFINITY;
        l_s[tid] = 0.0f;
    }
    __syncthreads();

    /* ---- Pointers for this batch-head ---- */
    const float* K_bh = K + bh * S * dk;
    const float* V_bh = V + bh * S * dk;

    /* Causal optimization: only iterate over KV tiles up to the last
     * visible position (q_start + q_len - 1). Tiles beyond are fully masked. */
    int max_kv_end = q_start + q_len;  /* last visible KV position + 1 */
    int num_kv_tiles = (max_kv_end + FA_BC - 1) / FA_BC;

    /* ---- Main loop over KV tiles ---- */
    for (int kv_tile = 0; kv_tile < num_kv_tiles; kv_tile++) {
        int kv_start = kv_tile * FA_BC;
        int kv_len = min(FA_BC, S - kv_start);

        /* Load K and V tiles into shared memory */
        for (int i = tid; i < FA_BC * dk; i += blockDim.x) {
            int r = i / dk, d = i % dk;
            K_s[i] = (r < kv_len) ? K_bh[(kv_start + r) * dk + d] : 0.0f;
            V_s[i] = (r < kv_len) ? V_bh[(kv_start + r) * dk + d] : 0.0f;
        }
        __syncthreads();

        /* ---- Phase 1: Compute scores S[i][j] = Q_s[i] · K_s[j] ----
         * 1024 threads, FA_BR×FA_BC = 1024 scores → 1 score per thread */
        {
            int i = tid / FA_BC;  /* Q row (0..31) */
            int j = tid % FA_BC;  /* K col (0..31) */

            float score = 0.0f;
            if (i < q_len && j < kv_len) {
                /* Dot product over dk dimensions */
                for (int d = 0; d < dk; d++) {
                    score += Q_s[i * dk + d] * K_s[j * dk + d];
                }
                /* Causal mask: position i (global: q_start+i) can only see j <= q_start+i */
                if ((kv_start + j) > (q_start + i)) {
                    score = -INFINITY;
                }
            } else {
                score = -INFINITY;
            }
            S_s[i * FA_BC + j] = score;
        }
        __syncthreads();

        /* ---- Phase 2: Online softmax + output rescaling ----
         * Each warp (32 threads) handles one Q row.
         * Lane 0..31 map to FA_BC=32 KV positions. */
        if (warp_id < q_len) {
            int i = warp_id;
            float s_val = (lane_id < kv_len) ? S_s[i * FA_BC + lane_id] : -INFINITY;

            /* Warp-level max reduction */
            float tile_max = s_val;
            for (int offset = 16; offset > 0; offset >>= 1)
                tile_max = fmaxf(tile_max, __shfl_down_sync(0xffffffff, tile_max, offset));
            tile_max = __shfl_sync(0xffffffff, tile_max, 0);  /* broadcast */

            /* Online softmax: combine with previous tiles */
            float prev_max = m_s[i];
            float new_max = fmaxf(prev_max, tile_max);
            float correction = expf(prev_max - new_max);

            /* Compute exp(score - new_max) */
            float exp_s = (s_val > -INFINITY) ? expf(s_val - new_max) : 0.0f;

            /* Warp-level sum reduction */
            float tile_sum = exp_s;
            for (int offset = 16; offset > 0; offset >>= 1)
                tile_sum += __shfl_down_sync(0xffffffff, tile_sum, offset);
            tile_sum = __shfl_sync(0xffffffff, tile_sum, 0);

            /* Store exp_s for output accumulation */
            S_s[i * FA_BC + lane_id] = exp_s;

            /* Update running statistics */
            float new_l = l_s[i] * correction + tile_sum;

            /* Rescale existing output and update stats (all lanes cooperate) */
            for (int d = lane_id; d < dk; d += 32) {
                O_s[i * dk + d] *= correction;
            }

            if (lane_id == 0) {
                m_s[i] = new_max;
                l_s[i] = new_l;
            }
        }
        __syncthreads();

        /* ---- Phase 3: Accumulate output O_s[i][d] += exp_s[i][j] * V_s[j][d] ----
         * All 1024 threads participate. FA_BR × dk = 32×dk elements to update. */
        for (int idx = tid; idx < FA_BR * dk; idx += blockDim.x) {
            int i = idx / dk;
            int d = idx % dk;
            if (i < q_len) {
                float sum = 0.0f;
                for (int j = 0; j < kv_len; j++) {
                    sum += S_s[i * FA_BC + j] * V_s[j * dk + d];
                }
                O_s[idx] += sum;
            }
        }
        __syncthreads();
    }

    /* ---- Normalize output by l and write to global memory ---- */
    float* O_bh = O + bh * S * dk;
    float* L_bh = L_out + bh * S;
    float* M_bh = M_out + bh * S;

    for (int idx = tid; idx < FA_BR * dk; idx += blockDim.x) {
        int i = idx / dk;
        int d = idx % dk;
        if (i < q_len) {
            float inv_l = (l_s[i] > 0.0f) ? (1.0f / l_s[i]) : 0.0f;
            O_bh[(q_start + i) * dk + d] = O_s[idx] * inv_l;
        }
    }
    /* Store statistics for backward pass */
    if (tid < q_len) {
        L_bh[q_start + tid] = l_s[tid];
        M_bh[q_start + tid] = m_s[tid];
    }
}


/*
 * Flash Attention Backward Kernel
 *
 * Recomputes attention weights tile-by-tile from Q, K, V, M, L.
 * Never materializes the full S×S attention matrix — all in SRAM.
 *
 * Each thread block computes dQ for FA_BR rows (one Q tile).
 * dK and dV are accumulated with atomicAdd (low contention at S=256).
 *
 * Inputs:  Q, K, V, O, dO, M (row max), L (row sum-of-exp)
 * Outputs: dQ, dK, dV
 */
__global__ void flash_attention_backward_kernel(
    const float* __restrict__ Q,     /* (BH, S, dk) */
    const float* __restrict__ K,     /* (BH, S, dk) */
    const float* __restrict__ V,     /* (BH, S, dk) */
    const float* __restrict__ O,     /* (BH, S, dk) */
    const float* __restrict__ dO,    /* (BH, S, dk) */
    const float* __restrict__ L_in,  /* (BH, S) */
    const float* __restrict__ M_in,  /* (BH, S) */
    float* __restrict__ dQ,          /* (BH, S, dk) */
    float* __restrict__ dK,          /* (BH, S, dk) */
    float* __restrict__ dV,          /* (BH, S, dk) */
    int S, int dk, float scale
) {
    int bh = blockIdx.x;
    int q_tile = blockIdx.y;
    int q_start = q_tile * FA_BR;
    if (q_start >= S) return;
    int q_len = min(FA_BR, S - q_start);

    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    /* Shared memory */
    extern __shared__ float smem[];
    float* Q_s  = smem;                                    /* FA_BR × dk */
    float* K_s  = Q_s  + FA_BR * dk;                      /* FA_BC × dk */
    float* V_s  = K_s  + FA_BC * dk;                      /* FA_BC × dk */
    float* dO_s = V_s  + FA_BC * dk;                      /* FA_BR × dk */
    float* S_s  = dO_s + FA_BR * dk;                      /* FA_BR × FA_BC (recomputed P) */
    float* dS_s = S_s  + FA_BR * FA_BC;                   /* FA_BR × FA_BC */
    float* dQ_s = dS_s + FA_BR * FA_BC;                   /* FA_BR × dk (local dQ accum) */
    float* D_s  = dQ_s + FA_BR * dk;                      /* FA_BR — rowsum(dO * O) */

    /* Pointers for this batch-head */
    const float* Q_bh  = Q  + bh * S * dk;
    const float* K_bh  = K  + bh * S * dk;
    const float* V_bh  = V  + bh * S * dk;
    const float* O_bh  = O  + bh * S * dk;
    const float* dO_bh = dO + bh * S * dk;
    const float* L_bh  = L_in + bh * S;
    const float* M_bh  = M_in + bh * S;
    float* dQ_bh = dQ + bh * S * dk;
    float* dK_bh = dK + bh * S * dk;
    float* dV_bh = dV + bh * S * dk;

    /* Load Q tile (pre-scaled) and dO tile */
    for (int i = tid; i < FA_BR * dk; i += blockDim.x) {
        int r = i / dk, d = i % dk;
        Q_s[i]  = (r < q_len) ? Q_bh[(q_start + r) * dk + d] * scale : 0.0f;
        dO_s[i] = (r < q_len) ? dO_bh[(q_start + r) * dk + d] : 0.0f;
    }
    /* Initialize local dQ accumulator */
    for (int i = tid; i < FA_BR * dk; i += blockDim.x) {
        dQ_s[i] = 0.0f;
    }

    /* Compute D[i] = sum_d dO[i][d] * O[i][d]  (for softmax backward) */
    if (warp_id < q_len) {
        int i = warp_id;
        float d_val = 0.0f;
        for (int d = lane_id; d < dk; d += 32) {
            d_val += dO_bh[(q_start + i) * dk + d] * O_bh[(q_start + i) * dk + d];
        }
        /* Warp-level sum */
        for (int offset = 16; offset > 0; offset >>= 1)
            d_val += __shfl_down_sync(0xffffffff, d_val, offset);
        if (lane_id == 0) D_s[i] = d_val;
    }
    __syncthreads();

    /* Causal: only KV tiles up to q_start + q_len */
    int max_kv_end = q_start + q_len;
    int num_kv_tiles = (max_kv_end + FA_BC - 1) / FA_BC;

    for (int kv_tile = 0; kv_tile < num_kv_tiles; kv_tile++) {
        int kv_start = kv_tile * FA_BC;
        int kv_len = min(FA_BC, S - kv_start);

        /* Load K and V tiles */
        for (int i = tid; i < FA_BC * dk; i += blockDim.x) {
            int r = i / dk, d = i % dk;
            K_s[i] = (r < kv_len) ? K_bh[(kv_start + r) * dk + d] : 0.0f;
            V_s[i] = (r < kv_len) ? V_bh[(kv_start + r) * dk + d] : 0.0f;
        }
        __syncthreads();

        /* Recompute attention weights P[i][j] = exp(Q[i]·K[j]*scale - M[i]) / L[i] */
        {
            int i = tid / FA_BC;
            int j = tid % FA_BC;
            float p = 0.0f;
            if (i < q_len && j < kv_len) {
                float score = 0.0f;
                for (int d = 0; d < dk; d++) {
                    score += Q_s[i * dk + d] * K_s[j * dk + d];
                }
                /* Causal mask */
                if ((kv_start + j) <= (q_start + i)) {
                    float m_i = M_bh[q_start + i];
                    float l_i = L_bh[q_start + i];
                    p = expf(score - m_i) / l_i;
                }
            }
            S_s[i * FA_BC + j] = p;  /* S_s now holds P (attention weights) */
        }
        __syncthreads();

        /* dV += P^T @ dO : for each (j, d), dV[j][d] += sum_i P[i][j] * dO[i][d] */
        for (int idx = tid; idx < FA_BC * dk; idx += blockDim.x) {
            int j = idx / dk;
            int d = idx % dk;
            if (j < kv_len) {
                float sum = 0.0f;
                for (int i = 0; i < q_len; i++) {
                    sum += S_s[i * FA_BC + j] * dO_s[i * dk + d];
                }
                atomicAdd(&dV_bh[(kv_start + j) * dk + d], sum);
            }
        }

        /* dP[i][j] = sum_d dO[i][d] * V[j][d] */
        {
            int i = tid / FA_BC;
            int j = tid % FA_BC;
            float dp = 0.0f;
            if (i < q_len && j < kv_len) {
                for (int d = 0; d < dk; d++) {
                    dp += dO_s[i * dk + d] * V_s[j * dk + d];
                }
            }
            /* dS = P * (dP - D)  (softmax backward) */
            float ds = 0.0f;
            if (i < q_len && j < kv_len) {
                ds = S_s[i * FA_BC + j] * (dp - D_s[i]);
            }
            dS_s[i * FA_BC + j] = ds;
        }
        __syncthreads();

        /* dQ[i][d] += sum_j dS[i][j] * K[j][d] * scale */
        for (int idx = tid; idx < FA_BR * dk; idx += blockDim.x) {
            int i = idx / dk;
            int d = idx % dk;
            if (i < q_len) {
                float sum = 0.0f;
                for (int j = 0; j < kv_len; j++) {
                    sum += dS_s[i * FA_BC + j] * K_s[j * dk + d];
                }
                dQ_s[idx] += sum;  /* accumulate locally, scale at end */
            }
        }

        /* dK[j][d] += sum_i dS[i][j] * Q[i][d]  (Q_s is pre-scaled) */
        for (int idx = tid; idx < FA_BC * dk; idx += blockDim.x) {
            int j = idx / dk;
            int d = idx % dk;
            if (j < kv_len) {
                float sum = 0.0f;
                for (int i = 0; i < q_len; i++) {
                    sum += dS_s[i * FA_BC + j] * Q_s[i * dk + d];
                }
                atomicAdd(&dK_bh[(kv_start + j) * dk + d], sum);
            }
        }
        __syncthreads();
    }

    /* Write local dQ accumulator to global dQ.
     * dQ needs explicit scale factor: ∂score/∂Q = scale × K, but kernel
     * accumulates dS @ K (without scale). Multiply here. */
    for (int idx = tid; idx < FA_BR * dk; idx += blockDim.x) {
        int i = idx / dk;
        int d = idx % dk;
        if (i < q_len) {
            dQ_bh[(q_start + i) * dk + d] = dQ_s[idx] * scale;
        }
    }
}


/* C wrapper functions for flash attention */

void cuda_flash_attention_forward_dev(
    const float* d_Q, const float* d_K, const float* d_V,
    float* d_O, float* d_L, float* d_M,
    int BH, int S, int dk, float scale
) {
    int q_tiles = (S + FA_BR - 1) / FA_BR;
    dim3 grid(BH, q_tiles);
    int threads = 1024;  /* 32 warps × 32 lanes */
    /* Shared memory: Q(BR×dk) + K(BC×dk) + V(BC×dk) + S(BR×BC) + O(BR×dk) + m(BR) + l(BR) */
    int smem_bytes = (FA_BR * dk + FA_BC * dk + FA_BC * dk + FA_BR * FA_BC
                      + FA_BR * dk + FA_BR + FA_BR) * sizeof(float);
    flash_attention_forward_kernel<<<grid, threads, smem_bytes, _stream>>>(
        d_Q, d_K, d_V, d_O, d_L, d_M, S, dk, scale);
    CUDA_CHECK(cudaPeekAtLastError());
}

void cuda_flash_attention_backward_dev(
    const float* d_Q, const float* d_K, const float* d_V,
    const float* d_O, const float* d_dO,
    const float* d_L, const float* d_M,
    float* d_dQ, float* d_dK, float* d_dV,
    int BH, int S, int dk, float scale
) {
    int q_tiles = (S + FA_BR - 1) / FA_BR;
    dim3 grid(BH, q_tiles);
    int threads = 1024;
    /* Shared memory: Q(BR×dk) + K(BC×dk) + V(BC×dk) + dO(BR×dk) + S(BR×BC) + dS(BR×BC) + dQ(BR×dk) + D(BR) */
    int smem_bytes = (FA_BR * dk + FA_BC * dk + FA_BC * dk + FA_BR * dk
                      + FA_BR * FA_BC + FA_BR * FA_BC + FA_BR * dk + FA_BR) * sizeof(float);
    /* Request extended shared memory (backward needs ~49KB, exceeds default 48KB) */
    cudaFuncSetAttribute(flash_attention_backward_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    flash_attention_backward_kernel<<<grid, threads, smem_bytes, _stream>>>(
        d_Q, d_K, d_V, d_O, d_dO, d_L, d_M, d_dQ, d_dK, d_dV, S, dk, scale);
    CUDA_CHECK(cudaPeekAtLastError());
}

/* ================================================================
 * WMMA Flash Attention Forward — Tensor Cores + SRAM Resident
 *
 * Uses nvcuda::wmma 16×16×16 tensor core intrinsics for Q@K^T and P@V.
 * All intermediate data stays in SRAM — no S×S matrix ever touches VRAM.
 * Online softmax with causal mask, same algorithm as flash attention.
 *
 * Tile sizes: WMMA_BR=64 (Q rows), WMMA_BC=64 (KV cols), dk=64
 * Grid: (BH, ceil(S / WMMA_BR))
 * Block: 512 threads = 16 warps
 *
 * SRAM layout (~65 KB):
 *   Q_s:  half[64×64]  =  8 KB  (query tile, pre-scaled, loaded once)
 *   K_s:  half[64×64]  =  8 KB  (key tile, reloaded each iter)
 *   V_s:  half[64×64]  =  8 KB  (value tile, reloaded each iter)
 *   S_s:  float[64×64] = 16 KB  (score tile, SRAM-only)
 *   O_s:  float[64×64] = 16 KB  (output accumulator)
 *   m_s:  float[64]    = 256 B  (running row max)
 *   l_s:  float[64]    = 256 B  (running row sum-of-exp)
 *   P_s:  half[64×64]  =  8 KB  (softmax output, FP16 for P@V WMMA)
 *
 * Each warp maps to one 16×16 output tile for both Q@K^T and P@V.
 * For softmax: each warp handles 4 rows (32 threads × 2 cols = 64 cols).
 * ================================================================ */

#define WMMA_BR 64
#define WMMA_BC 64

using namespace nvcuda;

__global__ void wmma_flash_attention_fwd_kernel(
    const float* __restrict__ Q,    /* (BH, S, dk) */
    const float* __restrict__ K,    /* (BH, S, dk) */
    const float* __restrict__ V,    /* (BH, S, dk) */
    float* __restrict__ O,          /* (BH, S, dk) */
    float* __restrict__ L_out,      /* (BH, S) — row sum-of-exp for backward */
    float* __restrict__ M_out,      /* (BH, S) — row max for backward */
    const int* __restrict__ doc_ids, /* (B*S,) or NULL — document IDs for packed masking */
    int S, int dk, float scale, int n_heads
) {
    /* dk must be 64 for this kernel (4 WMMA tiles of 16) */
    int bh = blockIdx.x;
    int q_tile = blockIdx.y;
    int q_start = q_tile * WMMA_BR;
    if (q_start >= S) return;
    int q_len = min(WMMA_BR, S - q_start);

    int tid = threadIdx.x;          /* 0..511 */
    int warp_id = tid / 32;         /* 0..15 */
    int lane_id = tid % 32;         /* 0..31 */

    /* ---- Shared memory layout ---- */
    extern __shared__ char smem_raw[];
    half*  Q_s = (half*)smem_raw;                                     /* 64×64 halfs = 8 KB */
    half*  K_s = Q_s + WMMA_BR * dk;                                  /* 8 KB */
    half*  V_s = K_s + WMMA_BC * dk;                                  /* 8 KB */
    float* S_s = (float*)(V_s + WMMA_BC * dk);                        /* 64×64 floats = 16 KB */
    float* O_s = S_s + WMMA_BR * WMMA_BC;                             /* 64×64 floats = 16 KB */
    float* m_s = O_s + WMMA_BR * dk;                                  /* 64 floats */
    float* l_s = m_s + WMMA_BR;                                       /* 64 floats */
    half*  P_s = (half*)(l_s + WMMA_BR);                               /* 64×64 halfs = 8 KB */

    /* ---- Global pointers for this batch-head ---- */
    const float* Q_bh = Q + bh * S * dk;
    const float* K_bh = K + bh * S * dk;
    const float* V_bh = V + bh * S * dk;

    /* ---- Load Q tile (FP32→FP16, pre-scaled) ---- */
    for (int i = tid; i < WMMA_BR * dk; i += 512) {
        int r = i / dk, d = i % dk;
        float val = (r < q_len) ? Q_bh[(q_start + r) * dk + d] * scale : 0.0f;
        Q_s[i] = __float2half(val);
    }

    /* ---- Initialize output accumulator and statistics ---- */
    for (int i = tid; i < WMMA_BR * dk; i += 512) {
        O_s[i] = 0.0f;
    }
    if (tid < WMMA_BR) {
        m_s[tid] = -INFINITY;
        l_s[tid] = 0.0f;
    }
    __syncthreads();

    /* Causal: only iterate KV tiles up to the last visible position */
    int max_kv_end = q_start + q_len;
    int num_kv_tiles = (max_kv_end + WMMA_BC - 1) / WMMA_BC;

    /* WMMA tile mapping: 16 warps → 4×4 grid of 16×16 output tiles */
    int warp_ti = warp_id / 4;    /* Q row block 0..3 */
    int warp_tj = warp_id % 4;    /* KV col block 0..3 */

    /* ======== Main loop over KV tiles ======== */
    for (int kv_tile = 0; kv_tile < num_kv_tiles; kv_tile++) {
        int kv_start = kv_tile * WMMA_BC;
        int kv_len = min(WMMA_BC, S - kv_start);

        /* ---- Load K and V tiles (FP32 → FP16) ---- */
        for (int i = tid; i < WMMA_BC * dk; i += 512) {
            int r = i / dk, d = i % dk;
            float k_val = (r < kv_len) ? K_bh[(kv_start + r) * dk + d] : 0.0f;
            float v_val = (r < kv_len) ? V_bh[(kv_start + r) * dk + d] : 0.0f;
            K_s[i] = __float2half(k_val);
            V_s[i] = __float2half(v_val);
        }
        __syncthreads();

        /* ======== Phase 1: S = Q @ K^T via WMMA tensor cores ========
         * Each warp computes one 16×16 tile of S[64,64].
         * S[ti,tj] = sum_tk Q[ti,tk] × K[tj,tk]^T
         * K stored row-major [BC,dk] → load with col_major gives K^T. */
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            wmma::fill_fragment(c_frag, 0.0f);

            #pragma unroll
            for (int tk = 0; tk < 4; tk++) {  /* dk/16 = 4 */
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;

                /* Q tile: rows [warp_ti*16..(warp_ti+1)*16], cols [tk*16..(tk+1)*16] */
                wmma::load_matrix_sync(a_frag, Q_s + warp_ti * 16 * dk + tk * 16, dk);
                /* K tile: rows [warp_tj*16..(warp_tj+1)*16], cols [tk*16..(tk+1)*16]
                 * col_major load → transposes to K^T */
                wmma::load_matrix_sync(b_frag, K_s + warp_tj * 16 * dk + tk * 16, dk);

                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }

            /* Store S tile to shared memory */
            wmma::store_matrix_sync(S_s + warp_ti * 16 * WMMA_BC + warp_tj * 16,
                                     c_frag, WMMA_BC, wmma::mem_row_major);
        }
        __syncthreads();

        /* ======== Phase 2: Causal mask + online softmax ========
         * Each warp handles 4 rows. 32 lanes × 2 = 64 columns per row. */
        {
            for (int local_r = 0; local_r < 4; local_r++) {
                int row = warp_id * 4 + local_r;
                if (row >= q_len) continue;

                int global_q_pos = q_start + row;

                /* Load 2 scores per lane */
                int col0 = lane_id * 2;
                int col1 = lane_id * 2 + 1;
                float s0 = S_s[row * WMMA_BC + col0];
                float s1 = S_s[row * WMMA_BC + col1];

                /* Causal mask: position can only see kv_pos <= global_q_pos */
                int kv_pos0 = kv_start + col0;
                int kv_pos1 = kv_start + col1;
                if (kv_pos0 > global_q_pos || col0 >= kv_len) s0 = -INFINITY;
                if (kv_pos1 > global_q_pos || col1 >= kv_len) s1 = -INFINITY;

                /* Document boundary mask: block cross-document attention */
                if (doc_ids) {
                    int b_idx = bh / n_heads;
                    int q_doc = doc_ids[b_idx * S + global_q_pos];
                    if (s0 > -INFINITY && doc_ids[b_idx * S + kv_pos0] != q_doc) s0 = -INFINITY;
                    if (s1 > -INFINITY && doc_ids[b_idx * S + kv_pos1] != q_doc) s1 = -INFINITY;
                }

                /* Warp-level max reduction */
                float local_max = fmaxf(s0, s1);
                float tile_max = local_max;
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1)
                    tile_max = fmaxf(tile_max, __shfl_down_sync(0xffffffff, tile_max, offset));
                tile_max = __shfl_sync(0xffffffff, tile_max, 0);

                /* Online softmax: combine with previous tiles */
                float prev_max = m_s[row];
                float new_max = fmaxf(prev_max, tile_max);
                /* Fully masked so far (packed doc starting in a later tile):
                 * new_max == -inf and exp(-inf - -inf) would be NaN. Keep O/l at 0. */
                float correction = (new_max == -INFINITY) ? 1.0f : __expf(prev_max - new_max);

                /* Compute exp(score - new_max) */
                float exp0 = (s0 > -INFINITY) ? __expf(s0 - new_max) : 0.0f;
                float exp1 = (s1 > -INFINITY) ? __expf(s1 - new_max) : 0.0f;

                /* Warp-level sum reduction */
                float tile_sum = exp0 + exp1;
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1)
                    tile_sum += __shfl_down_sync(0xffffffff, tile_sum, offset);
                tile_sum = __shfl_sync(0xffffffff, tile_sum, 0);

                /* Store P values as FP16 for P@V WMMA */
                P_s[row * WMMA_BC + col0] = __float2half(exp0);
                P_s[row * WMMA_BC + col1] = __float2half(exp1);

                /* Rescale existing O_s row by correction factor */
                for (int d = lane_id; d < dk; d += 32) {
                    O_s[row * dk + d] *= correction;
                }

                /* Update running statistics */
                if (lane_id == 0) {
                    m_s[row] = new_max;
                    l_s[row] = l_s[row] * correction + tile_sum;
                }
            }
        }
        __syncthreads();

        /* ======== Phase 3: O += P @ V via WMMA tensor cores ========
         * Each warp computes one 16×16 tile.
         * Load existing O_s into accumulator → accumulate P@V → store back. */
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
            /* Load current O_s tile (already rescaled) */
            wmma::load_matrix_sync(c_frag,
                                    O_s + warp_ti * 16 * dk + warp_tj * 16,
                                    dk, wmma::mem_row_major);

            #pragma unroll
            for (int tk = 0; tk < 4; tk++) {  /* WMMA_BC/16 = 4 */
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;

                /* P tile: rows [warp_ti*16..], cols [tk*16..] */
                wmma::load_matrix_sync(a_frag, P_s + warp_ti * 16 * WMMA_BC + tk * 16, WMMA_BC);
                /* V tile: rows [tk*16..], cols [warp_tj*16..] */
                wmma::load_matrix_sync(b_frag, V_s + tk * 16 * dk + warp_tj * 16, dk);

                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }

            /* Store accumulated O tile back */
            wmma::store_matrix_sync(O_s + warp_ti * 16 * dk + warp_tj * 16,
                                     c_frag, dk, wmma::mem_row_major);
        }
        __syncthreads();
    }

    /* ======== Finalize: normalize by 1/l and write to VRAM ======== */
    float* O_bh = O + bh * S * dk;
    float* L_bh = L_out + bh * S;
    float* M_bh = M_out + bh * S;

    for (int i = tid; i < WMMA_BR * dk; i += 512) {
        int r = i / dk, d = i % dk;
        if (r < q_len) {
            float inv_l = (l_s[r] > 0.0f) ? (1.0f / l_s[r]) : 0.0f;
            O_bh[(q_start + r) * dk + d] = O_s[i] * inv_l;
        }
    }
    if (tid < q_len) {
        L_bh[q_start + tid] = l_s[tid];
        M_bh[q_start + tid] = m_s[tid];
    }
}


/* C wrapper for WMMA flash attention forward */
void cuda_wmma_flash_attention_forward_dev(
    const float* d_Q, const float* d_K, const float* d_V,
    float* d_O, float* d_L, float* d_M,
    const int* d_doc_ids,
    int BH, int S, int dk, float scale, int n_heads
) {
    int q_tiles = (S + WMMA_BR - 1) / WMMA_BR;
    dim3 grid(BH, q_tiles);
    int threads = 512;  /* 16 warps × 32 lanes */

    /* SRAM: Q(BR×dk half) + K(BC×dk half) + V(BC×dk half) + S(BR×BC float)
     *       + O(BR×dk float) + m(BR float) + l(BR float) + P(BR×BC half) */
    int smem_bytes = (WMMA_BR * dk + WMMA_BC * dk + WMMA_BC * dk) * sizeof(half)  /* Q,K,V */
                   + (WMMA_BR * WMMA_BC + WMMA_BR * dk) * sizeof(float)            /* S,O */
                   + (WMMA_BR + WMMA_BR) * sizeof(float)                           /* m,l */
                   + (WMMA_BR * WMMA_BC) * sizeof(half);                           /* P */

    /* Request extended shared memory (>48KB default) */
    cudaFuncSetAttribute(wmma_flash_attention_fwd_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);

    wmma_flash_attention_fwd_kernel<<<grid, threads, smem_bytes, _stream>>>(
        d_Q, d_K, d_V, d_O, d_L, d_M, d_doc_ids, S, dk, scale, n_heads);
    CUDA_CHECK(cudaPeekAtLastError());
}


/* ================================================================
 * WMMA Flash Attention Backward — Tensor Cores + SRAM Resident
 *
 * Recomputes attention weights tile-by-tile in SRAM using WMMA.
 * 5 matmuls use tensor cores: recompute S, dV, dP, dQ, dK.
 *
 * Grid: (BH, ceil(S / WMMA_BR))
 * Block: 512 threads = 16 warps
 *
 * SRAM layout (~73 KB):
 *   Q_s:     half[64×64]  =  8 KB  (pre-scaled, loaded once)
 *   K_s:     half[64×64]  =  8 KB  (per KV tile)
 *   V_s:     half[64×64]  =  8 KB  (per KV tile)
 *   dO_s:    half[64×64]  =  8 KB  (loaded once)
 *   S_s:     float[64×64] = 16 KB  (scores → P → dP → temp for atomicAdd)
 *   Ph_dSh:  half[64×64]  =  8 KB  (FP16 P, then overwritten with FP16 dS)
 *   dQ_s:    float[64×64] = 16 KB  (local dQ accumulator)
 *   D_s:     float[64]    = 256 B  (D[i] = dot(dO[i], O[i]))
 *   m_s:     float[64]    = 256 B  (saved row max from forward)
 *   l_s:     float[64]    = 256 B  (saved row sum-of-exp from forward)
 * ================================================================ */

__global__ void wmma_flash_attention_bwd_kernel(
    const float* __restrict__ Q,     /* (BH, S, dk) */
    const float* __restrict__ K,     /* (BH, S, dk) */
    const float* __restrict__ V,     /* (BH, S, dk) */
    const float* __restrict__ O,     /* (BH, S, dk) */
    const float* __restrict__ dO,    /* (BH, S, dk) */
    const float* __restrict__ L_in,  /* (BH, S) */
    const float* __restrict__ M_in,  /* (BH, S) */
    float* __restrict__ dQ,          /* (BH, S, dk) */
    float* __restrict__ dK,          /* (BH, S, dk) */
    float* __restrict__ dV,          /* (BH, S, dk) */
    const int* __restrict__ doc_ids, /* (B*S,) or NULL — document IDs for packed masking */
    int S, int dk, float scale, int n_heads
) {
    int bh = blockIdx.x;
    int q_tile = blockIdx.y;
    int q_start = q_tile * WMMA_BR;
    if (q_start >= S) return;
    int q_len = min(WMMA_BR, S - q_start);

    int tid = threadIdx.x;          /* 0..511 */
    int warp_id = tid / 32;         /* 0..15 */
    int lane_id = tid % 32;

    /* ---- Shared memory ---- */
    extern __shared__ char smem_bwd[];
    half*  Q_s    = (half*)smem_bwd;                                    /*  8 KB */
    half*  K_s    = Q_s    + WMMA_BR * dk;                              /*  8 KB */
    half*  V_s    = K_s    + WMMA_BC * dk;                              /*  8 KB */
    half*  dO_s   = V_s    + WMMA_BC * dk;                              /*  8 KB */
    float* S_s    = (float*)(dO_s + WMMA_BR * dk);                      /* 16 KB */
    half*  Ph_dSh = (half*)(S_s + WMMA_BR * WMMA_BC);                   /*  8 KB */
    float* dQ_s   = (float*)(Ph_dSh + WMMA_BR * WMMA_BC);               /* 16 KB */
    float* D_s    = dQ_s + WMMA_BR * dk;                                /* 256 B */
    float* m_s    = D_s + WMMA_BR;                                      /* 256 B */
    float* l_s    = m_s + WMMA_BR;                                      /* 256 B */

    /* ---- Global pointers ---- */
    const float* Q_bh  = Q  + bh * S * dk;
    const float* K_bh  = K  + bh * S * dk;
    const float* V_bh  = V  + bh * S * dk;
    const float* O_bh  = O  + bh * S * dk;
    const float* dO_bh = dO + bh * S * dk;
    float* dQ_bh = dQ + bh * S * dk;
    float* dK_bh = dK + bh * S * dk;
    float* dV_bh = dV + bh * S * dk;

    /* ---- Per-block power-of-two scale for dO (FP16 underflow fix) ----
     * dO carries the loss's 1/N, so unscaled it is subnormal in FP16 and dS
     * (FP16) is quantised with a systematic bias. Scale dO (and D) by
     * s = 2^-e so that max|dO| over this Q tile lands in [0.5, 1); dS, dQ,
     * dK, dV then carry the factor s and are unscaled by inv_s (exact in
     * FP32) where they leave the block. Non-finite dO -> s = 1.
     * D_s[0..15] is scratch here: D itself is written only after the
     * __syncthreads() that follows the last read below. */
    float do_s, do_inv_s;
    {
        float mx = 0.0f;
        for (int i = tid; i < WMMA_BR * dk; i += 512) {
            int r = i / dk, d = i % dk;
            if (r < q_len) {
                float a = fabsf(dO_bh[(q_start + r) * dk + d]);
                if (!(a <= 3.402823466e+38f)) a = INFINITY;   /* NaN/Inf -> Inf */
                mx = fmaxf(mx, a);
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1)
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, offset));
        if (lane_id == 0) D_s[warp_id] = mx;
        __syncthreads();
        float maxabs = 0.0f;
        for (int w = 0; w < 16; w++) maxabs = fmaxf(maxabs, D_s[w]);
        __syncthreads();
        int e = 0;
        do_s = 1.0f; do_inv_s = 1.0f;
        if (maxabs > 0.0f && isfinite(maxabs)) {
            frexpf(maxabs, &e);
            e = max(-100, min(100, e));
            do_s = ldexpf(1.0f, -e);
            do_inv_s = 1.0f / do_s;
        }
    }

    /* ---- Load Q tile (FP32→FP16, pre-scaled) and dO tile (scaled by do_s) ---- */
    for (int i = tid; i < WMMA_BR * dk; i += 512) {
        int r = i / dk, d = i % dk;
        float q_val = (r < q_len) ? Q_bh[(q_start + r) * dk + d] * scale : 0.0f;
        float do_val = (r < q_len) ? dO_bh[(q_start + r) * dk + d] : 0.0f;
        Q_s[i]  = __float2half(q_val);
        dO_s[i] = __float2half(do_val * do_s);
    }

    /* Initialize dQ accumulator to zero */
    for (int i = tid; i < WMMA_BR * dk; i += 512) {
        dQ_s[i] = 0.0f;
    }

    /* Load saved M, L from forward pass */
    if (tid < WMMA_BR && tid < q_len) {
        m_s[tid] = M_in[bh * S + q_start + tid];
        l_s[tid] = L_in[bh * S + q_start + tid];
    }

    /* Compute D[i] = sum_d dO[i][d] * O[i][d] (for softmax backward) */
    for (int local_r = 0; local_r < 4; local_r++) {
        int row = warp_id * 4 + local_r;
        if (row < q_len) {
            float d_val = 0.0f;
            for (int d = lane_id; d < dk; d += 32) {
                d_val += dO_bh[(q_start + row) * dk + d] * O_bh[(q_start + row) * dk + d];
            }
            for (int offset = 16; offset > 0; offset >>= 1)
                d_val += __shfl_down_sync(0xffffffff, d_val, offset);
            if (lane_id == 0) D_s[row] = d_val * do_s;
        }
    }
    __syncthreads();

    /* WMMA tile mapping: 16 warps → 4×4 grid */
    int warp_ti = warp_id / 4;
    int warp_tj = warp_id % 4;

    /* Causal: only KV tiles up to q_start + q_len */
    int max_kv_end = q_start + q_len;
    int num_kv_tiles = (max_kv_end + WMMA_BC - 1) / WMMA_BC;

    /* ======== Main loop over KV tiles ======== */
    for (int kv_tile = 0; kv_tile < num_kv_tiles; kv_tile++) {
        int kv_start = kv_tile * WMMA_BC;
        int kv_len = min(WMMA_BC, S - kv_start);

        /* Load K and V tiles (FP32 → FP16) */
        for (int i = tid; i < WMMA_BC * dk; i += 512) {
            int r = i / dk, d = i % dk;
            K_s[i] = __float2half((r < kv_len) ? K_bh[(kv_start + r) * dk + d] : 0.0f);
            V_s[i] = __float2half((r < kv_len) ? V_bh[(kv_start + r) * dk + d] : 0.0f);
        }
        __syncthreads();

        /* ==== Phase 1: Recompute S = Q @ K^T via WMMA → S_s ==== */
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
            wmma::fill_fragment(c, 0.0f);
            #pragma unroll
            for (int tk = 0; tk < 4; tk++) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
                wmma::load_matrix_sync(a, Q_s + warp_ti * 16 * dk + tk * 16, dk);
                wmma::load_matrix_sync(b, K_s + warp_tj * 16 * dk + tk * 16, dk);
                wmma::mma_sync(c, a, b, c);
            }
            wmma::store_matrix_sync(S_s + warp_ti * 16 * WMMA_BC + warp_tj * 16,
                                     c, WMMA_BC, wmma::mem_row_major);
        }
        __syncthreads();

        /* ==== Phase 2: Recompute P = exp(S - M) / L, store FP16 in Ph_dSh ==== */
        for (int local_r = 0; local_r < 4; local_r++) {
            int row = warp_id * 4 + local_r;
            if (row >= q_len) {
                /* Partial last Q tile: zero the padded rows so the P^T@dO and
                 * dS^T@Q WMMAs never read stale (possibly Inf/NaN) smem. Phase 5
                 * skips these rows, so they stay 0 as dS too. */
                Ph_dSh[row * WMMA_BC + lane_id * 2]     = __float2half(0.0f);
                Ph_dSh[row * WMMA_BC + lane_id * 2 + 1] = __float2half(0.0f);
                continue;
            }
            int global_q = q_start + row;
            float mi = m_s[row];
            float inv_l = (l_s[row] > 0.0f) ? (1.0f / l_s[row]) : 0.0f;

            int col0 = lane_id * 2;
            int col1 = lane_id * 2 + 1;
            float s0 = S_s[row * WMMA_BC + col0];
            float s1 = S_s[row * WMMA_BC + col1];

            float p0 = 0.0f, p1 = 0.0f;
            int kv_pos0 = kv_start + col0;
            int kv_pos1 = kv_start + col1;
            int causal0 = (col0 < kv_len && kv_pos0 <= global_q);
            int causal1 = (col1 < kv_len && kv_pos1 <= global_q);
            /* Document boundary mask */
            if (doc_ids) {
                int b_idx = bh / n_heads;
                int q_doc = doc_ids[b_idx * S + global_q];
                if (causal0 && doc_ids[b_idx * S + kv_pos0] != q_doc) causal0 = 0;
                if (causal1 && doc_ids[b_idx * S + kv_pos1] != q_doc) causal1 = 0;
            }
            if (causal0) p0 = __expf(s0 - mi) * inv_l;
            if (causal1) p1 = __expf(s1 - mi) * inv_l;

            Ph_dSh[row * WMMA_BC + col0] = __float2half(p0);
            Ph_dSh[row * WMMA_BC + col1] = __float2half(p1);
        }
        __syncthreads();

        /* ==== Phase 3: dV += P^T @ dO via WMMA → S_s (temp), atomicAdd to global ====
         * Output: [WMMA_BC, dk]. P^T loaded via col_major on Ph_dSh. */
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
            wmma::fill_fragment(c, 0.0f);
            #pragma unroll
            for (int tk = 0; tk < 4; tk++) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
                /* P^T: col_major load of P gives transpose */
                wmma::load_matrix_sync(a, Ph_dSh + tk * 16 * WMMA_BC + warp_ti * 16, WMMA_BC);
                wmma::load_matrix_sync(b, dO_s + tk * 16 * dk + warp_tj * 16, dk);
                wmma::mma_sync(c, a, b, c);
            }
            wmma::store_matrix_sync(S_s + warp_ti * 16 * dk + warp_tj * 16,
                                     c, dk, wmma::mem_row_major);
        }
        __syncthreads();

        /* atomicAdd dV contribution to global */
        for (int i = tid; i < WMMA_BC * dk; i += 512) {
            int r = i / dk, d = i % dk;
            if (r < kv_len)
                atomicAdd(&dV_bh[(kv_start + r) * dk + d], S_s[i] * do_inv_s);
        }
        __syncthreads();

        /* ==== Phase 4: dP = dO @ V^T via WMMA → S_s ==== */
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
            wmma::fill_fragment(c, 0.0f);
            #pragma unroll
            for (int tk = 0; tk < 4; tk++) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
                wmma::load_matrix_sync(a, dO_s + warp_ti * 16 * dk + tk * 16, dk);
                /* V^T: col_major load of V gives transpose */
                wmma::load_matrix_sync(b, V_s + warp_tj * 16 * dk + tk * 16, dk);
                wmma::mma_sync(c, a, b, c);
            }
            wmma::store_matrix_sync(S_s + warp_ti * 16 * WMMA_BC + warp_tj * 16,
                                     c, WMMA_BC, wmma::mem_row_major);
        }
        __syncthreads();

        /* ==== Phase 5: dS = P * (dP - D) → overwrite Ph_dSh with FP16 dS ====
         * Reads Ph_dSh (FP16 P) and S_s (FP32 dP). */
        for (int local_r = 0; local_r < 4; local_r++) {
            int row = warp_id * 4 + local_r;
            if (row >= q_len) continue;
            float d_val = D_s[row];
            int col0 = lane_id * 2;
            int col1 = lane_id * 2 + 1;

            float p0 = __half2float(Ph_dSh[row * WMMA_BC + col0]);
            float p1 = __half2float(Ph_dSh[row * WMMA_BC + col1]);
            float dp0 = S_s[row * WMMA_BC + col0];
            float dp1 = S_s[row * WMMA_BC + col1];

            Ph_dSh[row * WMMA_BC + col0] = __float2half(p0 * (dp0 - d_val));
            Ph_dSh[row * WMMA_BC + col1] = __float2half(p1 * (dp1 - d_val));
        }
        __syncthreads();
        /* Ph_dSh now holds dS as FP16 */

        /* ==== Phase 6: dQ += dS @ K via WMMA → accumulate into dQ_s ==== */
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
            wmma::load_matrix_sync(c, dQ_s + warp_ti * 16 * dk + warp_tj * 16,
                                    dk, wmma::mem_row_major);
            #pragma unroll
            for (int tk = 0; tk < 4; tk++) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
                wmma::load_matrix_sync(a, Ph_dSh + warp_ti * 16 * WMMA_BC + tk * 16, WMMA_BC);
                wmma::load_matrix_sync(b, K_s + tk * 16 * dk + warp_tj * 16, dk);
                wmma::mma_sync(c, a, b, c);
            }
            wmma::store_matrix_sync(dQ_s + warp_ti * 16 * dk + warp_tj * 16,
                                     c, dk, wmma::mem_row_major);
        }
        __syncthreads();

        /* ==== Phase 7: dK += dS^T @ Q via WMMA → S_s (temp), atomicAdd to global ====
         * dS^T loaded via col_major on Ph_dSh. Q_s is pre-scaled → scale built in. */
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
            wmma::fill_fragment(c, 0.0f);
            #pragma unroll
            for (int tk = 0; tk < 4; tk++) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
                /* dS^T: col_major load of dS gives transpose */
                wmma::load_matrix_sync(a, Ph_dSh + tk * 16 * WMMA_BC + warp_ti * 16, WMMA_BC);
                wmma::load_matrix_sync(b, Q_s + tk * 16 * dk + warp_tj * 16, dk);
                wmma::mma_sync(c, a, b, c);
            }
            wmma::store_matrix_sync(S_s + warp_ti * 16 * dk + warp_tj * 16,
                                     c, dk, wmma::mem_row_major);
        }
        __syncthreads();

        /* atomicAdd dK contribution to global */
        for (int i = tid; i < WMMA_BC * dk; i += 512) {
            int r = i / dk, d = i % dk;
            if (r < kv_len)
                atomicAdd(&dK_bh[(kv_start + r) * dk + d], S_s[i] * do_inv_s);
        }
        __syncthreads();
    }

    /* ---- Write dQ to global: dQ = dQ_s * scale ---- */
    for (int i = tid; i < WMMA_BR * dk; i += 512) {
        int r = i / dk, d = i % dk;
        if (r < q_len) {
            dQ_bh[(q_start + r) * dk + d] = dQ_s[i] * (scale * do_inv_s);
        }
    }
}


/* C wrapper for WMMA flash attention backward */
void cuda_wmma_flash_attention_backward_dev(
    const float* d_Q, const float* d_K, const float* d_V,
    const float* d_O, const float* d_dO,
    const float* d_L, const float* d_M,
    float* d_dQ, float* d_dK, float* d_dV,
    const int* d_doc_ids,
    int BH, int S, int dk, float scale, int n_heads
) {
    int q_tiles = (S + WMMA_BR - 1) / WMMA_BR;
    dim3 grid(BH, q_tiles);
    int threads = 512;

    /* SRAM: Q(h) + K(h) + V(h) + dO(h) + S(f) + Ph(h) + dQ(f) + D(f) + m(f) + l(f) */
    int smem_bytes = (WMMA_BR * dk + WMMA_BC * dk + WMMA_BC * dk + WMMA_BR * dk) * sizeof(half)
                   + (WMMA_BR * WMMA_BC) * sizeof(float)
                   + (WMMA_BR * WMMA_BC) * sizeof(half)
                   + (WMMA_BR * dk) * sizeof(float)
                   + (WMMA_BR + WMMA_BR + WMMA_BR) * sizeof(float);

    cudaFuncSetAttribute(wmma_flash_attention_bwd_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);

    wmma_flash_attention_bwd_kernel<<<grid, threads, smem_bytes, _stream>>>(
        d_Q, d_K, d_V, d_O, d_dO, d_L, d_M, d_dQ, d_dK, d_dV,
        d_doc_ids, S, dk, scale, n_heads);
    CUDA_CHECK(cudaPeekAtLastError());
}

/* ================================================================
 * WMMA Flash Attention Backward — FP16 Q/K/V input variant
 *
 * Same algorithm as wmma_flash_attention_bwd_kernel but reads Q/K/V
 * as FP16 from global memory. Eliminates 3 standalone FP16→FP32 restore
 * casts per layer and saves 50% bandwidth on Q/K/V tile loads.
 * K/V tiles are copied directly to shared memory (half→half, no conversion).
 * O and dO remain FP32.
 * ================================================================ */
__global__ void wmma_flash_attention_bwd_fp16qkv_kernel(
    const half* __restrict__ Q_h,    /* (BH, S, dk) — FP16 */
    const half* __restrict__ K_h,    /* (BH, S, dk) — FP16 */
    const half* __restrict__ V_h,    /* (BH, S, dk) — FP16 */
    const float* __restrict__ O,     /* (BH, S, dk) — FP32 */
    const float* __restrict__ dO,    /* (BH, S, dk) — FP32 */
    const float* __restrict__ L_in,  /* (BH, S) */
    const float* __restrict__ M_in,  /* (BH, S) */
    float* __restrict__ dQ,          /* (BH, S, dk) */
    float* __restrict__ dK,          /* (BH, S, dk) */
    float* __restrict__ dV,          /* (BH, S, dk) */
    const int* __restrict__ doc_ids,
    int S, int dk, float scale, int n_heads
) {
    int bh = blockIdx.x;
    int q_tile = blockIdx.y;
    int q_start = q_tile * WMMA_BR;
    if (q_start >= S) return;
    int q_len = min(WMMA_BR, S - q_start);

    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    extern __shared__ char smem_bwd[];
    half*  Q_s    = (half*)smem_bwd;
    half*  K_s    = Q_s    + WMMA_BR * dk;
    half*  V_s    = K_s    + WMMA_BC * dk;
    half*  dO_s   = V_s    + WMMA_BC * dk;
    float* S_s    = (float*)(dO_s + WMMA_BR * dk);
    half*  Ph_dSh = (half*)(S_s + WMMA_BR * WMMA_BC);
    float* dQ_s   = (float*)(Ph_dSh + WMMA_BR * WMMA_BC);
    float* D_s    = dQ_s + WMMA_BR * dk;
    float* m_s    = D_s + WMMA_BR;
    float* l_s    = m_s + WMMA_BR;

    const half* Q_bh  = Q_h + bh * S * dk;
    const half* K_bh  = K_h + bh * S * dk;
    const half* V_bh  = V_h + bh * S * dk;
    const float* O_bh  = O  + bh * S * dk;
    const float* dO_bh = dO + bh * S * dk;
    float* dQ_bh = dQ + bh * S * dk;
    float* dK_bh = dK + bh * S * dk;
    float* dV_bh = dV + bh * S * dk;

    /* ---- Per-block power-of-two scale for dO (FP16 underflow fix) ----
     * dO carries the loss's 1/N, so unscaled it is subnormal in FP16 and dS
     * (FP16) is quantised with a systematic bias. Scale dO (and D) by
     * s = 2^-e so that max|dO| over this Q tile lands in [0.5, 1); dS, dQ,
     * dK, dV then carry the factor s and are unscaled by inv_s (exact in
     * FP32) where they leave the block. Non-finite dO -> s = 1.
     * D_s[0..15] is scratch here: D itself is written only after the
     * __syncthreads() that follows the last read below. */
    float do_s, do_inv_s;
    {
        float mx = 0.0f;
        for (int i = tid; i < WMMA_BR * dk; i += 512) {
            int r = i / dk, d = i % dk;
            if (r < q_len) {
                float a = fabsf(dO_bh[(q_start + r) * dk + d]);
                if (!(a <= 3.402823466e+38f)) a = INFINITY;   /* NaN/Inf -> Inf */
                mx = fmaxf(mx, a);
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1)
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, offset));
        if (lane_id == 0) D_s[warp_id] = mx;
        __syncthreads();
        float maxabs = 0.0f;
        for (int w = 0; w < 16; w++) maxabs = fmaxf(maxabs, D_s[w]);
        __syncthreads();
        int e = 0;
        do_s = 1.0f; do_inv_s = 1.0f;
        if (maxabs > 0.0f && isfinite(maxabs)) {
            frexpf(maxabs, &e);
            e = max(-100, min(100, e));
            do_s = ldexpf(1.0f, -e);
            do_inv_s = 1.0f / do_s;
        }
    }

    /* Load Q tile: FP16 → scale → FP16 shared. dO tile: FP32 → ×do_s → FP16 shared */
    for (int i = tid; i < WMMA_BR * dk; i += 512) {
        int r = i / dk, d = i % dk;
        float q_val = (r < q_len) ? __half2float(Q_bh[(q_start + r) * dk + d]) * scale : 0.0f;
        float do_val = (r < q_len) ? dO_bh[(q_start + r) * dk + d] : 0.0f;
        Q_s[i]  = __float2half(q_val);
        dO_s[i] = __float2half(do_val * do_s);
    }

    for (int i = tid; i < WMMA_BR * dk; i += 512) {
        dQ_s[i] = 0.0f;
    }

    if (tid < WMMA_BR && tid < q_len) {
        m_s[tid] = M_in[bh * S + q_start + tid];
        l_s[tid] = L_in[bh * S + q_start + tid];
    }

    /* D[i] = sum_d dO[i][d] * O[i][d] — O is FP32 */
    for (int local_r = 0; local_r < 4; local_r++) {
        int row = warp_id * 4 + local_r;
        if (row < q_len) {
            float d_val = 0.0f;
            for (int d = lane_id; d < dk; d += 32) {
                d_val += dO_bh[(q_start + row) * dk + d] * O_bh[(q_start + row) * dk + d];
            }
            for (int offset = 16; offset > 0; offset >>= 1)
                d_val += __shfl_down_sync(0xffffffff, d_val, offset);
            if (lane_id == 0) D_s[row] = d_val * do_s;
        }
    }
    __syncthreads();

    int warp_ti = warp_id / 4;
    int warp_tj = warp_id % 4;

    int max_kv_end = q_start + q_len;
    int num_kv_tiles = (max_kv_end + WMMA_BC - 1) / WMMA_BC;

    for (int kv_tile = 0; kv_tile < num_kv_tiles; kv_tile++) {
        int kv_start = kv_tile * WMMA_BC;
        int kv_len = min(WMMA_BC, S - kv_start);

        /* Load K/V tiles: FP16 → FP16 direct copy (no __float2half needed!) */
        for (int i = tid; i < WMMA_BC * dk; i += 512) {
            int r = i / dk, d = i % dk;
            K_s[i] = (r < kv_len) ? K_bh[(kv_start + r) * dk + d] : __float2half(0.0f);
            V_s[i] = (r < kv_len) ? V_bh[(kv_start + r) * dk + d] : __float2half(0.0f);
        }
        __syncthreads();

        /* Phase 1: S = Q @ K^T via WMMA */
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
            wmma::fill_fragment(c, 0.0f);
            #pragma unroll
            for (int tk = 0; tk < 4; tk++) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
                wmma::load_matrix_sync(a, Q_s + warp_ti * 16 * dk + tk * 16, dk);
                wmma::load_matrix_sync(b, K_s + warp_tj * 16 * dk + tk * 16, dk);
                wmma::mma_sync(c, a, b, c);
            }
            wmma::store_matrix_sync(S_s + warp_ti * 16 * WMMA_BC + warp_tj * 16,
                                     c, WMMA_BC, wmma::mem_row_major);
        }
        __syncthreads();

        /* Phase 2: P = exp(S - M) / L */
        for (int local_r = 0; local_r < 4; local_r++) {
            int row = warp_id * 4 + local_r;
            if (row >= q_len) {
                /* Partial last Q tile: zero the padded rows so the P^T@dO and
                 * dS^T@Q WMMAs never read stale (possibly Inf/NaN) smem. Phase 5
                 * skips these rows, so they stay 0 as dS too. */
                Ph_dSh[row * WMMA_BC + lane_id * 2]     = __float2half(0.0f);
                Ph_dSh[row * WMMA_BC + lane_id * 2 + 1] = __float2half(0.0f);
                continue;
            }
            int global_q = q_start + row;
            float mi = m_s[row];
            float inv_l = (l_s[row] > 0.0f) ? (1.0f / l_s[row]) : 0.0f;
            int col0 = lane_id * 2;
            int col1 = lane_id * 2 + 1;
            float s0 = S_s[row * WMMA_BC + col0];
            float s1 = S_s[row * WMMA_BC + col1];
            float p0 = 0.0f, p1 = 0.0f;
            int kv_pos0 = kv_start + col0;
            int kv_pos1 = kv_start + col1;
            int causal0 = (col0 < kv_len && kv_pos0 <= global_q);
            int causal1 = (col1 < kv_len && kv_pos1 <= global_q);
            if (doc_ids) {
                int b_idx = bh / n_heads;
                int q_doc = doc_ids[b_idx * S + global_q];
                if (causal0 && doc_ids[b_idx * S + kv_pos0] != q_doc) causal0 = 0;
                if (causal1 && doc_ids[b_idx * S + kv_pos1] != q_doc) causal1 = 0;
            }
            if (causal0) p0 = __expf(s0 - mi) * inv_l;
            if (causal1) p1 = __expf(s1 - mi) * inv_l;
            Ph_dSh[row * WMMA_BC + col0] = __float2half(p0);
            Ph_dSh[row * WMMA_BC + col1] = __float2half(p1);
        }
        __syncthreads();

        /* Phase 3: dV += P^T @ dO via WMMA */
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
            wmma::fill_fragment(c, 0.0f);
            #pragma unroll
            for (int tk = 0; tk < 4; tk++) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
                wmma::load_matrix_sync(a, Ph_dSh + tk * 16 * WMMA_BC + warp_ti * 16, WMMA_BC);
                wmma::load_matrix_sync(b, dO_s + tk * 16 * dk + warp_tj * 16, dk);
                wmma::mma_sync(c, a, b, c);
            }
            wmma::store_matrix_sync(S_s + warp_ti * 16 * dk + warp_tj * 16,
                                     c, dk, wmma::mem_row_major);
        }
        __syncthreads();

        for (int i = tid; i < WMMA_BC * dk; i += 512) {
            int r = i / dk, d = i % dk;
            if (r < kv_len)
                atomicAdd(&dV_bh[(kv_start + r) * dk + d], S_s[i] * do_inv_s);
        }
        __syncthreads();

        /* Phase 4: dP = dO @ V^T via WMMA */
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
            wmma::fill_fragment(c, 0.0f);
            #pragma unroll
            for (int tk = 0; tk < 4; tk++) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
                wmma::load_matrix_sync(a, dO_s + warp_ti * 16 * dk + tk * 16, dk);
                wmma::load_matrix_sync(b, V_s + warp_tj * 16 * dk + tk * 16, dk);
                wmma::mma_sync(c, a, b, c);
            }
            wmma::store_matrix_sync(S_s + warp_ti * 16 * WMMA_BC + warp_tj * 16,
                                     c, WMMA_BC, wmma::mem_row_major);
        }
        __syncthreads();

        /* Phase 5: dS = P * (dP - D) */
        for (int local_r = 0; local_r < 4; local_r++) {
            int row = warp_id * 4 + local_r;
            if (row >= q_len) continue;
            float d_val = D_s[row];
            int col0 = lane_id * 2;
            int col1 = lane_id * 2 + 1;
            float p0 = __half2float(Ph_dSh[row * WMMA_BC + col0]);
            float p1 = __half2float(Ph_dSh[row * WMMA_BC + col1]);
            float dp0 = S_s[row * WMMA_BC + col0];
            float dp1 = S_s[row * WMMA_BC + col1];
            Ph_dSh[row * WMMA_BC + col0] = __float2half(p0 * (dp0 - d_val));
            Ph_dSh[row * WMMA_BC + col1] = __float2half(p1 * (dp1 - d_val));
        }
        __syncthreads();

        /* Phase 6: dQ += dS @ K via WMMA */
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
            wmma::load_matrix_sync(c, dQ_s + warp_ti * 16 * dk + warp_tj * 16,
                                    dk, wmma::mem_row_major);
            #pragma unroll
            for (int tk = 0; tk < 4; tk++) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
                wmma::load_matrix_sync(a, Ph_dSh + warp_ti * 16 * WMMA_BC + tk * 16, WMMA_BC);
                wmma::load_matrix_sync(b, K_s + tk * 16 * dk + warp_tj * 16, dk);
                wmma::mma_sync(c, a, b, c);
            }
            wmma::store_matrix_sync(dQ_s + warp_ti * 16 * dk + warp_tj * 16,
                                     c, dk, wmma::mem_row_major);
        }
        __syncthreads();

        /* Phase 7: dK += dS^T @ Q via WMMA */
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
            wmma::fill_fragment(c, 0.0f);
            #pragma unroll
            for (int tk = 0; tk < 4; tk++) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
                wmma::load_matrix_sync(a, Ph_dSh + tk * 16 * WMMA_BC + warp_ti * 16, WMMA_BC);
                wmma::load_matrix_sync(b, Q_s + tk * 16 * dk + warp_tj * 16, dk);
                wmma::mma_sync(c, a, b, c);
            }
            wmma::store_matrix_sync(S_s + warp_ti * 16 * dk + warp_tj * 16,
                                     c, dk, wmma::mem_row_major);
        }
        __syncthreads();

        for (int i = tid; i < WMMA_BC * dk; i += 512) {
            int r = i / dk, d = i % dk;
            if (r < kv_len)
                atomicAdd(&dK_bh[(kv_start + r) * dk + d], S_s[i] * do_inv_s);
        }
        __syncthreads();
    }

    /* Write dQ to global */
    for (int i = tid; i < WMMA_BR * dk; i += 512) {
        int r = i / dk, d = i % dk;
        if (r < q_len) {
            dQ_bh[(q_start + r) * dk + d] = dQ_s[i] * (scale * do_inv_s);
        }
    }
}

/* C wrapper for FP16-QKV WMMA flash attention backward */
void cuda_wmma_flash_attention_backward_fp16qkv_dev(
    const void* d_Q_h, const void* d_K_h, const void* d_V_h,
    const float* d_O, const float* d_dO,
    const float* d_L, const float* d_M,
    float* d_dQ, float* d_dK, float* d_dV,
    const int* d_doc_ids,
    int BH, int S, int dk, float scale, int n_heads
) {
    int q_tiles = (S + WMMA_BR - 1) / WMMA_BR;
    dim3 grid(BH, q_tiles);
    int threads = 512;

    int smem_bytes = (WMMA_BR * dk + WMMA_BC * dk + WMMA_BC * dk + WMMA_BR * dk) * sizeof(half)
                   + (WMMA_BR * WMMA_BC) * sizeof(float)
                   + (WMMA_BR * WMMA_BC) * sizeof(half)
                   + (WMMA_BR * dk) * sizeof(float)
                   + (WMMA_BR + WMMA_BR + WMMA_BR) * sizeof(float);

    cudaFuncSetAttribute(wmma_flash_attention_bwd_fp16qkv_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);

    wmma_flash_attention_bwd_fp16qkv_kernel<<<grid, threads, smem_bytes, _stream>>>(
        (const half*)d_Q_h, (const half*)d_K_h, (const half*)d_V_h,
        d_O, d_dO, d_L, d_M, d_dQ, d_dK, d_dV,
        d_doc_ids, S, dk, scale, n_heads);
    CUDA_CHECK(cudaPeekAtLastError());
}


/* ================================================================
 * WMMA Tiled MatMul — Custom tensor-core matmul for fusion (6.51)
 *
 * C(FP32) = A(FP16) @ B(FP16), row-major.
 * A: (M, K), B: (K, N), C: (M, N).  M, K, N must be multiples of 16.
 *
 * Block tile: 64×64 output, 512 threads (16 warps).
 * Each warp: one 16×16 output tile in a 4×4 grid.
 * K-loop: K/16 steps, double-buffered shared memory.
 *
 * Shared memory per K-step:
 *   A_s: half[64×16] = 2 KB (loaded from A)
 *   B_s: half[16×64] = 2 KB (loaded from B)
 *   Total: 4 KB (×2 for double buffer = 8 KB)
 *
 * This kernel is the baseline for adding LN/GELU prologues/epilogues.
 * Not expected to match cuBLAS at small sizes, but needed for fusion.
 * ================================================================ */

#define WMMA_MM_TILE 64  /* output tile per block */

__global__ void wmma_matmul_kernel(
    const half* __restrict__ A,   /* (M, K) row-major FP16 */
    const half* __restrict__ B,   /* (K, N) row-major FP16 */
    float* __restrict__ C,        /* (M, N) row-major FP32 */
    int M, int K, int N
) {
    /* Block (bm, bn) computes C[bm*64..(bm+1)*64, bn*64..(bn+1)*64] */
    int bm = blockIdx.y;
    int bn = blockIdx.x;
    int m_start = bm * WMMA_MM_TILE;
    int n_start = bn * WMMA_MM_TILE;

    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int wi = warp_id / 4;   /* warp row 0..3 */
    int wj = warp_id % 4;   /* warp col 0..3 */

    /* Shared memory for A and B tiles (double buffered) */
    __shared__ half A_s[2][WMMA_MM_TILE * 16];   /* 64×16 × 2 */
    __shared__ half B_s[2][16 * WMMA_MM_TILE];   /* 16×64 × 2 */

    /* Accumulator fragment for this warp's 16×16 output */
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    int K_tiles = K / 16;
    int buf = 0;

    /* Pre-load first K-step */
    /* Each thread loads WMMA_MM_TILE*16/512 = 2 elements of A and B */
    for (int i = tid; i < WMMA_MM_TILE * 16; i += 512) {
        int r = i / 16;  /* row within tile */
        int c = i % 16;  /* col within tile */
        int gm = m_start + r;
        int gk = c;     /* first K step, k_offset=0 */
        A_s[0][i] = (gm < M) ? A[gm * K + gk] : __float2half(0.0f);
    }
    for (int i = tid; i < 16 * WMMA_MM_TILE; i += 512) {
        int r = i / WMMA_MM_TILE;  /* row within tile (K dim) */
        int c = i % WMMA_MM_TILE;  /* col within tile (N dim) */
        int gk = r;               /* first K step */
        int gn = n_start + c;
        B_s[0][i] = (gn < N) ? B[gk * N + gn] : __float2half(0.0f);
    }
    __syncthreads();

    /* Main K-loop with double buffering */
    for (int kt = 0; kt < K_tiles; kt++) {
        int next_kt = kt + 1;
        int next_buf = 1 - buf;

        /* Async load next K-step while computing current */
        if (next_kt < K_tiles) {
            int k_off = next_kt * 16;
            for (int i = tid; i < WMMA_MM_TILE * 16; i += 512) {
                int r = i / 16;
                int c = i % 16;
                int gm = m_start + r;
                int gk = k_off + c;
                A_s[next_buf][i] = (gm < M && gk < K) ? A[gm * K + gk] : __float2half(0.0f);
            }
            for (int i = tid; i < 16 * WMMA_MM_TILE; i += 512) {
                int r = i / WMMA_MM_TILE;
                int c = i % WMMA_MM_TILE;
                int gk = k_off + r;
                int gn = n_start + c;
                B_s[next_buf][i] = (gn < N && gk < K) ? B[gk * N + gn] : __float2half(0.0f);
            }
        }

        /* WMMA compute: this warp's 16×16 tile */
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;

        /* A_s: 64×16, a_frag reads rows [wi*16..(wi+1)*16], all 16 cols */
        wmma::load_matrix_sync(a_frag, A_s[buf] + wi * 16 * 16, 16);
        /* B_s: 16×64, b_frag reads all 16 rows, cols [wj*16..(wj+1)*16] */
        wmma::load_matrix_sync(b_frag, B_s[buf] + wj * 16, WMMA_MM_TILE);

        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

        buf = next_buf;
        __syncthreads();
    }

    /* Store output: this warp writes its 16×16 tile to C */
    int out_row = m_start + wi * 16;
    int out_col = n_start + wj * 16;
    if (out_row < M && out_col < N) {
        wmma::store_matrix_sync(C + out_row * N + out_col, c_frag, N, wmma::mem_row_major);
    }
}

/* Launch wrapper for WMMA matmul */
void cuda_wmma_matmul_dev(const void* d_A, const void* d_B, float* d_C,
                           int M, int K, int N) {
    dim3 grid((N + WMMA_MM_TILE - 1) / WMMA_MM_TILE,
              (M + WMMA_MM_TILE - 1) / WMMA_MM_TILE);
    int threads = 512;  /* 16 warps */

    wmma_matmul_kernel<<<grid, threads, 0, _stream>>>(
        (const half*)d_A, (const half*)d_B, d_C, M, K, N);
    CUDA_CHECK(cudaPeekAtLastError());
}


/* ================================================================
 * QKV Split/Concat — for packed QKV projection
 *
 * Split: (BS, 3D) → Q(BS,D), K(BS,D), V(BS,D)
 * Concat: Q(BS,D), K(BS,D), V(BS,D) → (BS, 3D)
 * ================================================================ */

__global__ void split_qkv_kernel(const float* __restrict__ qkv,
                                  float* __restrict__ Q, float* __restrict__ K, float* __restrict__ V,
                                  int BS, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = BS * D;
    if (idx >= total) return;
    int row = idx / D;
    int col = idx % D;
    int src_offset = row * 3 * D + col;
    Q[idx] = qkv[src_offset];
    K[idx] = qkv[src_offset + D];
    V[idx] = qkv[src_offset + 2 * D];
}

__global__ void concat_qkv_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                                   const float* __restrict__ V, float* __restrict__ qkv,
                                   int BS, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = BS * D;
    if (idx >= total) return;
    int row = idx / D;
    int col = idx % D;
    int dst_offset = row * 3 * D + col;
    qkv[dst_offset]         = Q[idx];
    qkv[dst_offset + D]     = K[idx];
    qkv[dst_offset + 2 * D] = V[idx];
}

void cuda_split_qkv_dev(const float* qkv, float* Q, float* K, float* V, int BS, int D) {
    int n = BS * D;
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    split_qkv_kernel<<<blocks, BLOCK_SIZE, 0, _stream>>>(qkv, Q, K, V, BS, D);
}

void cuda_concat_qkv_dev(const float* Q, const float* K, const float* V, float* qkv, int BS, int D) {
    int n = BS * D;
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    concat_qkv_kernel<<<blocks, BLOCK_SIZE, 0, _stream>>>(Q, K, V, qkv, BS, D);
}

/* Fused split_qkv + transpose_0213:
   qkv (BS, 3D) → Q_heads (B, H, S, dk), K_heads (B, H, S, dk), V_heads (B, H, S, dk)
   where D = H * dk, BS = B * S.
   Replaces: split_qkv (1 kernel) + 3 × transpose_0213 (3 kernels) = 4 → 1 */
__global__ void split_qkv_transpose_kernel(
        const float* __restrict__ qkv,
        float* __restrict__ Q_heads, float* __restrict__ K_heads, float* __restrict__ V_heads,
        int B, int S, int H, int dk) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int D = H * dk;
    int BS = B * S;
    int total = BS * D;
    if (idx >= total) return;

    /* Decompose idx into (row, h, d) */
    int d = idx % dk;
    int rem = idx / dk;
    int h = rem % H;
    int row = rem / H;  /* row ∈ [0, BS) */

    int b = row / S;
    int s = row % S;

    /* Source: qkv[row][h*dk + d] for Q, +D for K, +2D for V */
    int src = row * 3 * D + h * dk + d;

    /* Dest: heads[b][h][s][d] = heads[(b*H+h)*S*dk + s*dk + d] */
    int dst = ((b * H + h) * S + s) * dk + d;

    Q_heads[dst] = qkv[src];
    K_heads[dst] = qkv[src + D];
    V_heads[dst] = qkv[src + 2 * D];
}

void cuda_split_qkv_transpose_dev(const float* qkv,
                                    float* Q_heads, float* K_heads, float* V_heads,
                                    int B, int S, int H, int dk) {
    int total = B * S * H * dk;
    int blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;
    split_qkv_transpose_kernel<<<blocks, BLOCK_SIZE, 0, _stream>>>(
        qkv, Q_heads, K_heads, V_heads, B, S, H, dk);
}

/* FP16→FP16 variant: split QKV from FP16 output of matmul, write FP16 heads */
__global__ void split_qkv_transpose_fp16_kernel(
        const __half* __restrict__ qkv,
        __half* __restrict__ Q_heads, __half* __restrict__ K_heads, __half* __restrict__ V_heads,
        int B, int S, int H, int dk) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int D = H * dk;
    int BS = B * S;
    int total = BS * D;
    if (idx >= total) return;

    int d = idx % dk;
    int rem = idx / dk;
    int h = rem % H;
    int row = rem / H;
    int b = row / S;
    int s = row % S;

    int src = row * 3 * D + h * dk + d;
    int dst = ((b * H + h) * S + s) * dk + d;

    Q_heads[dst] = qkv[src];
    K_heads[dst] = qkv[src + D];
    V_heads[dst] = qkv[src + 2 * D];
}

void cuda_split_qkv_transpose_fp16_dev(const void* qkv,
                                         void* Q_heads, void* K_heads, void* V_heads,
                                         int B, int S, int H, int dk) {
    int total = B * S * H * dk;
    int blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;
    split_qkv_transpose_fp16_kernel<<<blocks, BLOCK_SIZE, 0, _stream>>>(
        (const __half*)qkv, (__half*)Q_heads, (__half*)K_heads, (__half*)V_heads, B, S, H, dk);
}

/* Fused transpose_0213 + concat_qkv:
   dQ_heads (B, H, S, dk), dK_heads, dV_heads → dqkv (BS, 3D)
   Replaces: 3 × transpose_0213 (3 kernels) + concat_qkv (1 kernel) = 4 → 1 */
__global__ void transpose_concat_qkv_kernel(
        const float* __restrict__ dQ_heads, const float* __restrict__ dK_heads,
        const float* __restrict__ dV_heads, float* __restrict__ dqkv,
        int B, int S, int H, int dk) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int D = H * dk;
    int BS = B * S;
    int total = BS * D;
    if (idx >= total) return;

    /* Decompose idx into (row, h, d) */
    int d = idx % dk;
    int rem = idx / dk;
    int h = rem % H;
    int row = rem / H;

    int b = row / S;
    int s = row % S;

    /* Source: heads[b][h][s][d] */
    int src = ((b * H + h) * S + s) * dk + d;

    /* Dest: dqkv[row][h*dk + d] for Q, +D for K, +2D for V */
    int dst_q = row * 3 * D + h * dk + d;

    dqkv[dst_q]         = dQ_heads[src];
    dqkv[dst_q + D]     = dK_heads[src];
    dqkv[dst_q + 2 * D] = dV_heads[src];
}

void cuda_transpose_concat_qkv_dev(const float* dQ_heads, const float* dK_heads,
                                     const float* dV_heads, float* dqkv,
                                     int B, int S, int H, int dk) {
    int total = B * S * H * dk;
    int blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;
    transpose_concat_qkv_kernel<<<blocks, BLOCK_SIZE, 0, _stream>>>(
        dQ_heads, dK_heads, dV_heads, dqkv, B, S, H, dk);
}

/* ================================================================
 * Fused Kernels — reduce VRAM round-trips
 *
 * 1. bias_gelu: out = GELU(x + bias)  (fuses add_bias + gelu)
 * 2. bias_gelu_backward: dx, dbias from grad and pre-activation
 * 3. residual_add: x += residual (already exists as add_inplace)
 * ================================================================ */

__global__ void fused_bias_gelu_kernel(const float* __restrict__ x, const float* __restrict__ bias,
                                        float* __restrict__ out, int rows, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * D) return;
    int col = idx % D;
    float val = x[idx] + bias[col];
    // GELU approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    float c = 0.7978845608f; // sqrt(2/pi)
    float v3 = val * val * val;
    float inner = c * (val + 0.044715f * v3);
    float t = tanhf(inner);
    out[idx] = 0.5f * val * (1.0f + t);
}

__global__ void fused_bias_gelu_backward_kernel(const float* __restrict__ x, const float* __restrict__ bias,
                                                  const float* __restrict__ grad_out,
                                                  float* __restrict__ grad_x, int rows, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * D) return;
    int col = idx % D;
    float val = x[idx] + bias[col];
    float c = 0.7978845608f;
    float v3 = val * val * val;
    float inner = c * (val + 0.044715f * v3);
    float t = tanhf(inner);
    float sech2 = 1.0f - t * t;
    float d_inner = c * (1.0f + 3.0f * 0.044715f * val * val);
    float gelu_grad = 0.5f * (1.0f + t) + 0.5f * val * sech2 * d_inner;
    grad_x[idx] = grad_out[idx] * gelu_grad;
}

void cuda_fused_bias_gelu_dev(const float* x, const float* bias, float* out, int rows, int D) {
    int n = rows * D;
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    fused_bias_gelu_kernel<<<blocks, BLOCK_SIZE, 0, _stream>>>(x, bias, out, rows, D);
}

void cuda_fused_bias_gelu_backward_dev(const float* x, const float* bias, const float* grad_out,
                                        float* grad_x, int rows, int D) {
    int n = rows * D;
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    fused_bias_gelu_backward_kernel<<<blocks, BLOCK_SIZE, 0, _stream>>>(x, bias, grad_out, grad_x, rows, D);
}

/* Fused residual add + layer norm forward */
void cuda_fused_residual_layernorm_dev(
    const float* d_x, const float* d_residual,
    const float* d_gamma, const float* d_beta,
    float* d_out, float* d_residual_out,
    float* d_mean, float* d_rstd,
    int outer, int D, float eps
) {
    int threads = (D < BLOCK_SIZE) ? D : BLOCK_SIZE;
    int t = 1;
    while (t < threads) t <<= 1;
    if (t > MAX_THREADS_PER_BLOCK) t = MAX_THREADS_PER_BLOCK;
    threads = t;
    size_t shmem_bytes = threads * sizeof(float);
    fused_residual_layernorm_kernel<<<outer, threads, shmem_bytes, _stream>>>(
        d_x, d_residual, d_gamma, d_beta,
        d_out, d_residual_out, d_mean, d_rstd,
        outer, D, eps);
}

/* Fused Residual + LayerNorm forward with FP16 output */
void cuda_fused_residual_layernorm_fp16out_dev(
    const float* d_x, const float* d_residual,
    const float* d_gamma, const float* d_beta,
    float* d_out, __half* d_out_h, float* d_residual_out,
    float* d_mean, float* d_rstd,
    int outer, int D, float eps
) {
    int threads = (D < BLOCK_SIZE) ? D : BLOCK_SIZE;
    int t = 1;
    while (t < threads) t <<= 1;
    if (t > MAX_THREADS_PER_BLOCK) t = MAX_THREADS_PER_BLOCK;
    threads = t;
    size_t shmem_bytes = threads * sizeof(float);
    fused_residual_layernorm_fp16out_kernel<<<outer, threads, shmem_bytes, _stream>>>(
        d_x, d_residual, d_gamma, d_beta,
        d_out, d_out_h, d_residual_out, d_mean, d_rstd,
        outer, D, eps);
}

/* Sum over batch: (B, S, D) → accumulate into first S*D of dst */
void cuda_sum_over_batch_acc_dev(const float* d_src, float* d_dst, int B, int S, int D) {
    int SD = S * D;
    int grid = (SD + BLOCK_SIZE - 1) / BLOCK_SIZE;
    sum_over_batch_acc_kernel<<<grid, BLOCK_SIZE, 0, _stream>>>(d_src, d_dst, B, S, D);
}

/* Gradient pre-scale for the three cuda_fused_adamw_step* entry points below.
 * The model can leave every parameter gradient multiplied by a power of two s
 * (so the FP16 backward does not underflow); the caller then sets 1/s here and
 * the step applies it inside the AdamW kernel: the norm it returns and clips
 * on, and the gradient that enters m and v, are in true (unscaled) units.
 * 1.0f (the default) is bit-identical to the code before this existed.
 * Not used by cuda_fused_adamw_step_async or the pipelined/stream2 paths. */
static float _grad_prescale = 1.0f;
void cuda_set_grad_prescale(float p) { _grad_prescale = p; }
float cuda_get_grad_prescale() { return _grad_prescale; }

/* Multi-tensor fused optimizer step:
 * 1. Compute total gradient norm across all params (1 kernel)
 * 2. Fused AdamW + clip + zero_grad in one kernel
 *
 * d_param_ptrs, d_grad_ptrs, d_m_ptrs, d_v_ptrs: GPU arrays of n_params device pointers
 * d_offsets: GPU array of (n_params+1) ints — prefix-sum offsets for binary search
 * total_elems: sum of all sizes (= offsets[n_params])
 *
 * Returns total gradient norm (before clipping).
 */
float cuda_fused_adamw_step(
    void* d_param_ptrs, void* d_grad_ptrs,
    void* d_m_ptrs, void* d_v_ptrs,
    void* d_offsets, int n_params, int total_elems,
    float lr, float beta1, float beta2, float eps,
    float weight_decay, float bc1, float bc2, float max_norm,
    void* d_fp16_ptrs, int has_fp16
) {
    /* Pre-allocated buffer for grad norm reduction */
    static float* d_norm_sq = NULL;
    if (d_norm_sq == NULL) {
        CUDA_CHECK(cudaMalloc(&d_norm_sq, sizeof(float)));
    }
    CUDA_CHECK(cudaMemsetAsync(d_norm_sq, 0, sizeof(float), _stream));

    /* Phase 1: compute total grad norm squared */
    int grid1 = (total_elems + BLOCK_SIZE - 1) / BLOCK_SIZE;
    multi_grad_norm_kernel<<<grid1, BLOCK_SIZE, BLOCK_SIZE * sizeof(float), _stream>>>(
        (const float* const*)d_grad_ptrs, (const int*)d_offsets,
        n_params, total_elems, d_norm_sq);

    /* Phase 2: fused AdamW — reads d_norm_sq from GPU, no D2H stall between kernels */
    int grid2 = (total_elems + BLOCK_SIZE - 1) / BLOCK_SIZE;
    multi_adamw_kernel_gpu_norm<<<grid2, BLOCK_SIZE, 0, _stream>>>(
        (float* const*)d_param_ptrs, (float* const*)d_grad_ptrs,
        (float* const*)d_m_ptrs, (float* const*)d_v_ptrs,
        (const int*)d_offsets, n_params, total_elems,
        lr, beta1, beta2, eps, weight_decay, bc1, bc2,
        d_norm_sq, max_norm,
        (__half* const*)d_fp16_ptrs, has_fp16, _grad_prescale);

    /* D2H AFTER both kernels queued — GPU runs adamw while CPU waits for norm */
    float norm_sq;
    CUDA_CHECK(cudaMemcpy(&norm_sq, d_norm_sq, sizeof(float), cudaMemcpyDeviceToHost));
    return sqrtf(norm_sq) * _grad_prescale;
}

float cuda_read_last_grad_norm() {
    return _pinned_grad_norm ? sqrtf(*_pinned_grad_norm) : 0.0f;
}

/* Async version: queues both kernels, NO D2H sync.
 * Returns immediately. Norm can be read later with cuda_read_last_grad_norm. */
void cuda_fused_adamw_step_async(
    void* d_param_ptrs, void* d_grad_ptrs,
    void* d_m_ptrs, void* d_v_ptrs,
    void* d_offsets, int n_params, int total_elems,
    float lr, float beta1, float beta2, float eps,
    float weight_decay, float bc1, float bc2, float max_norm,
    void* d_fp16_ptrs, int has_fp16
) {
    static float* d_norm_sq = NULL;
    if (d_norm_sq == NULL) {
        CUDA_CHECK(cudaMalloc(&d_norm_sq, sizeof(float)));
    }
    CUDA_CHECK(cudaMemsetAsync(d_norm_sq, 0, sizeof(float), _stream));

    int grid1 = (total_elems + BLOCK_SIZE - 1) / BLOCK_SIZE;
    multi_grad_norm_kernel<<<grid1, BLOCK_SIZE, BLOCK_SIZE * sizeof(float), _stream>>>(
        (const float* const*)d_grad_ptrs, (const int*)d_offsets,
        n_params, total_elems, d_norm_sq);

    int grid2 = (total_elems + BLOCK_SIZE - 1) / BLOCK_SIZE;
    multi_adamw_kernel_gpu_norm<<<grid2, BLOCK_SIZE, 0, _stream>>>(
        (float* const*)d_param_ptrs, (float* const*)d_grad_ptrs,
        (float* const*)d_m_ptrs, (float* const*)d_v_ptrs,
        (const int*)d_offsets, n_params, total_elems,
        lr, beta1, beta2, eps, weight_decay, bc1, bc2,
        d_norm_sq, max_norm,
        (__half* const*)d_fp16_ptrs, has_fp16, 1.0f);

    /* NO D2H — returns immediately */
}

/* FP16 m/v variant of cuda_fused_adamw_step.
 * m_ptrs and v_ptrs point to __half arrays (halved VRAM for optimizer state). */
float cuda_fused_adamw_step_fp16mv(
    void* d_param_ptrs, void* d_grad_ptrs,
    void* d_m_ptrs, void* d_v_ptrs,
    void* d_offsets, int n_params, int total_elems,
    float lr, float beta1, float beta2, float eps,
    float weight_decay, float bc1, float bc2, float max_norm,
    void* d_fp16_ptrs, int has_fp16
) {
    static float* d_norm_sq = NULL;
    if (d_norm_sq == NULL) {
        CUDA_CHECK(cudaMalloc(&d_norm_sq, sizeof(float)));
    }
    CUDA_CHECK(cudaMemsetAsync(d_norm_sq, 0, sizeof(float), _stream));

    int grid1 = (total_elems + BLOCK_SIZE - 1) / BLOCK_SIZE;
    multi_grad_norm_kernel<<<grid1, BLOCK_SIZE, BLOCK_SIZE * sizeof(float), _stream>>>(
        (const float* const*)d_grad_ptrs, (const int*)d_offsets,
        n_params, total_elems, d_norm_sq);

    int grid2 = (total_elems + BLOCK_SIZE - 1) / BLOCK_SIZE;
    multi_adamw_kernel_gpu_norm_fp16mv<<<grid2, BLOCK_SIZE, 0, _stream>>>(
        (float* const*)d_param_ptrs, (float* const*)d_grad_ptrs,
        (__half* const*)d_m_ptrs, (__half* const*)d_v_ptrs,
        (const int*)d_offsets, n_params, total_elems,
        lr, beta1, beta2, eps, weight_decay, bc1, bc2,
        d_norm_sq, max_norm,
        (__half* const*)d_fp16_ptrs, has_fp16, _grad_prescale);

    float norm_sq;
    CUDA_CHECK(cudaMemcpy(&norm_sq, d_norm_sq, sizeof(float), cudaMemcpyDeviceToHost));
    return sqrtf(norm_sq) * _grad_prescale;
}

/* BF16 m/v variant of cuda_fused_adamw_step.
 * m_ptrs/v_ptrs point to __nv_bfloat16 arrays: same VRAM as the FP16 variant,
 * but with FP32's exponent range plus stochastic rounding, so v decays correctly.
 * `step` (1-based optimizer step) keys the SR hash. */
float cuda_fused_adamw_step_bf16mv(
    void* d_param_ptrs, void* d_grad_ptrs,
    void* d_m_ptrs, void* d_v_ptrs,
    void* d_offsets, int n_params, int total_elems,
    float lr, float beta1, float beta2, float eps,
    float weight_decay, float bc1, float bc2, float max_norm,
    void* d_fp16_ptrs, int has_fp16, int step
) {
    static float* d_norm_sq = NULL;
    if (d_norm_sq == NULL) {
        CUDA_CHECK(cudaMalloc(&d_norm_sq, sizeof(float)));
    }
    CUDA_CHECK(cudaMemsetAsync(d_norm_sq, 0, sizeof(float), _stream));

    int grid1 = (total_elems + BLOCK_SIZE - 1) / BLOCK_SIZE;
    multi_grad_norm_kernel<<<grid1, BLOCK_SIZE, BLOCK_SIZE * sizeof(float), _stream>>>(
        (const float* const*)d_grad_ptrs, (const int*)d_offsets,
        n_params, total_elems, d_norm_sq);

    int grid2 = (total_elems + BLOCK_SIZE - 1) / BLOCK_SIZE;
    multi_adamw_kernel_gpu_norm_bf16mv<<<grid2, BLOCK_SIZE, 0, _stream>>>(
        (float* const*)d_param_ptrs, (float* const*)d_grad_ptrs,
        (__nv_bfloat16* const*)d_m_ptrs, (__nv_bfloat16* const*)d_v_ptrs,
        (const int*)d_offsets, n_params, total_elems,
        lr, beta1, beta2, eps, weight_decay, bc1, bc2,
        d_norm_sq, max_norm,
        (__half* const*)d_fp16_ptrs, has_fp16, step, _grad_prescale);

    float norm_sq;
    CUDA_CHECK(cudaMemcpy(&norm_sq, d_norm_sq, sizeof(float), cudaMemcpyDeviceToHost));
    return sqrtf(norm_sq) * _grad_prescale;
}

/* FP16 m/v variant for stream2 (pipelined backward path) */
void cuda_adamw_group_stream2_fp16mv(
    void* d_param_ptrs, void* d_grad_ptrs,
    void* d_m_ptrs, void* d_v_ptrs,
    void* d_offsets, int n_params, int total_elems,
    float lr, float beta1, float beta2, float eps,
    float weight_decay, float bc1, float bc2, float grad_scale,
    void* d_fp16_ptrs, int has_fp16
) {
    int grid = (total_elems + BLOCK_SIZE - 1) / BLOCK_SIZE;
    multi_adamw_kernel_fp16mv<<<grid, BLOCK_SIZE, 0, _stream2>>>(
        (float* const*)d_param_ptrs, (float* const*)d_grad_ptrs,
        (__half* const*)d_m_ptrs, (__half* const*)d_v_ptrs,
        (const int*)d_offsets, n_params, total_elems,
        lr, beta1, beta2, eps, weight_decay, bc1, bc2, grad_scale,
        (__half* const*)d_fp16_ptrs, has_fp16);
}

/* Per-param optimizer: no binary search, direct pointers, perfect coalescing.
 * Launches n_params small kernels instead of 1 big kernel with binary search.
 * Host arrays of device pointers are passed directly (no GPU pointer-array indirection).
 */
float cuda_adamw_direct_step(
    void** h_param_ptrs, void** h_grad_ptrs,
    void** h_m_ptrs, void** h_v_ptrs,
    int* h_sizes, int n_params,
    float lr, float beta1, float beta2, float eps,
    float weight_decay, float bc1, float bc2, float max_norm,
    void** h_fp16_ptrs  /* NULL entries for non-FP16 params */
) {
    static float* d_norm_sq = NULL;
    if (d_norm_sq == NULL) {
        CUDA_CHECK(cudaMalloc(&d_norm_sq, sizeof(float)));
    }
    CUDA_CHECK(cudaMemsetAsync(d_norm_sq, 0, sizeof(float), _stream));

    /* Phase 1: per-param grad norm (all atomicAdd into same d_norm_sq) */
    for (int pi = 0; pi < n_params; pi++) {
        int size = h_sizes[pi];
        int grid = (size + BLOCK_SIZE - 1) / BLOCK_SIZE;
        grad_norm_direct_kernel<<<grid, BLOCK_SIZE, BLOCK_SIZE * sizeof(float), _stream>>>(
            (const float*)h_grad_ptrs[pi], size, d_norm_sq);
    }

    /* Phase 2: per-param AdamW (reads d_norm_sq from GPU, no D2H stall) */
    for (int pi = 0; pi < n_params; pi++) {
        int size = h_sizes[pi];
        int grid = (size + BLOCK_SIZE - 1) / BLOCK_SIZE;
        adamw_direct_kernel<<<grid, BLOCK_SIZE, 0, _stream>>>(
            (float*)h_param_ptrs[pi], (float*)h_grad_ptrs[pi],
            (float*)h_m_ptrs[pi], (float*)h_v_ptrs[pi], size,
            lr, beta1, beta2, eps, weight_decay, bc1, bc2,
            d_norm_sq, max_norm,
            h_fp16_ptrs ? (__half*)h_fp16_ptrs[pi] : NULL);
    }

    /* D2H after all kernels queued */
    float norm_sq;
    CUDA_CHECK(cudaMemcpy(&norm_sq, d_norm_sq, sizeof(float), cudaMemcpyDeviceToHost));
    return sqrtf(norm_sq);
}

/* Per-layer-group optimizer step on _stream2 (for pipelined backward).
 *
 * Runs multi_adamw_kernel for a subset of parameters on the secondary stream.
 * Uses pre-computed grad_scale (from previous step's grad norm = delayed clipping).
 * Pointer arrays point to GPU arrays of device pointers for just this group.
 */
void cuda_adamw_group_stream2(
    void* d_param_ptrs, void* d_grad_ptrs,
    void* d_m_ptrs, void* d_v_ptrs,
    void* d_offsets, int n_params, int total_elems,
    float lr, float beta1, float beta2, float eps,
    float weight_decay, float bc1, float bc2, float grad_scale,
    void* d_fp16_ptrs, int has_fp16
) {
    int grid = (total_elems + BLOCK_SIZE - 1) / BLOCK_SIZE;
    multi_adamw_kernel<<<grid, BLOCK_SIZE, 0, _stream2>>>(
        (float* const*)d_param_ptrs, (float* const*)d_grad_ptrs,
        (float* const*)d_m_ptrs, (float* const*)d_v_ptrs,
        (const int*)d_offsets, n_params, total_elems,
        lr, beta1, beta2, eps, weight_decay, bc1, bc2, grad_scale,
        (__half* const*)d_fp16_ptrs, has_fp16);
}

/* ---- Pipelined gradient norm accumulator ---- */
static float* d_pipeline_norm_sq = NULL;

/* Reset the pipelined norm accumulator to 0. Call once at start of step. */
void cuda_pipeline_norm_reset() {
    if (d_pipeline_norm_sq == NULL) {
        CUDA_CHECK(cudaMalloc(&d_pipeline_norm_sq, sizeof(float)));
    }
    CUDA_CHECK(cudaMemsetAsync(d_pipeline_norm_sq, 0, sizeof(float), _stream));
}

/* Accumulate partial gradient norm for one layer group (runs on _stream).
 * Multiple calls atomicAdd into the same accumulator. */
void cuda_pipeline_norm_accumulate(
    void* d_grad_ptrs, void* d_offsets,
    int n_params, int total_elems
) {
    int grid = (total_elems + BLOCK_SIZE - 1) / BLOCK_SIZE;
    multi_grad_norm_kernel<<<grid, BLOCK_SIZE, BLOCK_SIZE * sizeof(float), _stream>>>(
        (const float* const*)d_grad_ptrs, (const int*)d_offsets,
        n_params, total_elems, d_pipeline_norm_sq);
}

/* Read back the accumulated norm. Call after all groups have accumulated.
 * Returns sqrt(total_norm_sq). Requires stream sync (implicit via D2H copy). */
float cuda_pipeline_norm_read() {
    float norm_sq;
    CUDA_CHECK(cudaMemcpy(&norm_sq, d_pipeline_norm_sq, sizeof(float), cudaMemcpyDeviceToHost));
    return sqrtf(norm_sq);
}

/* Fused FFN backward: combines 6 operations into a single C call (eliminates 5 Python→C transitions).
 * Uses cuBLASLt DGELU epilogue for fused matmul+gelu_backward (no dropout path only).
 *
 * Operations:
 *   1. dW2 += hidden^T @ grad_2d          (matmul_tn_acc)
 *   2. db2 += sum(grad_2d, axis=0)        (sum_axis01_acc)
 *   3. d_hidden_pre = grad_2d @ W2^T * GELU'(hidden_pre)  (matmul_dgelu)
 *   4. dW1 += x_2d^T @ d_hidden_pre       (matmul_tn_acc)
 *   5. db1 += sum(d_hidden_pre, axis=0)   (sum_axis01_acc)
 *   6. grad_x = d_hidden_pre @ W1^T       (matmul_nt)
 *
 * d_hidden_pre_buf and grad_x_buf must be pre-allocated by caller.
 */
void cuda_ffn_backward_dev(
    const float* grad_2d, const float* x_2d,
    const float* hidden, const float* hidden_pre,
    const void* W2_fp16, const void* W1_fp16,
    float* dW2, float* db2, float* dW1, float* db1,
    float* d_hidden_pre_buf, float* grad_x_buf,
    int BS, int D, int d_ff
) {
    ensure_cublas();
    ensure_cublaslt();

    /* Cast caching: grad_2d is used in steps 1+3, d_hidden_pre_buf in steps 4+6.
     * Pre-cast into ws2 so each is only cast once (saves 2 cast kernels per layer). */
    int grad_size = BS * D;
    int dhp_size = BS * d_ff;
    __half* ws2 = _get_fp16_ws2(grad_size > dhp_size ? grad_size : dhp_size);

    /* --- Phase 1: grad_2d cached in ws2 --- */
    __half* grad_2d_h = ws2;
    {
        int g = (grad_size + BLOCK_SIZE - 1) / BLOCK_SIZE;
        fp32_to_fp16_kernel<<<g, BLOCK_SIZE, 0, _stream>>>(grad_2d, grad_2d_h, grad_size);
    }

    /* 1. dW2 += hidden^T @ grad_2d — cast hidden into ws1, use grad_2d_h from ws2 */
    {
        __half* hidden_h = _get_fp16_ws(BS * d_ff);
        int g = (BS * d_ff + BLOCK_SIZE - 1) / BLOCK_SIZE;
        fp32_to_fp16_kernel<<<g, BLOCK_SIZE, 0, _stream>>>(hidden, hidden_h, BS * d_ff);
        float alpha = 1.0f, beta = 1.0f;
        CUBLAS_CHECK(cublasGemmEx(cublas_handle,
            CUBLAS_OP_N, CUBLAS_OP_T, D, d_ff, BS, &alpha,
            grad_2d_h, CUDA_R_16F, D,
            hidden_h, CUDA_R_16F, d_ff,
            &beta,
            dW2, CUDA_R_32F, D,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    /* 2. db2 += sum(grad_2d, axis=0) */
    cuda_sum_axis01_dev(grad_2d, db2, BS, D);

    /* 3. d_hidden_pre = (grad_2d @ W2^T) * GELU'(hidden_pre) — use grad_2d_h from ws2 */
    {
        cublasLtMatmulDesc_t matmulDesc;
        cublasLtMatrixLayout_t layoutA, layoutB, layoutC;
        float alpha = 1.0f, beta = 0.0f;

        CUBLASLT_CHECK(cublasLtMatmulDescCreate(&matmulDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
        CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_DGELU;
        CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
        CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, &hidden_pre, sizeof(hidden_pre)));
        int64_t aux_ld = (int64_t)d_ff;
        CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, &aux_ld, sizeof(aux_ld)));

        CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutB, CUDA_R_16F, D, d_ff, D));
        CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutA, CUDA_R_16F, D, BS, D));
        CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutC, CUDA_R_32F, d_ff, BS, d_ff));

        cublasLtMatmulAlgo_t* algo3 = _get_algo(matmulDesc, layoutB, layoutA, layoutC,
            (const __half*)W2_fp16, grad_2d_h, d_hidden_pre_buf, &alpha, &beta,
            BS, d_ff, D, CUBLAS_OP_T, CUBLAS_OP_N, (int)CUBLASLT_EPILOGUE_DGELU);

        CUBLASLT_CHECK(cublasLtMatmul(cublaslt_handle, matmulDesc,
            &alpha,
            (const __half*)W2_fp16, layoutB,
            grad_2d_h, layoutA,
            &beta,
            d_hidden_pre_buf, layoutC,
            d_hidden_pre_buf, layoutC,
            algo3,
            _cublas_workspace, _cublas_workspace_size,
            _stream));

        cublasLtMatmulDescDestroy(matmulDesc);
        cublasLtMatrixLayoutDestroy(layoutA);
        cublasLtMatrixLayoutDestroy(layoutB);
        cublasLtMatrixLayoutDestroy(layoutC);
    }

    /* --- Phase 2: d_hidden_pre_buf cached in ws2 (grad_2d_h no longer needed) --- */
    __half* dhp_h = ws2;
    {
        int g = (dhp_size + BLOCK_SIZE - 1) / BLOCK_SIZE;
        fp32_to_fp16_kernel<<<g, BLOCK_SIZE, 0, _stream>>>(d_hidden_pre_buf, dhp_h, dhp_size);
    }

    /* 4. dW1 += x_2d^T @ d_hidden_pre — cast x_2d into ws1, use dhp_h from ws2 */
    {
        __half* x_h = _get_fp16_ws(BS * D);
        int g = (BS * D + BLOCK_SIZE - 1) / BLOCK_SIZE;
        fp32_to_fp16_kernel<<<g, BLOCK_SIZE, 0, _stream>>>(x_2d, x_h, BS * D);
        float alpha = 1.0f, beta = 1.0f;
        CUBLAS_CHECK(cublasGemmEx(cublas_handle,
            CUBLAS_OP_N, CUBLAS_OP_T, d_ff, D, BS, &alpha,
            dhp_h, CUDA_R_16F, d_ff,
            x_h, CUDA_R_16F, D,
            &beta,
            dW1, CUDA_R_32F, d_ff,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    /* 5. db1 += sum(d_hidden_pre, axis=0) */
    cuda_sum_axis01_dev(d_hidden_pre_buf, db1, BS, d_ff);

    /* 6. grad_x = d_hidden_pre @ W1^T — use dhp_h from ws2 */
    {
        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(cublas_handle,
            CUBLAS_OP_T, CUBLAS_OP_N, D, BS, d_ff, &alpha,
            (const __half*)W1_fp16, CUDA_R_16F, d_ff,
            dhp_h, CUDA_R_16F, d_ff,
            &beta,
            grad_x_buf, CUDA_R_32F, D,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
}

/* ================================================================
 * FFN Backward with FP16-cached forward activations
 *
 * Same as cuda_ffn_backward_dev but accepts optional pre-cast FP16
 * pointers for activations already available from forward.
 * When non-NULL, skips the corresponding FP32→FP16 cast kernel.
 *
 * x_2d_h:   FP16 version of x_2d (e.g. from dual-output LayerNorm)
 * hidden_h: FP16 version of hidden (e.g. cached during FFN forward)
 *
 * Either or both can be NULL to fall back to casting from FP32.
 * ================================================================ */
void cuda_ffn_backward_fp16cache_dev(
    const float* grad_2d, const float* x_2d,
    const float* hidden, const float* hidden_pre,
    const void* W2_fp16, const void* W1_fp16,
    float* dW2, float* db2, float* dW1, float* db1,
    float* d_hidden_pre_buf, float* grad_x_buf,
    int BS, int D, int d_ff,
    const void* x_2d_h_opt,     /* nullable: FP16 x_2d from LN dual-output */
    const void* hidden_h_opt    /* nullable: FP16 hidden from FFN forward */
) {
    ensure_cublas();
    ensure_cublaslt();

    int grad_size = BS * D;
    int dhp_size = BS * d_ff;
    __half* ws2 = _get_fp16_ws2(grad_size > dhp_size ? grad_size : dhp_size);

    /* --- Phase 1: grad_2d cached in ws2 --- */
    __half* grad_2d_h = ws2;
    {
        int g = (grad_size + BLOCK_SIZE - 1) / BLOCK_SIZE;
        fp32_to_fp16_kernel<<<g, BLOCK_SIZE, 0, _stream>>>(grad_2d, grad_2d_h, grad_size);
    }

    /* 1. dW2 += hidden^T @ grad_2d — use cached hidden_h if available */
    {
        __half* hidden_h;
        if (hidden_h_opt) {
            hidden_h = (__half*)hidden_h_opt;  /* skip cast — already FP16 */
        } else {
            hidden_h = _get_fp16_ws(BS * d_ff);
            int g = (BS * d_ff + BLOCK_SIZE - 1) / BLOCK_SIZE;
            fp32_to_fp16_kernel<<<g, BLOCK_SIZE, 0, _stream>>>(hidden, hidden_h, BS * d_ff);
        }
        float alpha = 1.0f, beta = 1.0f;
        CUBLAS_CHECK(cublasGemmEx(cublas_handle,
            CUBLAS_OP_N, CUBLAS_OP_T, D, d_ff, BS, &alpha,
            grad_2d_h, CUDA_R_16F, D,
            hidden_h, CUDA_R_16F, d_ff,
            &beta,
            dW2, CUDA_R_32F, D,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    /* 2. db2 += sum(grad_2d, axis=0) */
    cuda_sum_axis01_dev(grad_2d, db2, BS, D);

    /* 3. d_hidden_pre = (grad_2d @ W2^T) * GELU'(hidden_pre) — use grad_2d_h from ws2 */
    {
        cublasLtMatmulDesc_t matmulDesc;
        cublasLtMatrixLayout_t layoutA, layoutB, layoutC;
        float alpha = 1.0f, beta = 0.0f;

        CUBLASLT_CHECK(cublasLtMatmulDescCreate(&matmulDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
        CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_DGELU;
        CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
        CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, &hidden_pre, sizeof(hidden_pre)));
        int64_t aux_ld = (int64_t)d_ff;
        CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, &aux_ld, sizeof(aux_ld)));

        CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutB, CUDA_R_16F, D, d_ff, D));
        CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutA, CUDA_R_16F, D, BS, D));
        CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutC, CUDA_R_32F, d_ff, BS, d_ff));

        cublasLtMatmulAlgo_t* algo3 = _get_algo(matmulDesc, layoutB, layoutA, layoutC,
            (const __half*)W2_fp16, grad_2d_h, d_hidden_pre_buf, &alpha, &beta,
            BS, d_ff, D, CUBLAS_OP_T, CUBLAS_OP_N, (int)CUBLASLT_EPILOGUE_DGELU);

        CUBLASLT_CHECK(cublasLtMatmul(cublaslt_handle, matmulDesc,
            &alpha,
            (const __half*)W2_fp16, layoutB,
            grad_2d_h, layoutA,
            &beta,
            d_hidden_pre_buf, layoutC,
            d_hidden_pre_buf, layoutC,
            algo3,
            _cublas_workspace, _cublas_workspace_size,
            _stream));

        cublasLtMatmulDescDestroy(matmulDesc);
        cublasLtMatrixLayoutDestroy(layoutA);
        cublasLtMatrixLayoutDestroy(layoutB);
        cublasLtMatrixLayoutDestroy(layoutC);
    }

    /* --- Phase 2: d_hidden_pre_buf cached in ws2 --- */
    __half* dhp_h = ws2;
    {
        int g = (dhp_size + BLOCK_SIZE - 1) / BLOCK_SIZE;
        fp32_to_fp16_kernel<<<g, BLOCK_SIZE, 0, _stream>>>(d_hidden_pre_buf, dhp_h, dhp_size);
    }

    /* 4. dW1 += x_2d^T @ d_hidden_pre — use cached x_2d_h if available */
    {
        __half* x_h;
        if (x_2d_h_opt) {
            x_h = (__half*)x_2d_h_opt;  /* skip cast — already FP16 */
        } else {
            x_h = _get_fp16_ws(BS * D);
            int g = (BS * D + BLOCK_SIZE - 1) / BLOCK_SIZE;
            fp32_to_fp16_kernel<<<g, BLOCK_SIZE, 0, _stream>>>(x_2d, x_h, BS * D);
        }
        float alpha = 1.0f, beta = 1.0f;
        CUBLAS_CHECK(cublasGemmEx(cublas_handle,
            CUBLAS_OP_N, CUBLAS_OP_T, d_ff, D, BS, &alpha,
            dhp_h, CUDA_R_16F, d_ff,
            x_h, CUDA_R_16F, D,
            &beta,
            dW1, CUDA_R_32F, d_ff,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    /* 5. db1 += sum(d_hidden_pre, axis=0) */
    cuda_sum_axis01_dev(d_hidden_pre_buf, db1, BS, d_ff);

    /* 6. grad_x = d_hidden_pre @ W1^T — use dhp_h from ws2 */
    {
        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(cublas_handle,
            CUBLAS_OP_T, CUBLAS_OP_N, D, BS, d_ff, &alpha,
            (const __half*)W1_fp16, CUDA_R_16F, d_ff,
            dhp_h, CUDA_R_16F, d_ff,
            &beta,
            grad_x_buf, CUDA_R_32F, D,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
}

/* ================================================================
 * FFN Backward with FULL FP16-cached activations
 *
 * Like cuda_ffn_backward_fp16cache_dev but also accepts hidden_pre as FP16.
 * hidden_pre_h (FP16) is cast to FP32 into hidden_pre_aux_buf (BS*d_ff floats,
 * caller-allocated) and that buffer is the cuBLASLt DGELU AUX input.
 * The AUX buffer must NOT alias the matmul output d_hidden_pre_buf: cuBLASLt
 * overwrites the output before the epilogue reads AUX, which turned GELU'
 * into ~0.5 (FFN full-cache DGELU AUX alias bug, fixed 2026-12-17).
 * When hidden_h is non-NULL:
 *   - Skips FP32→FP16 cast of hidden for dW2 matmul (already FP16)
 *
 * This eliminates ALL standalone _restore_fp32() calls from Python.
 * ================================================================ */
void cuda_ffn_backward_fp16fullcache_dev(
    const float* grad_2d, const float* x_2d,
    const void* hidden_h,       /* FP16 hidden — used directly for dW2 */
    const void* hidden_pre_h,   /* FP16 hidden_pre — cast to FP32 inline for DGELU */
    const void* W2_fp16, const void* W1_fp16,
    float* dW2, float* db2, float* dW1, float* db1,
    float* d_hidden_pre_buf, float* grad_x_buf,
    int BS, int D, int d_ff,
    const void* x_2d_h_opt,     /* nullable: FP16 x_2d from LN dual-output */
    float* hidden_pre_aux_buf   /* BS*d_ff FP32 scratch for the DGELU AUX; must not alias d_hidden_pre_buf */
) {
    ensure_cublas();
    ensure_cublaslt();

    int grad_size = BS * D;
    int dhp_size = BS * d_ff;
    __half* ws2 = _get_fp16_ws2(grad_size > dhp_size ? grad_size : dhp_size);

    /* --- Phase 1: grad_2d cached in ws2 --- */
    __half* grad_2d_h = ws2;
    {
        int g = (grad_size + BLOCK_SIZE - 1) / BLOCK_SIZE;
        fp32_to_fp16_kernel<<<g, BLOCK_SIZE, 0, _stream>>>(grad_2d, grad_2d_h, grad_size);
    }

    /* 1. dW2 += hidden^T @ grad_2d — hidden_h is already FP16 */
    {
        float alpha = 1.0f, beta = 1.0f;
        CUBLAS_CHECK(cublasGemmEx(cublas_handle,
            CUBLAS_OP_N, CUBLAS_OP_T, D, d_ff, BS, &alpha,
            grad_2d_h, CUDA_R_16F, D,
            (const __half*)hidden_h, CUDA_R_16F, d_ff,
            &beta,
            dW2, CUDA_R_32F, D,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    /* 2. db2 += sum(grad_2d, axis=0) */
    cuda_sum_axis01_dev(grad_2d, db2, BS, D);

    /* 2b. Restore hidden_pre: cast FP16→FP32 into the separate AUX scratch buffer
     * (never into d_hidden_pre_buf: that is the DGELU matmul output) */
    {
        int g = (dhp_size + BLOCK_SIZE - 1) / BLOCK_SIZE;
        fp16_to_fp32_kernel<<<g, BLOCK_SIZE, 0, _stream>>>(
            (const __half*)hidden_pre_h, hidden_pre_aux_buf, dhp_size);
    }

    /* 3. d_hidden_pre = (grad_2d @ W2^T) * GELU'(hidden_pre) — uses restored FP32 */
    {
        cublasLtMatmulDesc_t matmulDesc;
        cublasLtMatrixLayout_t layoutA, layoutB, layoutC;
        float alpha = 1.0f, beta = 0.0f;

        CUBLASLT_CHECK(cublasLtMatmulDescCreate(&matmulDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
        CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_DGELU;
        CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
        /* Point AUX to the restored FP32 hidden_pre (separate from output C/D) */
        const float* aux_ptr = hidden_pre_aux_buf;
        CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, &aux_ptr, sizeof(aux_ptr)));
        int64_t aux_ld = (int64_t)d_ff;
        CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, &aux_ld, sizeof(aux_ld)));

        CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutB, CUDA_R_16F, D, d_ff, D));
        CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutA, CUDA_R_16F, D, BS, D));
        CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&layoutC, CUDA_R_32F, d_ff, BS, d_ff));

        cublasLtMatmulAlgo_t* algo3 = _get_algo(matmulDesc, layoutB, layoutA, layoutC,
            (const __half*)W2_fp16, grad_2d_h, d_hidden_pre_buf, &alpha, &beta,
            BS, d_ff, D, CUBLAS_OP_T, CUBLAS_OP_N, (int)CUBLASLT_EPILOGUE_DGELU);

        CUBLASLT_CHECK(cublasLtMatmul(cublaslt_handle, matmulDesc,
            &alpha,
            (const __half*)W2_fp16, layoutB,
            grad_2d_h, layoutA,
            &beta,
            d_hidden_pre_buf, layoutC,
            d_hidden_pre_buf, layoutC,
            algo3,
            _cublas_workspace, _cublas_workspace_size,
            _stream));

        cublasLtMatmulDescDestroy(matmulDesc);
        cublasLtMatrixLayoutDestroy(layoutA);
        cublasLtMatrixLayoutDestroy(layoutB);
        cublasLtMatrixLayoutDestroy(layoutC);
    }

    /* --- Phase 2: d_hidden_pre_buf cached in ws2 --- */
    __half* dhp_h = ws2;
    {
        int g = (dhp_size + BLOCK_SIZE - 1) / BLOCK_SIZE;
        fp32_to_fp16_kernel<<<g, BLOCK_SIZE, 0, _stream>>>(d_hidden_pre_buf, dhp_h, dhp_size);
    }

    /* 4. dW1 += x_2d^T @ d_hidden_pre — use cached x_2d_h if available */
    {
        __half* x_h;
        if (x_2d_h_opt) {
            x_h = (__half*)x_2d_h_opt;  /* skip cast — already FP16 */
        } else {
            x_h = _get_fp16_ws(BS * D);
            int g = (BS * D + BLOCK_SIZE - 1) / BLOCK_SIZE;
            fp32_to_fp16_kernel<<<g, BLOCK_SIZE, 0, _stream>>>(x_2d, x_h, BS * D);
        }
        float alpha = 1.0f, beta = 1.0f;
        CUBLAS_CHECK(cublasGemmEx(cublas_handle,
            CUBLAS_OP_N, CUBLAS_OP_T, d_ff, D, BS, &alpha,
            dhp_h, CUDA_R_16F, d_ff,
            x_h, CUDA_R_16F, D,
            &beta,
            dW1, CUDA_R_32F, d_ff,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    /* 5. db1 += sum(d_hidden_pre, axis=0) */
    cuda_sum_axis01_dev(d_hidden_pre_buf, db1, BS, d_ff);

    /* 6. grad_x = d_hidden_pre @ W1^T — use dhp_h from ws2 */
    {
        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(cublas_handle,
            CUBLAS_OP_T, CUBLAS_OP_N, D, BS, d_ff, &alpha,
            (const __half*)W1_fp16, CUDA_R_16F, d_ff,
            dhp_h, CUDA_R_16F, d_ff,
            &beta,
            grad_x_buf, CUDA_R_32F, D,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
}

/* ================================================================
 * FP16 Attention Workspace — persistent buffers for cast-once-reuse-many
 *
 * Stores FP16 copies of Q, K, V, probs, d_attn_out, dScores so that
 * the 8 batched attention matmuls (fwd+bwd) each avoid redundant casts.
 * Reduces kernel launches by ~10 per layer (120 total for 12 layers).
 * ================================================================ */
static __half* _attn_fp16_ws = NULL;
static size_t  _attn_fp16_ws_halfs = 0;

static __half* _get_attn_fp16_ws(size_t n_halfs) {
    if (n_halfs > _attn_fp16_ws_halfs) {
        if (_attn_fp16_ws) cudaFree(_attn_fp16_ws);
        size_t chunk = 8 * 1024 * 1024;
        size_t alloc = ((n_halfs + chunk - 1) / chunk) * chunk;
        CUDA_CHECK(cudaMalloc(&_attn_fp16_ws, alloc * sizeof(__half)));
        _attn_fp16_ws_halfs = alloc;
    }
    return _attn_fp16_ws;
}

/* Helper: cast FP32 → FP16 into a specific destination buffer */
static void _cast_to_fp16(const float* src, __half* dst, int n) {
    int g = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    fp32_to_fp16_kernel<<<g, BLOCK_SIZE, 0, _stream>>>(src, dst, n);
}

/* Helper: native FP16 batched matmul (no casts — inputs already FP16)
 * C(FP32) = alpha * A_h @ B_h^T  where A_h(batch,M,K) B_h(batch,N,K) */
static void _batched_fp16_native_nt(const __half* Ah, const __half* Bh, float* C,
                                      int batch, int M, int K, int N, float alpha) {
    float beta = 0.0f;
    long long sA = (long long)M * K, sB = (long long)N * K, sC = (long long)M * N;
    CUBLAS_CHECK(cublasGemmStridedBatchedEx(cublas_handle,
        CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
        Bh, CUDA_R_16F, K, sB,
        Ah, CUDA_R_16F, K, sA,
        &beta, C, CUDA_R_32F, N, sC,
        batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

/* C(FP32) = alpha * A_h @ B_h  (NN) */
static void _batched_fp16_native_nn(const __half* Ah, const __half* Bh, float* C,
                                      int batch, int M, int K, int N, float alpha) {
    float beta = 0.0f;
    long long sA = (long long)M * K, sB = (long long)K * N, sC = (long long)M * N;
    CUBLAS_CHECK(cublasGemmStridedBatchedEx(cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
        Bh, CUDA_R_16F, N, sB,
        Ah, CUDA_R_16F, K, sA,
        &beta, C, CUDA_R_32F, N, sC,
        batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

/* C(FP32) = alpha * A_h^T @ B_h  (TN) */
static void _batched_fp16_native_tn(const __half* Ah, const __half* Bh, float* C,
                                      int batch, int M, int K, int N, float alpha) {
    float beta = 0.0f;
    long long sA = (long long)K * M, sB = (long long)K * N, sC = (long long)M * N;
    CUBLAS_CHECK(cublasGemmStridedBatchedEx(cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_T, N, M, K, &alpha,
        Bh, CUDA_R_16F, N, sB,
        Ah, CUDA_R_16F, M, sA,
        &beta, C, CUDA_R_32F, N, sC,
        batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

/* ================================================================
 * Fused Attention Forward — single C call replaces 7 Python dispatches
 *
 * Uses FP16 attention workspace: Q/K/V cast once, reused for all matmuls.
 * Layout in _attn_fp16_ws: [Q_h | K_h | V_h | probs_h]
 *   Q_h, K_h, V_h: BH*S*dk halfs each
 *   probs_h: BH*S*S halfs
 *
 * Caller allocates output + cache buffers and temp buffers.
 */
void cuda_attention_forward_dev(
    const float* x_2d,
    const void* W_qkv_fp16, const float* b_qkv,
    const void* W_o_fp16, const float* b_o,
    /* Outputs (cached for backward): */
    float* qkv_2d, float* Q_heads, float* K_heads, float* V_heads,
    float* probs, float* merged, float* output,
    /* Temp buffers: */
    float* scores_buf, float* attn_out_buf,
    int B, int S, int H, int dk, float scale,
    /* Optional: doc_ids for packed sequence masking (NULL = standard causal) */
    const int* doc_ids
) {
    int D = H * dk;
    int BS = B * S;
    int BH = B * H;
    int qkv_h_size = BH * S * dk;  /* per Q/K/V */
    int probs_h_size = BH * S * S;

    /* Allocate FP16 workspace: Q_h + K_h + V_h + probs_h */
    size_t total_fp16 = (size_t)3 * qkv_h_size + probs_h_size;
    __half* ws = _get_attn_fp16_ws(total_fp16);
    __half* Q_h = ws;
    __half* K_h = ws + qkv_h_size;
    __half* V_h = ws + 2 * qkv_h_size;
    __half* probs_h = ws + 3 * qkv_h_size;

    /* 1. QKV projection: qkv_2d = x_2d @ W_qkv + b_qkv */
    cuda_matmul_bias_fp16mix_dev(x_2d, W_qkv_fp16, b_qkv, qkv_2d, BS, D, 3 * D);

    /* 2. Split + transpose: (BS, 3D) → Q/K/V (B,H,S,dk) */
    cuda_split_qkv_transpose_dev(qkv_2d, Q_heads, K_heads, V_heads, B, S, H, dk);

    /* 2b. Cast Q/K/V to FP16 once — reused for steps 3, 5, and backward */
    _cast_to_fp16(Q_heads, Q_h, qkv_h_size);
    _cast_to_fp16(K_heads, K_h, qkv_h_size);
    _cast_to_fp16(V_heads, V_h, qkv_h_size);

    /* 3. Scores = scale * (Q_h @ K_h^T) → (BH, S, S) — native FP16, no cast */
    ensure_cublas();
    _batched_fp16_native_nt(Q_h, K_h, scores_buf, BH, S, dk, S, scale);

    /* 4. Causal softmax: scores → probs (packed or standard) */
    if (doc_ids != NULL) {
        cuda_packed_causal_softmax_dev(scores_buf, probs, doc_ids, BH * S, S, H);
    } else {
        cuda_causal_softmax_dev(scores_buf, probs, BH * S, S);
    }

    /* 4b. Cast probs to FP16 — reused in step 5 and backward */
    _cast_to_fp16(probs, probs_h, probs_h_size);

    /* 5. Attn_out = probs_h @ V_h → (BH, S, dk) — native FP16, no cast */
    _batched_fp16_native_nn(probs_h, V_h, attn_out_buf, BH, S, S, dk, 1.0f);

    /* 6. Merge heads: transpose (B,H,S,dk) → (B,S,H,dk) = (BS, D) */
    cuda_transpose_0213_dev(attn_out_buf, merged, B, H, S, dk);

    /* 7. Output projection: output = merged @ W_o + b_o */
    cuda_matmul_bias_fp16mix_dev(merged, W_o_fp16, b_o, output, BS, D, D);
}

/* ================================================================
 * Fused FFN Forward — single C call replaces 2 Python dispatches
 *
 * Operations:
 *   1. hidden = GELU(normed @ W1 + b1)  (cublasLt GELU_AUX epilogue)
 *   2. output = hidden @ W2 + b2  (cublasLt bias epilogue)
 */
void cuda_ffn_forward_dev(
    const float* normed_2d,
    const void* W1_fp16, const float* b1,
    const void* W2_fp16, const float* b2,
    float* output, float* hidden, float* hidden_pre,
    int BS, int D, int d_ff
) {
    /* 1. hidden = GELU(normed @ W1 + b1) — writes both hidden and hidden_pre */
    cuda_matmul_bias_gelu_fp16mix_dev(normed_2d, W1_fp16, b1, hidden, hidden_pre, BS, D, d_ff);

    /* 2. output = hidden @ W2 + b2 */
    cuda_matmul_bias_fp16mix_dev(hidden, W2_fp16, b2, output, BS, d_ff, D);
}

/* FFN Forward with FP16 hidden cache — casts hidden to FP16 for:
 * (a) step 2 matmul (fp16native, same cost as fp16mix internal cast)
 * (b) backward reuse (eliminates BS×d_ff cast per layer in backward)
 * hidden_h_out: caller-provided FP16 buffer (BS × d_ff halfs). */
void cuda_ffn_forward_fp16hcache_dev(
    const float* normed_2d,
    const void* W1_fp16, const float* b1,
    const void* W2_fp16, const float* b2,
    float* output, float* hidden, float* hidden_pre,
    int BS, int D, int d_ff,
    void* hidden_h_out   /* FP16 buffer for cached hidden */
) {
    /* 1. hidden = GELU(normed @ W1 + b1) */
    cuda_matmul_bias_gelu_fp16mix_dev(normed_2d, W1_fp16, b1, hidden, hidden_pre, BS, D, d_ff);

    /* 1b. Cast hidden to FP16 into persistent cache */
    int n = BS * d_ff;
    int g = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    fp32_to_fp16_kernel<<<g, BLOCK_SIZE, 0, _stream>>>(hidden, (__half*)hidden_h_out, n);

    /* 2. output = hidden_h @ W2 + b2 — fp16native (skip internal cast) */
    cuda_matmul_bias_fp16native_dev(hidden_h_out, W2_fp16, b2, output, BS, d_ff, D);
}

/* Same but with FP16 input from LayerNorm dual-output */
void cuda_ffn_forward_fp16in_fp16hcache_dev(
    const void* normed_2d_h,  /* FP16 input */
    const void* W1_fp16, const float* b1,
    const void* W2_fp16, const float* b2,
    float* output, float* hidden, float* hidden_pre,
    int BS, int D, int d_ff,
    void* hidden_h_out   /* FP16 buffer for cached hidden */
) {
    /* 1. hidden = GELU(normed_h @ W1 + b1) — normed already FP16 */
    cuda_matmul_bias_gelu_fp16native_dev(normed_2d_h, W1_fp16, b1, hidden, hidden_pre, BS, D, d_ff);

    /* 1b. Cast hidden to FP16 into persistent cache */
    int n = BS * d_ff;
    int g = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    fp32_to_fp16_kernel<<<g, BLOCK_SIZE, 0, _stream>>>(hidden, (__half*)hidden_h_out, n);

    /* 2. output = hidden_h @ W2 + b2 — fp16native */
    cuda_matmul_bias_fp16native_dev(hidden_h_out, W2_fp16, b2, output, BS, d_ff, D);
}

/* FFN Forward with FULL FP16 cache — casts BOTH hidden and hidden_pre to FP16.
 * Eliminates all standalone _cache_fp16() calls from Python.
 * hidden_h_out:     FP16 buffer for hidden     (BS × d_ff × 2 bytes)
 * hidden_pre_h_out: FP16 buffer for hidden_pre (BS × d_ff × 2 bytes)
 * FP32 hidden and hidden_pre are written to caller buffers but can be freed
 * immediately since only FP16 versions are needed for backward cache. */
void cuda_ffn_forward_fp16fullcache_dev(
    const float* normed_2d,
    const void* W1_fp16, const float* b1,
    const void* W2_fp16, const float* b2,
    float* output, float* hidden, float* hidden_pre,
    int BS, int D, int d_ff,
    void* hidden_h_out,      /* FP16 buffer for cached hidden */
    void* hidden_pre_h_out   /* FP16 buffer for cached hidden_pre */
) {
    /* 1. hidden = GELU(normed @ W1 + b1) — writes both hidden and hidden_pre */
    cuda_matmul_bias_gelu_fp16mix_dev(normed_2d, W1_fp16, b1, hidden, hidden_pre, BS, D, d_ff);

    /* 1b. Cast hidden + hidden_pre to FP16 in one sequence (back-to-back, no sync needed) */
    int n = BS * d_ff;
    int g = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    fp32_to_fp16_kernel<<<g, BLOCK_SIZE, 0, _stream>>>(hidden, (__half*)hidden_h_out, n);
    fp32_to_fp16_kernel<<<g, BLOCK_SIZE, 0, _stream>>>(hidden_pre, (__half*)hidden_pre_h_out, n);

    /* 2. output = hidden_h @ W2 + b2 — fp16native (skip internal cast) */
    cuda_matmul_bias_fp16native_dev(hidden_h_out, W2_fp16, b2, output, BS, d_ff, D);
}

/* Same but with FP16 input from LayerNorm dual-output */
void cuda_ffn_forward_fp16in_fp16fullcache_dev(
    const void* normed_2d_h,  /* FP16 input */
    const void* W1_fp16, const float* b1,
    const void* W2_fp16, const float* b2,
    float* output, float* hidden, float* hidden_pre,
    int BS, int D, int d_ff,
    void* hidden_h_out,      /* FP16 buffer for cached hidden */
    void* hidden_pre_h_out   /* FP16 buffer for cached hidden_pre */
) {
    /* 1. hidden = GELU(normed_h @ W1 + b1) — normed already FP16 */
    cuda_matmul_bias_gelu_fp16native_dev(normed_2d_h, W1_fp16, b1, hidden, hidden_pre, BS, D, d_ff);

    /* 1b. Cast hidden + hidden_pre to FP16 */
    int n = BS * d_ff;
    int g = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    fp32_to_fp16_kernel<<<g, BLOCK_SIZE, 0, _stream>>>(hidden, (__half*)hidden_h_out, n);
    fp32_to_fp16_kernel<<<g, BLOCK_SIZE, 0, _stream>>>(hidden_pre, (__half*)hidden_pre_h_out, n);

    /* 2. output = hidden_h @ W2 + b2 — fp16native */
    cuda_matmul_bias_fp16native_dev(hidden_h_out, W2_fp16, b2, output, BS, d_ff, D);
}

/* ================================================================
 * FP16-native Attention Forward — x_2d_h is already FP16 (from LN FP16 output)
 * Eliminates _cast_A_only_fp16 in the QKV projection matmul.
 * ================================================================ */
void cuda_attention_forward_fp16in_dev(
    const void* x_2d_h,       /* FP16 input from LayerNorm FP16 output */
    const void* W_qkv_fp16, const float* b_qkv,
    const void* W_o_fp16, const float* b_o,
    float* qkv_2d, float* Q_heads, float* K_heads, float* V_heads,
    float* probs, float* merged, float* output,
    float* scores_buf, float* attn_out_buf,
    int B, int S, int H, int dk, float scale,
    const int* doc_ids
) {
    int D = H * dk;
    int BS = B * S;
    int BH = B * H;
    int qkv_h_size = BH * S * dk;
    int probs_h_size = BH * S * S;

    size_t total_fp16 = (size_t)3 * qkv_h_size + probs_h_size;
    __half* ws = _get_attn_fp16_ws(total_fp16);
    __half* Q_h = ws;
    __half* K_h = ws + qkv_h_size;
    __half* V_h = ws + 2 * qkv_h_size;
    __half* probs_h = ws + 3 * qkv_h_size;

    /* 1. QKV projection: x_2d_h already FP16 — no cast needed */
    cuda_matmul_bias_fp16native_dev(x_2d_h, W_qkv_fp16, b_qkv, qkv_2d, BS, D, 3 * D);

    /* 2. Split + transpose */
    cuda_split_qkv_transpose_dev(qkv_2d, Q_heads, K_heads, V_heads, B, S, H, dk);

    /* 2b. Cast Q/K/V to FP16 */
    _cast_to_fp16(Q_heads, Q_h, qkv_h_size);
    _cast_to_fp16(K_heads, K_h, qkv_h_size);
    _cast_to_fp16(V_heads, V_h, qkv_h_size);

    /* 3. Scores */
    ensure_cublas();
    _batched_fp16_native_nt(Q_h, K_h, scores_buf, BH, S, dk, S, scale);

    /* 4. Causal softmax */
    if (doc_ids != NULL) {
        cuda_packed_causal_softmax_dev(scores_buf, probs, doc_ids, BH * S, S, H);
    } else {
        cuda_causal_softmax_dev(scores_buf, probs, BH * S, S);
    }

    /* 4b. Cast probs to FP16 */
    _cast_to_fp16(probs, probs_h, probs_h_size);

    /* 5. Attn_out = probs_h @ V_h */
    _batched_fp16_native_nn(probs_h, V_h, attn_out_buf, BH, S, S, dk, 1.0f);

    /* 6. Merge heads */
    cuda_transpose_0213_dev(attn_out_buf, merged, B, H, S, dk);

    /* 7. Output projection — merged is FP32, still needs cast */
    cuda_matmul_bias_fp16mix_dev(merged, W_o_fp16, b_o, output, BS, D, D);
}

/* ================================================================
 * FP16-native FFN Forward — normed_2d_h is already FP16
 * Eliminates _cast_A_only_fp16 in the first matmul (normed @ W1).
 * ================================================================ */
void cuda_ffn_forward_fp16in_dev(
    const void* normed_2d_h,  /* FP16 input from LayerNorm FP16 output */
    const void* W1_fp16, const float* b1,
    const void* W2_fp16, const float* b2,
    float* output, float* hidden, float* hidden_pre,
    int BS, int D, int d_ff
) {
    /* 1. hidden = GELU(normed_h @ W1 + b1) — normed already FP16 */
    cuda_matmul_bias_gelu_fp16native_dev(normed_2d_h, W1_fp16, b1, hidden, hidden_pre, BS, D, d_ff);

    /* 2. output = hidden @ W2 + b2 — hidden is FP32 output, still needs cast */
    cuda_matmul_bias_fp16mix_dev(hidden, W2_fp16, b2, output, BS, d_ff, D);
}

/* ================================================================
 * Fused Attention Backward — single C call replaces 13 Python dispatches
 *
 * Inputs (all device pointers):
 *   grad_2d:   (BS, D)   — gradient from residual
 *   x_2d:      (BS, D)   — input to attention (for dW_qkv)
 *   W_o_fp16:  (D, D)    — output projection weight (FP16)
 *   W_qkv_fp16:(D, 3D)   — QKV projection weight (FP16)
 *   probs:     (BH, S, S)— attention probabilities
 *   Q_3d:      (BH, S, dk)
 *   K_3d:      (BH, S, dk)
 *   V_3d:      (BH, S, dk)
 *
 * Outputs (accumulated):
 *   dW_o:      (D, D)    — += merged^T @ grad_2d
 *   db_o:      (D,)      — += sum(grad_2d)
 *   dW_qkv:    (D, 3D)   — += x_2d^T @ dqkv_2d
 *   db_qkv:    (3D,)     — += sum(dqkv_2d)
 *
 * Outputs (written):
 *   grad_x_buf:(BS, D)   — dqkv @ W_qkv^T
 *
 * Temporary buffers (pre-allocated by caller):
 *   d_merged_buf:  (BS, D)
 *   d_attn_out_buf:(BH, S, dk) = (BS, D) same size
 *   dV_buf:        (BH, S, dk)
 *   dP_buf:        (BH, S, S)
 *   dQ_buf:        (BH, S, dk)
 *   dK_buf:        (BH, S, dk)
 *   dqkv_buf:      (BS, 3D)
 *
 * merged_4d: (B, S, H, dk) — the merged attention output (for dW_o gradient)
 */
void cuda_attention_backward_dev(
    const float* grad_2d, const float* x_2d, const float* merged_2d,
    const void* W_o_fp16, const void* W_qkv_fp16,
    const float* probs, const float* Q_3d, const float* K_3d, const float* V_3d,
    float* dW_o, float* db_o, float* dW_qkv, float* db_qkv,
    float* grad_x_buf,
    float* d_merged_buf, float* d_attn_out_buf,
    float* dV_buf, float* dP_buf, float* dQ_buf, float* dK_buf, float* dqkv_buf,
    int B, int S, int H, int dk, float scale
) {
    int D = H * dk;
    int BS = B * S;
    int BH = B * H;
    int qkv_h_size = BH * S * dk;
    int probs_h_size = BH * S * S;

    /* FP16 attention workspace for backward: cast once, reuse for all matmuls.
     * Layout: [Q_h | K_h | V_h | probs_h | dO_h | dScores_h]
     * Must re-cast from FP32 since forward's FP16 data was overwritten by later layers. */
    size_t total_fp16 = (size_t)3 * qkv_h_size + probs_h_size + qkv_h_size + probs_h_size;
    __half* ws = _get_attn_fp16_ws(total_fp16);
    __half* Q_h = ws;
    __half* K_h = ws + qkv_h_size;
    __half* V_h = ws + 2 * qkv_h_size;
    __half* probs_h = ws + 3 * qkv_h_size;
    __half* dO_h = ws + 3 * qkv_h_size + probs_h_size;
    __half* dScores_h = ws + 4 * qkv_h_size + probs_h_size;

    /* Cast Q/K/V/probs to FP16 once for all backward matmuls */
    _cast_to_fp16(Q_3d, Q_h, qkv_h_size);
    _cast_to_fp16(K_3d, K_h, qkv_h_size);
    _cast_to_fp16(V_3d, V_h, qkv_h_size);
    _cast_to_fp16(probs, probs_h, probs_h_size);

    ensure_cublas();

    /* Cache grad_2d FP16 cast in ws2 — reused for steps 1 and 3 */
    int grad_size = BS * D;
    __half* ws2 = _get_fp16_ws2(grad_size > BS * 3 * D ? grad_size : BS * 3 * D);
    __half* grad_2d_h = ws2;
    {
        int g = (grad_size + BLOCK_SIZE - 1) / BLOCK_SIZE;
        fp32_to_fp16_kernel<<<g, BLOCK_SIZE, 0, _stream>>>(grad_2d, grad_2d_h, grad_size);
    }

    /* 1. dW_o += merged^T @ grad_2d — cast merged into ws1, use grad_2d_h from ws2 */
    {
        __half* merged_h = _get_fp16_ws(BS * D);
        int g = (BS * D + BLOCK_SIZE - 1) / BLOCK_SIZE;
        fp32_to_fp16_kernel<<<g, BLOCK_SIZE, 0, _stream>>>(merged_2d, merged_h, BS * D);
        float alpha = 1.0f, beta = 1.0f;
        CUBLAS_CHECK(cublasGemmEx(cublas_handle,
            CUBLAS_OP_N, CUBLAS_OP_T, D, D, BS, &alpha,
            grad_2d_h, CUDA_R_16F, D,
            merged_h, CUDA_R_16F, D,
            &beta,
            dW_o, CUDA_R_32F, D,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    /* 2. db_o += sum(grad_2d, axis=0) */
    cuda_sum_axis01_dev(grad_2d, db_o, BS, D);

    /* 3. d_merged = grad_2d @ W_o^T — use grad_2d_h from ws2, no re-cast */
    {
        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(cublas_handle,
            CUBLAS_OP_T, CUBLAS_OP_N, D, BS, D, &alpha,
            (const __half*)W_o_fp16, CUDA_R_16F, D,
            grad_2d_h, CUDA_R_16F, D,
            &beta,
            d_merged_buf, CUDA_R_32F, D,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    /* 4. d_attn_out = transpose_0213(d_merged as (B,S,H,dk)) → (B,H,S,dk) */
    cuda_transpose_0213_dev(d_merged_buf, d_attn_out_buf, B, S, H, dk);

    /* 4b. Cast d_attn_out to FP16 once — reused for steps 5, 6 */
    _cast_to_fp16(d_attn_out_buf, dO_h, qkv_h_size);

    /* 5. dV = probs_h^T @ dO_h → (BH, S, dk) — native FP16, no cast */
    _batched_fp16_native_tn(probs_h, dO_h, dV_buf, BH, S, S, dk, 1.0f);

    /* 6. dP = dO_h @ V_h^T → (BH, S, S) — native FP16, no cast */
    _batched_fp16_native_nt(dO_h, V_h, dP_buf, BH, S, dk, S, 1.0f);

    /* 7. dScores = softmax_backward(dP, probs) — writes in-place to dP_buf */
    cuda_softmax_backward_dev(dP_buf, probs, dP_buf, BH * S, S);

    /* 7b. Cast dScores to FP16 once — reused for steps 8, 9 */
    _cast_to_fp16(dP_buf, dScores_h, probs_h_size);

    /* 8. dQ = scale * (dScores_h @ K_h) → (BH, S, dk) — native FP16, no cast */
    _batched_fp16_native_nn(dScores_h, K_h, dQ_buf, BH, S, S, dk, scale);

    /* 9. dK = scale * (dScores_h^T @ Q_h) → (BH, S, dk) — native FP16, no cast */
    _batched_fp16_native_tn(dScores_h, Q_h, dK_buf, BH, S, S, dk, scale);

    /* 10. Fused transpose+concat: dQ/dK/dV (B,H,S,dk) → dqkv (BS, 3D) */
    cuda_transpose_concat_qkv_dev(dQ_buf, dK_buf, dV_buf, dqkv_buf, B, S, H, dk);

    /* Cache dqkv_buf FP16 cast in ws2 — reused for steps 11 and 13 */
    __half* dqkv_h = ws2;
    {
        int dqkv_size = BS * 3 * D;
        int g = (dqkv_size + BLOCK_SIZE - 1) / BLOCK_SIZE;
        fp32_to_fp16_kernel<<<g, BLOCK_SIZE, 0, _stream>>>(dqkv_buf, dqkv_h, dqkv_size);
    }

    /* 11. dW_qkv += x_2d^T @ dqkv — cast x_2d into ws1, use dqkv_h from ws2 */
    {
        __half* x_h = _get_fp16_ws(BS * D);
        int g = (BS * D + BLOCK_SIZE - 1) / BLOCK_SIZE;
        fp32_to_fp16_kernel<<<g, BLOCK_SIZE, 0, _stream>>>(x_2d, x_h, BS * D);
        float alpha = 1.0f, beta = 1.0f;
        CUBLAS_CHECK(cublasGemmEx(cublas_handle,
            CUBLAS_OP_N, CUBLAS_OP_T, 3 * D, D, BS, &alpha,
            dqkv_h, CUDA_R_16F, 3 * D,
            x_h, CUDA_R_16F, D,
            &beta,
            dW_qkv, CUDA_R_32F, 3 * D,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    /* 12. db_qkv += sum(dqkv_2d, axis=0) */
    cuda_sum_axis01_dev(dqkv_buf, db_qkv, BS, 3 * D);

    /* 13. grad_x = dqkv @ W_qkv^T — use dqkv_h from ws2, no re-cast */
    {
        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(cublas_handle,
            CUBLAS_OP_T, CUBLAS_OP_N, D, BS, 3 * D, &alpha,
            (const __half*)W_qkv_fp16, CUDA_R_16F, 3 * D,
            dqkv_h, CUDA_R_16F, 3 * D,
            &beta,
            grad_x_buf, CUDA_R_32F, D,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
}

/* ================================================================
 * Attention Backward with FP16-cached forward activations
 *
 * Same as cuda_attention_backward_dev but accepts optional pre-cast
 * FP16 pointers for activations already available from forward.
 *
 * x_2d_h_opt:    FP16 of x_2d (normed1 from dual-output LN)
 * merged_2d_h_opt: FP16 of merged_2d (from attention forward cache)
 *
 * Either can be NULL to fall back to casting from FP32.
 * ================================================================ */
void cuda_attention_backward_fp16cache_dev(
    const float* grad_2d, const float* x_2d, const float* merged_2d,
    const void* W_o_fp16, const void* W_qkv_fp16,
    const float* probs, const float* Q_3d, const float* K_3d, const float* V_3d,
    float* dW_o, float* db_o, float* dW_qkv, float* db_qkv,
    float* grad_x_buf,
    float* d_merged_buf, float* d_attn_out_buf,
    float* dV_buf, float* dP_buf, float* dQ_buf, float* dK_buf, float* dqkv_buf,
    int B, int S, int H, int dk, float scale,
    const void* x_2d_h_opt,       /* nullable: FP16 x_2d from LN dual-output */
    const void* merged_2d_h_opt   /* nullable: FP16 merged from attn forward */
) {
    int D = H * dk;
    int BS = B * S;
    int BH = B * H;
    int qkv_h_size = BH * S * dk;
    int probs_h_size = BH * S * S;

    /* FP16 attention workspace: cast Q/K/V/probs once for all backward matmuls */
    size_t total_fp16 = (size_t)3 * qkv_h_size + probs_h_size + qkv_h_size + probs_h_size;
    __half* ws = _get_attn_fp16_ws(total_fp16);
    __half* Q_h = ws;
    __half* K_h = ws + qkv_h_size;
    __half* V_h = ws + 2 * qkv_h_size;
    __half* probs_h = ws + 3 * qkv_h_size;
    __half* dO_h = ws + 3 * qkv_h_size + probs_h_size;
    __half* dScores_h = ws + 4 * qkv_h_size + probs_h_size;

    /* Cast Q/K/V/probs to FP16 once */
    _cast_to_fp16(Q_3d, Q_h, qkv_h_size);
    _cast_to_fp16(K_3d, K_h, qkv_h_size);
    _cast_to_fp16(V_3d, V_h, qkv_h_size);
    _cast_to_fp16(probs, probs_h, probs_h_size);

    ensure_cublas();

    /* Cache grad_2d FP16 in ws2 — reused for steps 1 and 3 */
    int grad_size = BS * D;
    __half* ws2 = _get_fp16_ws2(grad_size > BS * 3 * D ? grad_size : BS * 3 * D);
    __half* grad_2d_h = ws2;
    {
        int g = (grad_size + BLOCK_SIZE - 1) / BLOCK_SIZE;
        fp32_to_fp16_kernel<<<g, BLOCK_SIZE, 0, _stream>>>(grad_2d, grad_2d_h, grad_size);
    }

    /* 1. dW_o += merged^T @ grad_2d — use cached merged_h if available */
    {
        __half* merged_h;
        if (merged_2d_h_opt) {
            merged_h = (__half*)merged_2d_h_opt;  /* skip cast */
        } else {
            merged_h = _get_fp16_ws(BS * D);
            int g = (BS * D + BLOCK_SIZE - 1) / BLOCK_SIZE;
            fp32_to_fp16_kernel<<<g, BLOCK_SIZE, 0, _stream>>>(merged_2d, merged_h, BS * D);
        }
        float alpha = 1.0f, beta = 1.0f;
        CUBLAS_CHECK(cublasGemmEx(cublas_handle,
            CUBLAS_OP_N, CUBLAS_OP_T, D, D, BS, &alpha,
            grad_2d_h, CUDA_R_16F, D,
            merged_h, CUDA_R_16F, D,
            &beta,
            dW_o, CUDA_R_32F, D,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    /* 2. db_o += sum(grad_2d, axis=0) */
    cuda_sum_axis01_dev(grad_2d, db_o, BS, D);

    /* 3. d_merged = grad_2d @ W_o^T — use grad_2d_h from ws2 */
    {
        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(cublas_handle,
            CUBLAS_OP_T, CUBLAS_OP_N, D, BS, D, &alpha,
            (const __half*)W_o_fp16, CUDA_R_16F, D,
            grad_2d_h, CUDA_R_16F, D,
            &beta,
            d_merged_buf, CUDA_R_32F, D,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    /* 4. d_attn_out = transpose_0213(d_merged as (B,S,H,dk)) → (B,H,S,dk) */
    cuda_transpose_0213_dev(d_merged_buf, d_attn_out_buf, B, S, H, dk);

    /* 4b. Cast d_attn_out to FP16 once — reused for steps 5, 6 */
    _cast_to_fp16(d_attn_out_buf, dO_h, qkv_h_size);

    /* 5. dV = probs_h^T @ dO_h → (BH, S, dk) */
    _batched_fp16_native_tn(probs_h, dO_h, dV_buf, BH, S, S, dk, 1.0f);

    /* 6. dP = dO_h @ V_h^T → (BH, S, S) */
    _batched_fp16_native_nt(dO_h, V_h, dP_buf, BH, S, dk, S, 1.0f);

    /* 7. dScores = softmax_backward(dP, probs) */
    cuda_softmax_backward_dev(dP_buf, probs, dP_buf, BH * S, S);

    /* 7b. Cast dScores to FP16 once */
    _cast_to_fp16(dP_buf, dScores_h, probs_h_size);

    /* 8. dQ = scale * (dScores_h @ K_h) */
    _batched_fp16_native_nn(dScores_h, K_h, dQ_buf, BH, S, S, dk, scale);

    /* 9. dK = scale * (dScores_h^T @ Q_h) */
    _batched_fp16_native_tn(dScores_h, Q_h, dK_buf, BH, S, S, dk, scale);

    /* 10. Fused transpose+concat: dQ/dK/dV → dqkv (BS, 3D) */
    cuda_transpose_concat_qkv_dev(dQ_buf, dK_buf, dV_buf, dqkv_buf, B, S, H, dk);

    /* Cache dqkv_buf FP16 in ws2 — reused for steps 11 and 13 */
    __half* dqkv_h = ws2;
    {
        int dqkv_size = BS * 3 * D;
        int g = (dqkv_size + BLOCK_SIZE - 1) / BLOCK_SIZE;
        fp32_to_fp16_kernel<<<g, BLOCK_SIZE, 0, _stream>>>(dqkv_buf, dqkv_h, dqkv_size);
    }

    /* 11. dW_qkv += x_2d^T @ dqkv — use cached x_2d_h if available */
    {
        __half* x_h;
        if (x_2d_h_opt) {
            x_h = (__half*)x_2d_h_opt;  /* skip cast */
        } else {
            x_h = _get_fp16_ws(BS * D);
            int g = (BS * D + BLOCK_SIZE - 1) / BLOCK_SIZE;
            fp32_to_fp16_kernel<<<g, BLOCK_SIZE, 0, _stream>>>(x_2d, x_h, BS * D);
        }
        float alpha = 1.0f, beta = 1.0f;
        CUBLAS_CHECK(cublasGemmEx(cublas_handle,
            CUBLAS_OP_N, CUBLAS_OP_T, 3 * D, D, BS, &alpha,
            dqkv_h, CUDA_R_16F, 3 * D,
            x_h, CUDA_R_16F, D,
            &beta,
            dW_qkv, CUDA_R_32F, 3 * D,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    /* 12. db_qkv += sum(dqkv_2d, axis=0) */
    cuda_sum_axis01_dev(dqkv_buf, db_qkv, BS, 3 * D);

    /* 13. grad_x = dqkv @ W_qkv^T */
    {
        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(cublas_handle,
            CUBLAS_OP_T, CUBLAS_OP_N, D, BS, 3 * D, &alpha,
            (const __half*)W_qkv_fp16, CUDA_R_16F, 3 * D,
            dqkv_h, CUDA_R_16F, 3 * D,
            &beta,
            grad_x_buf, CUDA_R_32F, D,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
}

} /* extern "C" — device-pointer API */

/* Capability marker: this library has the WMMA flash-attention forward masked-tile fix
 * (bug1). The trainer's --packing gate looks the symbol up with dlsym; it is never called. */
extern "C" int tensor_ops_cap_wmma_fwd_masked_tile(void) { return 1; }

/* ================================================================
 * Test harness — build with: nvcc -DTEST_MAIN -O3 -o cuda_test tensor_ops_cuda.cu -lcublas
 * ================================================================ */
#ifdef TEST_MAIN

#include <time.h>

static float rand_float() {
    return ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
}

static double get_time_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static void test_matmul() {
    printf("=== test_matmul (cuBLAS) ===\n");
    /* 3x2 @ 2x4 = 3x4 */
    float A[] = {1, 2, 3, 4, 5, 6};
    float B[] = {1, 2, 3, 4, 5, 6, 7, 8};
    float C[12];
    cuda_matmul_2d(A, B, C, 3, 2, 4);
    /* Expected row 0: 1*1+2*5, 1*2+2*6, 1*3+2*7, 1*4+2*8 = 11, 14, 17, 20 */
    int ok = (fabsf(C[0] - 11.0f) < 0.01f &&
              fabsf(C[1] - 14.0f) < 0.01f &&
              fabsf(C[2] - 17.0f) < 0.01f &&
              fabsf(C[3] - 20.0f) < 0.01f);
    printf("  Row 0: %.1f %.1f %.1f %.1f\n", C[0], C[1], C[2], C[3]);
    printf("  %s\n", ok ? "PASS" : "FAIL");
}

static void test_batched_matmul() {
    printf("=== test_batched_matmul ===\n");
    /* batch=2, 2x3 @ 3x2 = 2x2 */
    float A[] = {1,2,3, 4,5,6,  /* batch 0 */
                 7,8,9, 10,11,12}; /* batch 1 */
    float B[] = {1,2, 3,4, 5,6,  /* batch 0 */
                 7,8, 9,10, 11,12}; /* batch 1 */
    float C[8];
    cuda_matmul_batched(A, B, C, 2, 2, 3, 2);
    /* batch 0, row 0: 1*1+2*3+3*5 = 22, 1*2+2*4+3*6 = 28 */
    int ok = (fabsf(C[0] - 22.0f) < 0.01f && fabsf(C[1] - 28.0f) < 0.01f);
    printf("  Batch0 Row0: %.1f %.1f\n", C[0], C[1]);
    printf("  %s\n", ok ? "PASS" : "FAIL");
}

static void test_gelu() {
    printf("=== test_gelu ===\n");
    float x[] = {-2.0f, -1.0f, 0.0f, 1.0f, 2.0f};
    float out[5];
    cuda_gelu(x, out, 5);
    int ok = fabsf(out[2]) < 0.001f; /* GELU(0) = 0 */
    ok = ok && fabsf(out[3] - 0.8412f) < 0.01f; /* GELU(1) ≈ 0.8412 */
    printf("  GELU values: %.4f %.4f %.4f %.4f %.4f\n",
           out[0], out[1], out[2], out[3], out[4]);
    printf("  %s\n", ok ? "PASS" : "FAIL");
}

static void test_softmax() {
    printf("=== test_softmax ===\n");
    float logits[] = {1.0f, 2.0f, 3.0f, 1.0f, 2.0f, 3.0f};
    float out[6];
    cuda_softmax(logits, out, 2, 3);
    float sum0 = out[0] + out[1] + out[2];
    float sum1 = out[3] + out[4] + out[5];
    int ok = fabsf(sum0 - 1.0f) < 0.001f && fabsf(sum1 - 1.0f) < 0.001f;
    printf("  Row sums: %.6f %.6f\n", sum0, sum1);
    printf("  %s\n", ok ? "PASS" : "FAIL");
}

static void test_sigmoid() {
    printf("=== test_sigmoid ===\n");
    float x[] = {-10.0f, -1.0f, 0.0f, 1.0f, 10.0f};
    float out[5];
    cuda_sigmoid(x, out, 5);
    int ok = fabsf(out[2] - 0.5f) < 0.001f;
    ok = ok && out[0] < 0.001f && out[4] > 0.999f;
    printf("  Sigmoid: %.4f %.4f %.4f %.4f %.4f\n",
           out[0], out[1], out[2], out[3], out[4]);
    printf("  %s\n", ok ? "PASS" : "FAIL");
}

static void test_cross_entropy() {
    printf("=== test_cross_entropy ===\n");
    float logits[] = {1.0f, 2.0f, 3.0f,  1.0f, 2.0f, 0.5f};
    int targets[] = {2, 0};
    float grad[6];
    float loss = cuda_cross_entropy_forward(logits, targets, grad, 2, 3);
    printf("  Loss: %.4f\n", loss);
    int ok = loss > 0.0f && loss < 5.0f;
    /* Grad should sum to ~0 per row */
    float gsum0 = grad[0] + grad[1] + grad[2];
    float gsum1 = grad[3] + grad[4] + grad[5];
    ok = ok && fabsf(gsum0) < 0.001f && fabsf(gsum1) < 0.001f;
    printf("  Grad row sums: %.2e %.2e\n", gsum0, gsum1);
    printf("  %s\n", ok ? "PASS" : "FAIL");
}

static void test_layer_norm() {
    printf("=== test_layer_norm ===\n");
    float x[] = {1.0f, 2.0f, 3.0f, 4.0f,  5.0f, 6.0f, 7.0f, 8.0f};
    float gamma[] = {1.0f, 1.0f, 1.0f, 1.0f};
    float beta[] = {0.0f, 0.0f, 0.0f, 0.0f};
    float out[8], mean_out[2], rstd_out[2];
    cuda_layer_norm_forward(x, gamma, beta, out, mean_out, rstd_out, 2, 4, 1e-5f);
    int ok = fabsf(mean_out[0] - 2.5f) < 0.01f && fabsf(mean_out[1] - 6.5f) < 0.01f;
    float sum0 = out[0] + out[1] + out[2] + out[3];
    ok = ok && fabsf(sum0) < 0.01f;
    printf("  Means: %.4f %.4f, Row0 sum: %.2e\n", mean_out[0], mean_out[1], sum0);
    printf("  %s\n", ok ? "PASS" : "FAIL");
}

static void bench_matmul() {
    printf("=== bench_matmul (512x512, cuBLAS) ===\n");
    int N = 512;
    float *A = (float*)malloc(N * N * sizeof(float));
    float *B = (float*)malloc(N * N * sizeof(float));
    float *C = (float*)malloc(N * N * sizeof(float));
    srand(42);
    for (int i = 0; i < N * N; i++) { A[i] = rand_float(); B[i] = rand_float(); }

    /* Warmup */
    cuda_matmul_2d(A, B, C, N, N, N);

    int iters = 100;
    double t0 = get_time_ms();
    for (int r = 0; r < iters; r++) {
        cuda_matmul_2d(A, B, C, N, N, N);
    }
    double elapsed = get_time_ms() - t0;
    printf("  %d iterations: %.1f ms (%.3f ms/iter)\n", iters, elapsed, elapsed / iters);

    free(A); free(B); free(C);
}

static void bench_gelu() {
    printf("=== bench_gelu (1M elements) ===\n");
    int N = 1000000;
    float *x = (float*)malloc(N * sizeof(float));
    float *out = (float*)malloc(N * sizeof(float));
    srand(42);
    for (int i = 0; i < N; i++) x[i] = rand_float();

    /* Warmup */
    cuda_gelu(x, out, N);

    int iters = 100;
    double t0 = get_time_ms();
    for (int r = 0; r < iters; r++) {
        cuda_gelu(x, out, N);
    }
    double elapsed = get_time_ms() - t0;
    printf("  %d iterations: %.1f ms (%.3f ms/iter)\n", iters, elapsed, elapsed / iters);

    free(x); free(out);
}

int main() {
    int count = cuda_device_count();
    printf("CUDA devices: %d\n", count);
    if (count > 0) {
        size_t free_mem = cuda_mem_free();
        size_t total_mem = cuda_mem_total();
        printf("GPU memory: %.0f MB free / %.0f MB total\n\n",
               free_mem / 1e6, total_mem / 1e6);
    }

    test_matmul();
    test_batched_matmul();
    test_gelu();
    test_softmax();
    test_sigmoid();
    test_cross_entropy();
    test_layer_norm();

    printf("\n--- Benchmarks ---\n");
    bench_matmul();
    bench_gelu();

    printf("\nAll CUDA tests done.\n");
    return 0;
}

#endif /* TEST_MAIN */
