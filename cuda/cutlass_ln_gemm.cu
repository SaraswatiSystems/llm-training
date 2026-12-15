/*
 * cutlass_ln_gemm.cu — CUTLASS GEMM+LayerNorm+GEMM fused kernel (Level 3 fusion)
 *
 * Fuses three operations into tightly-coupled kernels:
 *   GEMM0: C0(M,N0) = A0(M,K0) @ B0(K0,N0) + bias0  [with partial LN stats in epilogue]
 *   Reduction: mean(M), rstd(M) = finalize_LN(partial_stats)
 *   GEMM1: C1(M,N1) = LN(C0)(M,N0) @ B1(N0,N1) + bias1  [LN applied in mainloop]
 *
 * Uses CUTLASS example 37 components:
 *   - EpilogueVisitorLayerNorm: partial reduction in GEMM0 epilogue
 *   - ApplyFinalReduction: lightweight full reduction kernel
 *   - GemmLayernormMainloopFusion: LN+GEMM fused in GEMM1 mainloop
 *
 * All FP16 data path (FP16 inputs, FP16 outputs, FP32 accum internally).
 * Mean/variance stored as FP16, computed in FP32.
 * Gamma/beta must be pre-cast to FP16 by the caller.
 *
 * Build:
 *   nvcc -shared -Xcompiler -fPIC -O3 -arch=sm_86 --expt-relaxed-constexpr \
 *     -I cuda/third_party/cutlass/include \
 *     -I cuda/third_party/cutlass/examples/37_gemm_layernorm_gemm_fusion \
 *     -I cuda/third_party/cutlass/examples/common \
 *     -o cutlass_ln_gemm.so cutlass_ln_gemm.cu
 */

#include <cstdio>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/util/device_memory.h"

// Example 37 headers — contain GemmLayernorm orchestration class
// (helper.h defines CUTLASS_CHECK and CUDA_CHECK)
#include "gemm_with_layernorm.h"

static cudaStream_t _ln_gemm_stream = 0;

/* ================================================================
 * Type definitions — all FP16 data path, FP32 accumulation internal
 * ================================================================ */

using ElementInput  = cutlass::half_t;
using ElementOutput = cutlass::half_t;
using ElementCompute = float;  // FP32 accumulation for numerical stability

using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::RowMajor;
using LayoutC = cutlass::layout::RowMajor;

// Epilogue: D = alpha * Accum + beta * C  (alpha=1, beta=0 for simple matmul)
// Alignment based on output element (FP16), compute in FP32
using EpilogueFunctor = cutlass::epilogue::thread::LinearCombination<
    ElementOutput,
    128 / cutlass::sizeof_bits<ElementOutput>::value,  // 8 for FP16
    ElementCompute,  // float accumulator
    ElementCompute   // float epilogue compute
>;

using ThreadblockShape = cutlass::gemm::GemmShape<128, 128, 32>;
using WarpShape        = cutlass::gemm::GemmShape<64,  64,  32>;
using InstructionShape = cutlass::gemm::GemmShape<16,   8,  16>;

static constexpr int kStages0 = 3;
static constexpr int kStages1 = 4;

// GemmLayernorm orchestrates GEMM0 + Reduction + GEMM1
using GemmLNGemm = cutlass::GemmLayernorm<
    ElementInput,   // ElementInputA0
    LayoutA,        // LayoutInputA0
    ElementInput,   // ElementInputB0
    LayoutB,        // LayoutInputB0 (RowMajor for NN layout)
    ElementOutput,  // ElementOutput (C0 and C1 output type)
    LayoutC,        // LayoutOutput (RowMajor)
    ElementCompute, // ElementCompute
    EpilogueFunctor,
    ThreadblockShape,
    WarpShape,
    InstructionShape,
    kStages0,
    kStages1,
    true            // IsShiftedVariance (reduces FP16 cancellation in variance)
>;

/* FP32→FP16 cast kernel (for gamma/beta pre-cast) */
__global__ void _cast_f32_f16(const float* __restrict__ in, __half* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(in[i]);
}

/* FP16→FP32 cast kernel (for copying FP16 outputs back to FP32 arrays) */
__global__ void _cast_f16_f32(const __half* __restrict__ in, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(in[i]);
}

/* Static workspaces for gamma/beta FP16 casts and intermediate buffers */
static __half* _ws_gamma_beta = NULL;
static size_t  _ws_gamma_beta_halfs = 0;

static __half* _get_gamma_beta_ws(size_t n_halfs) {
    if (n_halfs > _ws_gamma_beta_halfs) {
        if (_ws_gamma_beta) cudaFree(_ws_gamma_beta);
        cudaMalloc(&_ws_gamma_beta, n_halfs * sizeof(__half));
        _ws_gamma_beta_halfs = n_halfs;
    }
    return _ws_gamma_beta;
}

/* Workspace for GEMM0 output (C0), variance/mean buffers */
static __half* _ws_c0 = NULL;
static size_t  _ws_c0_halfs = 0;

static __half* _get_c0_ws(size_t n_halfs) {
    if (n_halfs > _ws_c0_halfs) {
        if (_ws_c0) cudaFree(_ws_c0);
        cudaMalloc(&_ws_c0, n_halfs * sizeof(__half));
        _ws_c0_halfs = n_halfs;
    }
    return _ws_c0;
}

static __half* _ws_var_mean = NULL;
static size_t  _ws_var_mean_halfs = 0;

static __half* _get_var_mean_ws(size_t n_halfs) {
    if (n_halfs > _ws_var_mean_halfs) {
        if (_ws_var_mean) cudaFree(_ws_var_mean);
        // Extra space: partial stats need (num_threadblocks × N0) per stat
        size_t alloc = n_halfs * 16;  // generous for partial reduction
        cudaMalloc(&_ws_var_mean, alloc * sizeof(__half));
        _ws_var_mean_halfs = alloc;
    }
    return _ws_var_mean;
}

/* ================================================================
 * C API
 * ================================================================ */
extern "C" {

void cutlass_ln_gemm_set_stream(void* stream) {
    _ln_gemm_stream = (cudaStream_t)stream;
}

/*
 * Fused GEMM0 + LayerNorm + GEMM1:
 *   C0(M,N0) = A0(M,K0) @ B0(K0,N0)  (+ bias0 via alpha/beta not used yet)
 *   normed = LayerNorm(C0, gamma, beta)
 *   C1(M,N1) = normed(M,N0) @ B1(N0,N1)  (+ bias1 via alpha/beta not used yet)
 *
 * All inputs/outputs FP16. Gamma/beta FP16.
 * C0 output is stored for backward pass cache.
 * Mean/rstd are stored for backward pass cache.
 *
 * A0: (M, K0) FP16 — input activation
 * B0: (K0, N0) FP16 — weight 0 (RowMajor)
 * B1: (N0, N1) FP16 — weight 1 (RowMajor)
 * gamma: (N0,) FP16 — LN scale
 * beta:  (N0,) FP16 — LN bias
 * C0_out: (M, N0) FP16 — GEMM0 output (cached for backward)
 * C1_out: (M, N1) FP16 — final output
 * mean_out: (M,) FP16 — LN mean (cached for backward)
 * var_out: (M,) FP16 — LN rstd (cached for backward)
 */
/* Static workspace for partial reduction buffers (variance + mean) */
static __half* _ws_partial = NULL;
static size_t  _ws_partial_halfs = 0;

static __half* _get_partial_ws(size_t n_halfs) {
    if (n_halfs > _ws_partial_halfs) {
        if (_ws_partial) cudaFree(_ws_partial);
        cudaMalloc(&_ws_partial, n_halfs * sizeof(__half));
        _ws_partial_halfs = n_halfs;
        cudaMemset(_ws_partial, 0, n_halfs * sizeof(__half));
    }
    return _ws_partial;
}

void cutlass_gemm_ln_gemm(
    const void* A0, const void* B0,
    const void* B1,
    const void* gamma, const void* beta,
    void* C0_out, void* C1_out,
    void* mean_out, void* var_out,
    int M, int K0, int N0, int N1
) {
    // For RowMajor output: LN normalizes over N0 columns.
    // GEMM0 epilogue writes partial stats: (block_num, M) for each of var/mean.
    // block_num = ceil(N0 / ThreadblockShape::kN) for the column tiling.
    // Actually for RowMajor: leading_dim_1 = N0, blocknum = ceil(N0 / kM) since
    // the swizzle tiles over the M dimension of the threadblock grid.
    int block_num = (N0 + ThreadblockShape::kM - 1) / ThreadblockShape::kM;
    size_t partial_size = (size_t)block_num * M;

    // Allocate workspace for partial var/mean (block_num × M each)
    __half* partial_ws = _get_partial_ws(partial_size * 2);
    __half* partial_var = partial_ws;
    __half* partial_mean = partial_ws + partial_size;

    cutlass::gemm::GemmCoord problem0(M, N0, K0);
    cutlass::gemm::GemmCoord problem1(M, N1, N0);

    using LayoutRM = cutlass::layout::RowMajor;
    using TensorVariance = cutlass::TensorRef<cutlass::half_t, LayoutRM>;
    using TensorMean = cutlass::TensorRef<cutlass::half_t, LayoutRM>;

    // Variance/mean buffers: shape (block_num, M), stride = M
    TensorVariance ref_var((cutlass::half_t*)partial_var, LayoutRM(M));
    TensorMean ref_mean((cutlass::half_t*)partial_mean, LayoutRM(M));

    // Gamma/beta: shape (1, N0), stride = N0 (but used as 1D vector)
    TensorVariance ref_gamma((cutlass::half_t*)gamma, LayoutRM(N0));
    TensorMean ref_beta((cutlass::half_t*)beta, LayoutRM(N0));

    typename GemmLNGemm::Arguments args(
        problem0,
        problem1,
        (ElementInput*)A0,
        (ElementInput*)B0,
        nullptr,                   // ptr_C (not used)
        (ElementOutput*)C0_out,    // ptr_D (GEMM0 output, also GEMM1 A-input after LN)
        (ElementInput*)B1,         // ptr_E (GEMM1 B-input weight, stored col-major / transposed)
        (ElementOutput*)C1_out,    // ptr_O (GEMM1 output)
        K0, N0, 0, N0, N0, N1,    // leading dimensions: ldA=K0, ldB=N0, ldC=0, ldD=N0, ldE=N0, ldO=N1
        {ElementCompute(1), ElementCompute(0)},
        ref_var,
        ref_mean,
        ref_gamma,
        ref_beta,
        nullptr
    );

    GemmLNGemm gemm_ln_gemm;
    CUTLASS_CHECK(gemm_ln_gemm.initialize(args));
    CUTLASS_CHECK(gemm_ln_gemm.run(_ln_gemm_stream));

    // After reduction, final var/mean are in partial_var[0..M-1], partial_mean[0..M-1]
    // Copy to caller's output buffers
    cudaMemcpyAsync(var_out, partial_var, M * sizeof(__half),
                    cudaMemcpyDeviceToDevice, _ln_gemm_stream);
    cudaMemcpyAsync(mean_out, partial_mean, M * sizeof(__half),
                    cudaMemcpyDeviceToDevice, _ln_gemm_stream);
}

/*
 * FP32-interface wrapper: accepts FP32 gamma/beta, FP32 outputs for C0/C1/mean/var.
 * Internally casts to/from FP16 using static workspaces.
 *
 * A0: (M, K0) FP16 — pre-cast input activation
 * B0: (K0, N0) FP16 — pre-cast weight
 * B1: (N0, N1) FP16 — pre-cast weight
 * gamma_fp32: (N0,) FP32 — LN scale
 * beta_fp32: (N0,) FP32 — LN bias
 * C0_out_fp32: (M, N0) FP32 — GEMM0 output
 * C1_out_fp32: (M, N1) FP32 — final output
 * mean_out_fp32: (M,) FP32 — LN mean
 * var_out_fp32: (M,) FP32 — LN rstd
 */
void cutlass_gemm_ln_gemm_fp32wrap(
    const void* A0, const void* B0,
    const void* B1,
    const float* gamma_fp32, const float* beta_fp32,
    float* C0_out_fp32, float* C1_out_fp32,
    float* mean_out_fp32, float* var_out_fp32,
    int M, int K0, int N0, int N1
) {
    // Cast gamma/beta FP32→FP16
    __half* gb_ws = _get_gamma_beta_ws(N0 * 2);
    __half* gamma_h = gb_ws;
    __half* beta_h = gb_ws + N0;
    int g = (N0 + 255) / 256;
    _cast_f32_f16<<<g, 256, 0, _ln_gemm_stream>>>(gamma_fp32, gamma_h, N0);
    _cast_f32_f16<<<g, 256, 0, _ln_gemm_stream>>>(beta_fp32, beta_h, N0);

    // Allocate FP16 output workspaces
    size_t c0_size = (size_t)M * N0;
    size_t c1_size = (size_t)M * N1;
    __half* c0_ws = _get_c0_ws(c0_size + c1_size);
    __half* c0_h = c0_ws;
    __half* c1_h = c0_ws + c0_size;

    // Mean/var workspace
    __half* vm_ws = _get_var_mean_ws(M * 2);
    __half* mean_h = vm_ws;
    __half* var_h = vm_ws + M;

    // Run fused kernel
    cutlass_gemm_ln_gemm(
        A0, B0, B1,
        gamma_h, beta_h,
        c0_h, c1_h,
        mean_h, var_h,
        M, K0, N0, N1
    );

    // Cast FP16 outputs → FP32
    int gc0 = ((int)c0_size + 255) / 256;
    int gc1 = ((int)c1_size + 255) / 256;
    int gm = (M + 255) / 256;
    _cast_f16_f32<<<gc0, 256, 0, _ln_gemm_stream>>>(c0_h, C0_out_fp32, (int)c0_size);
    _cast_f16_f32<<<gc1, 256, 0, _ln_gemm_stream>>>(c1_h, C1_out_fp32, (int)c1_size);
    _cast_f16_f32<<<gm, 256, 0, _ln_gemm_stream>>>(mean_h, mean_out_fp32, M);
    _cast_f16_f32<<<gm, 256, 0, _ln_gemm_stream>>>(var_h, var_out_fp32, M);
}

int cutlass_ln_gemm_available(void) { return 1; }

} /* extern "C" */
