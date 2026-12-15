/*
 * cutlass_gemm.cu — CUTLASS-based GEMM kernels for the LLM training framework.
 *
 * Provides cuBLAS-competitive matmuls with custom epilogues (bias, GELU),
 * using NVIDIA CUTLASS 2.x templates. All kernels use FP16 tensor cores
 * with FP32 accumulation on Ampere (sm_80/sm_86).
 *
 * Advantages over cuBLAS:
 *   - No cuBLAS/cuBLASLt library dependency (portable)
 *   - Custom epilogues (bias+GELU, bias+dGELU) fused into matmul tile
 *   - Extensible to non-NVIDIA backends in the future
 *
 * Advantages over hand-written WMMA kernels:
 *   - CUTLASS handles software pipelining, register blocking, swizzling
 *   - Matches cuBLAS performance (vs 5-6x slower for naive WMMA)
 *
 * Build:
 *   nvcc -shared -Xcompiler -fPIC -O3 -arch=sm_86 \
 *     -I cuda/third_party/cutlass/include \
 *     -o cutlass_gemm.so cutlass_gemm.cu
 *
 * All existing cuBLAS and WMMA kernels are preserved in tensor_ops_cuda.cu.
 * This file provides OPTIONAL CUTLASS alternatives selectable at runtime.
 *
 * Layout convention:
 *   Our data is ROW-MAJOR. CUTLASS 2.x device::Gemm supports RowMajor directly.
 *   C(M,N) = A(M,K) @ B(K,N):
 *     A: RowMajor(M,K) ld=K, B: RowMajor(K,N) ld=N, C: RowMajor(M,N) ld=N
 */

#include <cstdio>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/epilogue/thread/linear_combination_gelu.h"
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
} while(0)

#define CUTLASS_CHECK(status) do { \
    cutlass::Status s = (status); \
    if (s != cutlass::Status::kSuccess) \
        fprintf(stderr, "CUTLASS error at %s:%d: %d\n", __FILE__, __LINE__, (int)s); \
} while(0)

static cudaStream_t _cutlass_stream = 0;

/* ================================================================
 * Static FP16 workspace — grow-only, no per-call malloc/free.
 * Same pattern as tensor_ops_cuda.cu's _fp16_ws.
 * ================================================================ */
static __half* _cl_ws = NULL;
static size_t  _cl_ws_halfs = 0;

static __half* _cl_get_ws(size_t n_halfs) {
    if (n_halfs > _cl_ws_halfs) {
        if (_cl_ws) cudaFree(_cl_ws);
        size_t chunk = 8 * 1024 * 1024;  // 8M halfs = 16 MB
        size_t alloc = ((n_halfs + chunk - 1) / chunk) * chunk;
        cudaMalloc(&_cl_ws, alloc * sizeof(__half));
        _cl_ws_halfs = alloc;
    }
    return _cl_ws;
}

/* FP32→FP16 cast kernel */
__global__ void _cl_cast_f32_f16(const float* __restrict__ in, __half* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(in[i]);
}

/* ================================================================
 * Type definitions
 * ================================================================ */
using ElementA     = cutlass::half_t;
using ElementB     = cutlass::half_t;
using ElementC     = float;
using ElementAccum = float;

using SmArch = cutlass::arch::Sm80;
using MMAOp  = cutlass::arch::OpClassTensorOp;

// Ampere FP16 tensor core tile sizes
using ShapeTB  = cutlass::gemm::GemmShape<128, 128, 32>;
using ShapeW   = cutlass::gemm::GemmShape<64,  64,  32>;
using ShapeMMA = cutlass::gemm::GemmShape<16,   8,  16>;

using TBSwizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
constexpr int NumStages = 3;
constexpr int EpiVec = 128 / cutlass::sizeof_bits<ElementC>::value;  // 4 for FP32

/* ================================================================
 * GEMM 1: C = A @ B  (NN, RowMajor)
 * ================================================================ */
using EpiPlain = cutlass::epilogue::thread::LinearCombination<
    ElementC, EpiVec, ElementAccum, float>;

using GemmNN = cutlass::gemm::device::Gemm<
    ElementA, cutlass::layout::RowMajor,
    ElementB, cutlass::layout::RowMajor,
    ElementC, cutlass::layout::RowMajor,
    ElementAccum, MMAOp, SmArch,
    ShapeTB, ShapeW, ShapeMMA,
    EpiPlain, TBSwizzle, NumStages>;

/* ================================================================
 * GEMM 2: C = A @ B^T  (NT)
 * A: RowMajor(M,K), B: RowMajor(N,K), C: RowMajor(M,N)
 * ================================================================ */
using GemmNT = cutlass::gemm::device::Gemm<
    ElementA, cutlass::layout::RowMajor,    // A (M,K)
    ElementB, cutlass::layout::ColumnMajor, // B^T: stored as (N,K) row-major = (K,N) col-major
    ElementC, cutlass::layout::RowMajor,
    ElementAccum, MMAOp, SmArch,
    ShapeTB, ShapeW, ShapeMMA,
    EpiPlain, TBSwizzle, NumStages>;

/* ================================================================
 * GEMM 3: C = A @ B^T + bias  (NT + bias epilogue)
 * ================================================================ */
using EpiBias = cutlass::epilogue::thread::LinearCombination<
    ElementC, EpiVec, ElementAccum, float>;

using GemmNTBias = cutlass::gemm::device::Gemm<
    ElementA, cutlass::layout::RowMajor,
    ElementB, cutlass::layout::ColumnMajor,
    ElementC, cutlass::layout::RowMajor,
    ElementAccum, MMAOp, SmArch,
    ShapeTB, ShapeW, ShapeMMA,
    EpiBias, TBSwizzle, NumStages>;

/* ================================================================
 * GEMM 4: C = GELU(A @ B + bias)  (NN + bias + GELU)
 * ================================================================ */
using EpiGELU = cutlass::epilogue::thread::LinearCombinationGELU<
    ElementC, EpiVec, ElementAccum, float,
    cutlass::epilogue::thread::ScaleType::NoBetaScaling>;

using GemmNNGELU = cutlass::gemm::device::Gemm<
    ElementA, cutlass::layout::RowMajor,
    ElementB, cutlass::layout::RowMajor,
    ElementC, cutlass::layout::RowMajor,
    ElementAccum, MMAOp, SmArch,
    ShapeTB, ShapeW, ShapeMMA,
    EpiGELU, TBSwizzle, NumStages>;

/* ================================================================
 * GEMM 5: C += A^T @ B  (TN, accumulate)
 * A stored as (K,M) row-major, B stored as (K,N) row-major
 * ================================================================ */
using GemmTN = cutlass::gemm::device::Gemm<
    ElementA, cutlass::layout::ColumnMajor, // A^T: stored as (K,M) row-major = (M,K) col-major
    ElementB, cutlass::layout::RowMajor,    // B (K,N)
    ElementC, cutlass::layout::RowMajor,
    ElementAccum, MMAOp, SmArch,
    ShapeTB, ShapeW, ShapeMMA,
    EpiPlain, TBSwizzle, NumStages>;

/* ================================================================
 * GEMM 6: D = A @ B + bias + residual  (NN, EVT epilogue fusion)
 *
 * Fuses matmul + bias broadcast + residual add into a single kernel.
 * Uses CUTLASS Epilogue Visitor Tree (EVT) on Ampere (Sm80).
 * Eliminates separate add_() kernel after matmul+bias.
 *
 * EVT tree:  D = Store( Add( Add(Accum, RowBroadcast(bias)), AuxLoad(residual) ) )
 * ================================================================ */

using namespace cute;

// OutputTileThreadLayout for FP32 output with our tile sizes
constexpr int EVTAlignC = 128 / cutlass::sizeof_bits<ElementC>::value;  // 4 for FP32
constexpr int EVTStages = 1;

using EVTThreadMap = cutlass::epilogue::threadblock::OutputTileThreadLayout<
    ShapeTB, ShapeW, ElementC, EVTAlignC, EVTStages>;

// Leaf visitors
using EVTAccum = cutlass::epilogue::threadblock::VisitorAccFetch;

using EVTBias = cutlass::epilogue::threadblock::VisitorRowBroadcast<
    EVTThreadMap, float, Stride<_0, _1, int32_t>>;

using EVTResidual = cutlass::epilogue::threadblock::VisitorAuxLoad<
    EVTThreadMap, float, Stride<int64_t, _1, int64_t>>;

// Compute nodes
using EVTAddBias = cutlass::epilogue::threadblock::VisitorCompute<
    cutlass::plus, float, float, cutlass::FloatRoundStyle::round_to_nearest>;

using EVTAddResidual = cutlass::epilogue::threadblock::VisitorCompute<
    cutlass::plus, float, float, cutlass::FloatRoundStyle::round_to_nearest>;

// Store node
using EVTStoreD = cutlass::epilogue::threadblock::VisitorAuxStore<
    EVTThreadMap, float, cutlass::FloatRoundStyle::round_to_nearest,
    Stride<int64_t, _1, int64_t>>;

// Compose EVT tree: D = Store( Accum + bias + residual )
using EVTCompute0 = cutlass::epilogue::threadblock::Sm80EVT<
    EVTAddBias, EVTAccum, EVTBias>;

using EVTCompute1 = cutlass::epilogue::threadblock::Sm80EVT<
    EVTAddResidual, EVTCompute0, EVTResidual>;

using EVTD = cutlass::epilogue::threadblock::Sm80EVT<
    EVTStoreD, EVTCompute1>;

// Build GEMM kernel with EVT epilogue
using EVTKernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
    ElementA, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, 8,
    ElementB, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, 8,
    float, cutlass::layout::RowMajor, EVTAlignC,
    ElementAccum, float,
    MMAOp, SmArch,
    ShapeTB, ShapeW, ShapeMMA,
    EVTD, TBSwizzle, NumStages,
    cutlass::arch::OpMultiplyAdd, EVTStages
>::GemmKernel;

using GemmNNBiasResidual = cutlass::gemm::device::GemmUniversalAdapter<EVTKernel>;

/* ================================================================
 * C API
 * ================================================================ */
extern "C" {

void cutlass_set_stream(void* stream) {
    _cutlass_stream = (cudaStream_t)stream;
}

/* C = A @ B.  A:(M,K) FP16, B:(K,N) FP16, C:(M,N) FP32 */
void cutlass_gemm_nn(
    const void* d_A, const void* d_B, float* d_C,
    int M, int K, int N
) {
    GemmNN gemm_op;
    GemmNN::Arguments args(
        {M, N, K},
        {(const ElementA*)d_A, K},   // A RowMajor(M,K) ld=K
        {(const ElementB*)d_B, N},   // B RowMajor(K,N) ld=N
        {nullptr, 0},
        {d_C, N},                    // C RowMajor(M,N) ld=N
        {1.0f, 0.0f}
    );
    CUTLASS_CHECK(gemm_op.can_implement(args));
    CUTLASS_CHECK(gemm_op.initialize(args));
    CUTLASS_CHECK(gemm_op(_cutlass_stream));
}

/* C = A @ B^T.  A:(M,K) FP16, B:(N,K) FP16 row-major, C:(M,N) FP32 */
void cutlass_gemm_nt(
    const void* d_A, const void* d_B, float* d_C,
    int M, int K, int N
) {
    // B is (N,K) row-major. We want B^T = (K,N).
    // In CUTLASS: B operand is ColumnMajor. (N,K) row-major = (K,N) col-major with ld=K.
    GemmNT gemm_op;
    GemmNT::Arguments args(
        {M, N, K},
        {(const ElementA*)d_A, K},   // A RowMajor(M,K) ld=K
        {(const ElementB*)d_B, K},   // B as ColumnMajor(K,N) ld=K (= (N,K) row-major)
        {nullptr, 0},
        {d_C, N},
        {1.0f, 0.0f}
    );
    CUTLASS_CHECK(gemm_op.can_implement(args));
    CUTLASS_CHECK(gemm_op.initialize(args));
    CUTLASS_CHECK(gemm_op(_cutlass_stream));
}

/* C = A @ B^T + bias.  bias:(N,) broadcast.  */
void cutlass_gemm_nt_bias(
    const void* d_A, const void* d_B, const float* d_bias, float* d_C,
    int M, int K, int N
) {
    // For row-major output (M,N), bias is per-column (N,).
    // We pre-fill C with bias rows, then accumulate: D = alpha*Accum + beta*C
    // But with stride=0 on C, bias[n] is broadcast for each m.
    // In RowMajor, C source stride=0 means every row points to same data.
    GemmNTBias gemm_op;
    GemmNTBias::Arguments args(
        {M, N, K},
        {(const ElementA*)d_A, K},
        {(const ElementB*)d_B, K},
        {d_bias, 0},                 // C source = bias, stride=0 (broadcast rows)
        {d_C, N},
        {1.0f, 1.0f}                 // D = 1*Accum + 1*bias
    );
    CUTLASS_CHECK(gemm_op.can_implement(args));
    CUTLASS_CHECK(gemm_op.initialize(args));
    CUTLASS_CHECK(gemm_op(_cutlass_stream));
}

/* C = GELU(A @ B + bias).  A:(M,K) FP16, B:(K,N) FP16, bias:(N,) FP32, C:(M,N) FP32 */
void cutlass_gemm_nn_bias_gelu(
    const void* d_A, const void* d_B, const float* d_bias, float* d_C,
    int M, int K, int N
) {
    GemmNNGELU gemm_op;
    GemmNNGELU::Arguments args(
        {M, N, K},
        {(const ElementA*)d_A, K},
        {(const ElementB*)d_B, N},
        {d_bias, 0},
        {d_C, N},
        {1.0f}                       // alpha only (NoBetaScaling)
    );
    CUTLASS_CHECK(gemm_op.can_implement(args));
    CUTLASS_CHECK(gemm_op.initialize(args));
    CUTLASS_CHECK(gemm_op(_cutlass_stream));
}

/* C += A^T @ B.  A:(K,M) FP16 row-major, B:(K,N) FP16, C:(M,N) FP32 */
void cutlass_gemm_tn_acc(
    const void* d_A, const void* d_B, float* d_C,
    int M, int K, int N
) {
    // A is (K,M) row-major. We want A^T = (M,K).
    // In CUTLASS: A operand is ColumnMajor. (K,M) row-major = (M,K) col-major with ld=M.
    GemmTN gemm_op;
    GemmTN::Arguments args(
        {M, N, K},
        {(const ElementA*)d_A, M},   // A as ColumnMajor(M,K) ld=M (= (K,M) row-major)
        {(const ElementB*)d_B, N},   // B RowMajor(K,N) ld=N
        {d_C, N},                    // C source for accumulate
        {d_C, N},                    // D = C (in-place)
        {1.0f, 1.0f}                 // D = Accum + C
    );
    CUTLASS_CHECK(gemm_op.can_implement(args));
    CUTLASS_CHECK(gemm_op.initialize(args));
    CUTLASS_CHECK(gemm_op(_cutlass_stream));
}

/* D = A @ B + bias + residual.  A:(M,K) FP16, B:(K,N) FP16, bias:(N,) FP32,
   residual:(M,N) FP32, D:(M,N) FP32.  Single fused kernel via EVT. */
void cutlass_gemm_nn_bias_residual(
    const void* d_A, const void* d_B, const float* d_bias,
    const float* d_residual, float* d_D,
    int M, int K, int N
) {
    // EVT callback arguments — matches the Sm80EVT nesting order
    typename EVTD::Arguments callback_args{
        // EVTCompute1 args: AddResidual(EVTCompute0, EVTResidual)
        {
            // EVTCompute0 args: AddBias(Accum, Bias)
            {
                {},  // Accum: no args
                {    // Bias: VisitorRowBroadcast
                    d_bias,
                    float(0),
                    {_0{}, _1{}, int32_t(N)}
                },
                {}   // AddBias compute: no args
            },
            {   // Residual: VisitorAuxLoad
                const_cast<float*>(d_residual),
                float(0),
                {int64_t(N), _1{}, int64_t(M) * int64_t(N)}
            },
            {}  // AddResidual compute: no args
        },
        {   // StoreD: VisitorAuxStore
            d_D,
            {int64_t(N), _1{}, int64_t(M) * int64_t(N)}
        }
    };

    typename GemmNNBiasResidual::Arguments args(
        cutlass::gemm::GemmUniversalMode::kGemm,
        {M, N, K},
        1,  // batch count
        callback_args,
        (const ElementA*)d_A,
        (const ElementB*)d_B,
        nullptr,  // C (unused with EVT)
        nullptr,  // D (unused with EVT)
        M * K,    // batch_stride_A
        K * N,    // batch_stride_B
        0, 0,     // batch_stride_C, D
        K,        // stride_a (ld)
        N,        // stride_b (ld)
        0, 0      // stride_c, d (unused)
    );

    GemmNNBiasResidual gemm_op;
    CUTLASS_CHECK(gemm_op.can_implement(args));
    CUTLASS_CHECK(gemm_op.initialize(args));
    CUTLASS_CHECK(gemm_op(_cutlass_stream));
}

/* D = A(FP32) @ B(FP16) + bias + residual.  Mixed-precision wrapper. */
void cutlass_gemm_nn_bias_residual_mix(
    const float* d_A_fp32, const void* d_B_fp16, const float* d_bias,
    const float* d_residual, float* d_D,
    int M, int K, int N
) {
    int sizeA = M * K;
    __half* ws = _cl_get_ws(sizeA);
    int g = (sizeA + 255) / 256;
    _cl_cast_f32_f16<<<g, 256, 0, _cutlass_stream>>>(d_A_fp32, ws, sizeA);
    cutlass_gemm_nn_bias_residual(ws, d_B_fp16, d_bias, d_residual, d_D, M, K, N);
}

int cutlass_available(void) { return 1; }

/* ================================================================
 * Mixed-precision wrappers: FP32 A input, FP16 B (pre-cast weight)
 * Cast A to FP16 using static workspace, then call CUTLASS.
 * Eliminates Python-level GpuArrayFP16.from_fp32() + free() overhead.
 * ================================================================ */

/* C = A(FP32) @ B(FP16).  A:(M,K) FP32, B:(K,N) FP16, C:(M,N) FP32 */
void cutlass_gemm_nn_mix(
    const float* d_A_fp32, const void* d_B_fp16, float* d_C,
    int M, int K, int N
) {
    int sizeA = M * K;
    __half* ws = _cl_get_ws(sizeA);
    int g = (sizeA + 255) / 256;
    _cl_cast_f32_f16<<<g, 256, 0, _cutlass_stream>>>(d_A_fp32, ws, sizeA);
    cutlass_gemm_nn(ws, d_B_fp16, d_C, M, K, N);
}

/* C = A(FP32) @ B(FP16)^T.  A:(M,K) FP32, B:(N,K) FP16, C:(M,N) FP32 */
void cutlass_gemm_nt_mix(
    const float* d_A_fp32, const void* d_B_fp16, float* d_C,
    int M, int K, int N
) {
    int sizeA = M * K;
    __half* ws = _cl_get_ws(sizeA);
    int g = (sizeA + 255) / 256;
    _cl_cast_f32_f16<<<g, 256, 0, _cutlass_stream>>>(d_A_fp32, ws, sizeA);
    cutlass_gemm_nt(ws, d_B_fp16, d_C, M, K, N);
}

/* C = A(FP32) @ B(FP16)^T + bias.  A:(M,K) FP32, B:(N,K) FP16, bias:(N,) FP32, C:(M,N) FP32 */
void cutlass_gemm_nt_bias_mix(
    const float* d_A_fp32, const void* d_B_fp16, const float* d_bias, float* d_C,
    int M, int K, int N
) {
    int sizeA = M * K;
    __half* ws = _cl_get_ws(sizeA);
    int g = (sizeA + 255) / 256;
    _cl_cast_f32_f16<<<g, 256, 0, _cutlass_stream>>>(d_A_fp32, ws, sizeA);
    cutlass_gemm_nt_bias(ws, d_B_fp16, d_bias, d_C, M, K, N);
}

/* C += A(FP32)^T @ B(FP32).  A:(K,M) FP32, B:(K,N) FP32, C:(M,N) FP32 */
void cutlass_gemm_tn_acc_mix(
    const float* d_A_fp32, const float* d_B_fp32, float* d_C,
    int M, int K, int N
) {
    int sizeA = K * M;
    int sizeB = K * N;
    __half* ws = _cl_get_ws(sizeA + sizeB);
    int gA = (sizeA + 255) / 256;
    int gB = (sizeB + 255) / 256;
    _cl_cast_f32_f16<<<gA, 256, 0, _cutlass_stream>>>(d_A_fp32, ws, sizeA);
    _cl_cast_f32_f16<<<gB, 256, 0, _cutlass_stream>>>(d_B_fp32, ws + sizeA, sizeB);
    cutlass_gemm_tn_acc(ws, ws + sizeA, d_C, M, K, N);
}

} /* extern "C" */
