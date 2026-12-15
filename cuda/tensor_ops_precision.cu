/**
 * tensor_ops_precision.cu — Multi-Precision CUDA Kernels
 *
 * Provides quantization, dequantization, and compute kernels for:
 *   - INT4 (NF4): 4-bit normalized float quantization
 *   - INT8: 8-bit symmetric/asymmetric quantization
 *   - FP8: 8-bit float (E4M3 and E5M2 formats)
 *   - BF16: Brain floating point 16
 *   - FP64: Double precision
 *   - FP128: Quad precision (double-double software emulation)
 *
 * FP32 and FP16 are already in tensor_ops_cuda.cu.
 *
 * Build:
 *   nvcc -shared -Xcompiler -fPIC -O3 -arch=sm_86 -o tensor_ops_precision.so \
 *        tensor_ops_precision.cu -lcublas -lcublasLt
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BLOCK_SIZE 256

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
    } \
} while(0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t status = (call); \
    if (status != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error at %s:%d: status=%d\n", \
                __FILE__, __LINE__, (int)status); \
    } \
} while(0)

/* ================================================================
 * Shared state (cuBLAS handle, stream)
 * ================================================================ */
static cublasHandle_t _prec_cublas = NULL;
static cublasLtHandle_t _prec_cublaslt = NULL;
static cudaStream_t _prec_stream = 0;

static void ensure_cublas() {
    if (_prec_cublas == NULL) {
        CUBLAS_CHECK(cublasCreate(&_prec_cublas));
        if (_prec_stream) {
            CUBLAS_CHECK(cublasSetStream(_prec_cublas, _prec_stream));
        }
    }
}

static void ensure_cublaslt() {
    if (_prec_cublaslt == NULL) {
        CUBLAS_CHECK(cublasLtCreate(&_prec_cublaslt));
    }
}

extern "C" void precision_set_stream(void* stream) {
    _prec_stream = (cudaStream_t)stream;
    if (_prec_cublas) {
        CUBLAS_CHECK(cublasSetStream(_prec_cublas, _prec_stream));
    }
}

extern "C" void precision_init() {
    ensure_cublas();
    ensure_cublaslt();
}


/* ================================================================
 * BF16 — Brain Floating Point 16
 * ================================================================
 * Same exponent range as FP32 (8-bit exponent) but only 7-bit mantissa.
 * Better for training than FP16 — no overflow issues with large values.
 * Ampere (sm_86) has native BF16 tensor core support.
 */

__global__ void cast_fp32_to_bf16_kernel(
    const float* __restrict__ in,
    __nv_bfloat16* __restrict__ out,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        out[idx] = __float2bfloat16(in[idx]);
    }
}

__global__ void cast_bf16_to_fp32_kernel(
    const __nv_bfloat16* __restrict__ in,
    float* __restrict__ out,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        out[idx] = __bfloat162float(in[idx]);
    }
}

/* BF16 element-wise add (for residual connections in BF16 training) */
__global__ void bf16_add_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float va = __bfloat162float(a[idx]);
        float vb = __bfloat162float(b[idx]);
        out[idx] = __float2bfloat16(va + vb);
    }
}

/* BF16 scale kernel */
__global__ void bf16_scale_kernel(
    const __nv_bfloat16* __restrict__ in,
    __nv_bfloat16* __restrict__ out,
    float scale,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        out[idx] = __float2bfloat16(__bfloat162float(in[idx]) * scale);
    }
}

extern "C" {

void prec_cast_fp32_to_bf16(const float* d_in, void* d_out, int N) {
    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    cast_fp32_to_bf16_kernel<<<blocks, BLOCK_SIZE, 0, _prec_stream>>>(
        d_in, (__nv_bfloat16*)d_out, N);
}

void prec_cast_bf16_to_fp32(const void* d_in, float* d_out, int N) {
    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    cast_bf16_to_fp32_kernel<<<blocks, BLOCK_SIZE, 0, _prec_stream>>>(
        (const __nv_bfloat16*)d_in, d_out, N);
}

void prec_bf16_add(const void* d_a, const void* d_b, void* d_out, int N) {
    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    bf16_add_kernel<<<blocks, BLOCK_SIZE, 0, _prec_stream>>>(
        (const __nv_bfloat16*)d_a, (const __nv_bfloat16*)d_b,
        (__nv_bfloat16*)d_out, N);
}

void prec_bf16_scale(const void* d_in, void* d_out, float scale, int N) {
    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    bf16_scale_kernel<<<blocks, BLOCK_SIZE, 0, _prec_stream>>>(
        (const __nv_bfloat16*)d_in, (__nv_bfloat16*)d_out, scale, N);
}

/* BF16 matmul via cuBLAS GemmEx — uses BF16 tensor cores on Ampere */
void prec_bf16_matmul(
    const void* d_A,    /* (M, K) BF16 */
    const void* d_B,    /* (K, N) BF16 */
    void* d_C,          /* (M, N) BF16 */
    int M, int N, int K
) {
    ensure_cublas();
    float alpha = 1.0f, beta = 0.0f;
    /* cuBLAS is column-major, so we compute C^T = B^T * A^T */
    CUBLAS_CHECK(cublasGemmEx(
        _prec_cublas,
        CUBLAS_OP_N, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        d_B, CUDA_R_16BF, N,
        d_A, CUDA_R_16BF, K,
        &beta,
        d_C, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    ));
}

/* BF16 matmul with FP32 output accumulation */
void prec_bf16_matmul_fp32out(
    const void* d_A,    /* (M, K) BF16 */
    const void* d_B,    /* (K, N) BF16 */
    float* d_C,         /* (M, N) FP32 */
    int M, int N, int K
) {
    ensure_cublas();
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(
        _prec_cublas,
        CUBLAS_OP_N, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        d_B, CUDA_R_16BF, N,
        d_A, CUDA_R_16BF, K,
        &beta,
        d_C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    ));
}

}  /* extern "C" BF16 */


/* ================================================================
 * INT8 — 8-bit Integer Quantization
 * ================================================================
 * Symmetric quantization: x_q = round(x / scale)
 * Scale = max(|x|) / 127
 * Ampere has INT8 tensor cores (2x FP16 throughput for inference).
 */

/* Compute absmax for symmetric quantization */
__global__ void int8_absmax_kernel(
    const float* __restrict__ in,
    float* __restrict__ absmax_out,
    int N
) {
    __shared__ float smax[BLOCK_SIZE];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    float local_max = 0.0f;
    for (int i = idx; i < N; i += gridDim.x * blockDim.x) {
        float v = fabsf(in[i]);
        if (v > local_max) local_max = v;
    }
    smax[tid] = local_max;
    __syncthreads();

    /* Block reduction */
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && smax[tid + s] > smax[tid])
            smax[tid] = smax[tid + s];
        __syncthreads();
    }
    if (tid == 0) atomicMax((int*)absmax_out, __float_as_int(smax[0]));
}

/* Per-tensor symmetric quantization: FP32 -> INT8 */
__global__ void quantize_fp32_to_int8_kernel(
    const float* __restrict__ in,
    int8_t* __restrict__ out,
    float scale,  /* = absmax / 127 */
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float v = in[idx] / scale;
        v = fminf(fmaxf(v, -127.0f), 127.0f);
        out[idx] = (int8_t)rintf(v);
    }
}

/* Per-channel quantization: each row has its own scale */
__global__ void quantize_fp32_to_int8_perchannel_kernel(
    const float* __restrict__ in,
    int8_t* __restrict__ out,
    float* __restrict__ scales,  /* (num_channels,) */
    int num_channels, int channel_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_channels * channel_size;
    if (idx < total) {
        int ch = idx / channel_size;
        float scale = scales[ch];
        float v = in[idx] / scale;
        v = fminf(fmaxf(v, -127.0f), 127.0f);
        out[idx] = (int8_t)rintf(v);
    }
}

/* Dequantize INT8 -> FP32 */
__global__ void dequantize_int8_to_fp32_kernel(
    const int8_t* __restrict__ in,
    float* __restrict__ out,
    float scale,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        out[idx] = (float)in[idx] * scale;
    }
}

/* Per-channel dequantize */
__global__ void dequantize_int8_to_fp32_perchannel_kernel(
    const int8_t* __restrict__ in,
    float* __restrict__ out,
    const float* __restrict__ scales,
    int num_channels, int channel_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_channels * channel_size;
    if (idx < total) {
        int ch = idx / channel_size;
        out[idx] = (float)in[idx] * scales[ch];
    }
}

/* Compute per-channel scales */
__global__ void int8_compute_channel_scales_kernel(
    const float* __restrict__ in,
    float* __restrict__ scales,
    int num_channels, int channel_size
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch < num_channels) {
        float amax = 0.0f;
        const float* row = in + ch * channel_size;
        for (int i = 0; i < channel_size; i++) {
            float v = fabsf(row[i]);
            if (v > amax) amax = v;
        }
        scales[ch] = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    }
}

extern "C" {

/* Per-tensor quantization */
void prec_quantize_fp32_to_int8(
    const float* d_in, void* d_out, float* d_scale, int N
) {
    /* Step 1: compute absmax */
    float zero = 0.0f;
    CUDA_CHECK(cudaMemcpyAsync(d_scale, &zero, sizeof(float),
               cudaMemcpyHostToDevice, _prec_stream));
    int blocks = min((N + BLOCK_SIZE - 1) / BLOCK_SIZE, 256);
    int8_absmax_kernel<<<blocks, BLOCK_SIZE, 0, _prec_stream>>>(d_in, d_scale, N);

    /* Read absmax back */
    float absmax;
    CUDA_CHECK(cudaMemcpy(&absmax, d_scale, sizeof(float), cudaMemcpyDeviceToHost));
    float scale = (absmax > 0.0f) ? (absmax / 127.0f) : 1.0f;

    /* Write scale to device */
    CUDA_CHECK(cudaMemcpyAsync(d_scale, &scale, sizeof(float),
               cudaMemcpyHostToDevice, _prec_stream));

    /* Step 2: quantize */
    blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    quantize_fp32_to_int8_kernel<<<blocks, BLOCK_SIZE, 0, _prec_stream>>>(
        d_in, (int8_t*)d_out, scale, N);
}

/* Per-channel quantization */
void prec_quantize_fp32_to_int8_perchannel(
    const float* d_in, void* d_out, float* d_scales,
    int num_channels, int channel_size
) {
    int blocks = (num_channels + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int8_compute_channel_scales_kernel<<<blocks, BLOCK_SIZE, 0, _prec_stream>>>(
        d_in, d_scales, num_channels, channel_size);

    int total = num_channels * channel_size;
    blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;
    quantize_fp32_to_int8_perchannel_kernel<<<blocks, BLOCK_SIZE, 0, _prec_stream>>>(
        d_in, (int8_t*)d_out, d_scales, num_channels, channel_size);
}

void prec_dequantize_int8_to_fp32(
    const void* d_in, float* d_out, float scale, int N
) {
    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    dequantize_int8_to_fp32_kernel<<<blocks, BLOCK_SIZE, 0, _prec_stream>>>(
        (const int8_t*)d_in, d_out, scale, N);
}

void prec_dequantize_int8_to_fp32_perchannel(
    const void* d_in, float* d_out, const float* d_scales,
    int num_channels, int channel_size
) {
    int total = num_channels * channel_size;
    int blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;
    dequantize_int8_to_fp32_perchannel_kernel<<<blocks, BLOCK_SIZE, 0, _prec_stream>>>(
        (const int8_t*)d_in, d_out, d_scales, num_channels, channel_size);
}

/* INT8 matmul via cublasLtMatmul — uses INT8 tensor cores */
void prec_int8_matmul(
    const void* d_A,    /* (M, K) INT8 */
    const void* d_B,    /* (K, N) INT8 */
    float* d_C,         /* (M, N) FP32 output */
    float scale_a, float scale_b,
    int M, int N, int K
) {
    ensure_cublaslt();

    cublasLtMatmulDesc_t matmulDesc;
    cublasLtMatrixLayout_t Adesc, Bdesc, Cdesc;

    CUBLAS_CHECK(cublasLtMatmulDescCreate(&matmulDesc, CUBLAS_COMPUTE_32I, CUDA_R_32F));

    /* Set transpose ops — cuBLAS is column-major */
    cublasOperation_t opN = CUBLAS_OP_N, opT = CUBLAS_OP_T;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc,
        CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc,
        CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));

    /* Create layouts — column-major, so swap M/N */
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&Bdesc, CUDA_R_8I, N, K, N));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&Adesc, CUDA_R_8I, K, M, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&Cdesc, CUDA_R_32F, N, M, N));

    float alpha = scale_a * scale_b;
    float beta = 0.0f;

    CUBLAS_CHECK(cublasLtMatmul(
        _prec_cublaslt,
        matmulDesc,
        &alpha,
        d_B, Bdesc,
        d_A, Adesc,
        &beta,
        d_C, Cdesc,
        d_C, Cdesc,
        NULL, NULL, 0, _prec_stream
    ));

    cublasLtMatmulDescDestroy(matmulDesc);
    cublasLtMatrixLayoutDestroy(Adesc);
    cublasLtMatrixLayoutDestroy(Bdesc);
    cublasLtMatrixLayoutDestroy(Cdesc);
}

}  /* extern "C" INT8 */


/* ================================================================
 * INT4 / NF4 — 4-bit Quantization
 * ================================================================
 * Two values packed per byte. Supports:
 *   - INT4 symmetric: [-7, 7] range
 *   - NF4 (QLoRA): normalized float4 with lookup table for
 *     information-theoretically optimal quantization of
 *     normally-distributed weights.
 *
 * Group quantization: each group of 32/64/128 elements shares a scale.
 */

/* NF4 lookup table — 16 values optimally placed for N(0,1) distribution
 * From QLoRA paper (Dettmers et al., 2023) */
__constant__ float NF4_LUT[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
    0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
};

/* Pack two INT4 values into one byte */
__device__ __forceinline__ uint8_t pack_int4(int v0, int v1) {
    return (uint8_t)((v0 & 0xF) | ((v1 & 0xF) << 4));
}

/* Unpack two INT4 values from one byte */
__device__ __forceinline__ void unpack_int4(uint8_t packed, int& v0, int& v1) {
    v0 = (int)(packed & 0xF);
    v1 = (int)((packed >> 4) & 0xF);
}

/* Quantize FP32 to NF4 with group quantization */
__global__ void quantize_fp32_to_nf4_kernel(
    const float* __restrict__ in,
    uint8_t* __restrict__ out,      /* N/2 bytes */
    float* __restrict__ scales,     /* N/group_size scales */
    int N, int group_size
) {
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int num_pairs = N / 2;
    if (pair_idx >= num_pairs) return;

    int i0 = pair_idx * 2;
    int i1 = i0 + 1;

    /* Find group scale */
    int g0 = i0 / group_size;
    float scale = scales[g0];  /* pre-computed absmax/group */
    float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

    /* Normalize to [-1, 1] */
    float v0 = in[i0] * inv_scale;
    float v1 = in[i1] * inv_scale;

    /* Find closest NF4 value (binary search in LUT) */
    int q0 = 0, q1 = 0;
    float best0 = 1e9f, best1 = 1e9f;
    #pragma unroll
    for (int j = 0; j < 16; j++) {
        float d0 = fabsf(v0 - NF4_LUT[j]);
        float d1 = fabsf(v1 - NF4_LUT[j]);
        if (d0 < best0) { best0 = d0; q0 = j; }
        if (d1 < best1) { best1 = d1; q1 = j; }
    }

    out[pair_idx] = pack_int4(q0, q1);
}

/* Dequantize NF4 to FP32 */
__global__ void dequantize_nf4_to_fp32_kernel(
    const uint8_t* __restrict__ in,
    float* __restrict__ out,
    const float* __restrict__ scales,
    int N, int group_size
) {
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int num_pairs = N / 2;
    if (pair_idx >= num_pairs) return;

    int i0 = pair_idx * 2;
    int i1 = i0 + 1;

    int q0, q1;
    unpack_int4(in[pair_idx], q0, q1);

    int g0 = i0 / group_size;
    float scale = scales[g0];

    out[i0] = NF4_LUT[q0] * scale;
    out[i1] = NF4_LUT[q1] * scale;
}

/* Symmetric INT4 quantize (simpler, [-7,7] range) */
__global__ void quantize_fp32_to_int4_kernel(
    const float* __restrict__ in,
    uint8_t* __restrict__ out,
    float* __restrict__ scales,
    int N, int group_size
) {
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int num_pairs = N / 2;
    if (pair_idx >= num_pairs) return;

    int i0 = pair_idx * 2;
    int i1 = i0 + 1;

    int g0 = i0 / group_size;
    float scale = scales[g0];
    float inv_scale = (scale > 0.0f) ? (7.0f / scale) : 0.0f;

    int q0 = (int)rintf(fminf(fmaxf(in[i0] * inv_scale, -7.0f), 7.0f));
    int q1 = (int)rintf(fminf(fmaxf(in[i1] * inv_scale, -7.0f), 7.0f));

    /* Map [-7,7] -> [0,15] for packing */
    out[pair_idx] = pack_int4(q0 + 8, q1 + 8);
}

/* Dequantize INT4 -> FP32 */
__global__ void dequantize_int4_to_fp32_kernel(
    const uint8_t* __restrict__ in,
    float* __restrict__ out,
    const float* __restrict__ scales,
    int N, int group_size
) {
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int num_pairs = N / 2;
    if (pair_idx >= num_pairs) return;

    int i0 = pair_idx * 2;
    int i1 = i0 + 1;

    int q0, q1;
    unpack_int4(in[pair_idx], q0, q1);

    /* Map [0,15] -> [-7,7] (undo offset) */
    /* Then scale back: value = (q - 8) * scale / 7 */
    int g0 = i0 / group_size;
    float scale = scales[g0];
    float factor = scale / 7.0f;

    out[i0] = (float)(q0 - 8) * factor;
    out[i1] = (float)(q1 - 8) * factor;
}

/* Compute group scales for INT4/NF4 quantization */
__global__ void int4_compute_group_scales_kernel(
    const float* __restrict__ in,
    float* __restrict__ scales,
    int N, int group_size
) {
    int group = blockIdx.x * blockDim.x + threadIdx.x;
    int num_groups = (N + group_size - 1) / group_size;
    if (group >= num_groups) return;

    int start = group * group_size;
    int end = min(start + group_size, N);
    float amax = 0.0f;
    for (int i = start; i < end; i++) {
        float v = fabsf(in[i]);
        if (v > amax) amax = v;
    }
    scales[group] = (amax > 0.0f) ? amax : 1.0f;
}

extern "C" {

void prec_int4_compute_scales(
    const float* d_in, float* d_scales, int N, int group_size
) {
    int num_groups = (N + group_size - 1) / group_size;
    int blocks = (num_groups + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int4_compute_group_scales_kernel<<<blocks, BLOCK_SIZE, 0, _prec_stream>>>(
        d_in, d_scales, N, group_size);
}

void prec_quantize_fp32_to_nf4(
    const float* d_in, void* d_out, float* d_scales,
    int N, int group_size
) {
    /* Compute scales first */
    prec_int4_compute_scales(d_in, d_scales, N, group_size);

    int num_pairs = N / 2;
    int blocks = (num_pairs + BLOCK_SIZE - 1) / BLOCK_SIZE;
    quantize_fp32_to_nf4_kernel<<<blocks, BLOCK_SIZE, 0, _prec_stream>>>(
        d_in, (uint8_t*)d_out, d_scales, N, group_size);
}

void prec_dequantize_nf4_to_fp32(
    const void* d_in, float* d_out, const float* d_scales,
    int N, int group_size
) {
    int num_pairs = N / 2;
    int blocks = (num_pairs + BLOCK_SIZE - 1) / BLOCK_SIZE;
    dequantize_nf4_to_fp32_kernel<<<blocks, BLOCK_SIZE, 0, _prec_stream>>>(
        (const uint8_t*)d_in, d_out, d_scales, N, group_size);
}

void prec_quantize_fp32_to_int4(
    const float* d_in, void* d_out, float* d_scales,
    int N, int group_size
) {
    prec_int4_compute_scales(d_in, d_scales, N, group_size);

    int num_pairs = N / 2;
    int blocks = (num_pairs + BLOCK_SIZE - 1) / BLOCK_SIZE;
    quantize_fp32_to_int4_kernel<<<blocks, BLOCK_SIZE, 0, _prec_stream>>>(
        d_in, (uint8_t*)d_out, d_scales, N, group_size);
}

void prec_dequantize_int4_to_fp32(
    const void* d_in, float* d_out, const float* d_scales,
    int N, int group_size
) {
    int num_pairs = N / 2;
    int blocks = (num_pairs + BLOCK_SIZE - 1) / BLOCK_SIZE;
    dequantize_int4_to_fp32_kernel<<<blocks, BLOCK_SIZE, 0, _prec_stream>>>(
        (const uint8_t*)d_in, d_out, d_scales, N, group_size);
}

}  /* extern "C" INT4 */


/* ================================================================
 * FP8 — 8-bit Floating Point (E4M3 and E5M2)
 * ================================================================
 * E4M3: 4-bit exponent, 3-bit mantissa — range [-448, 448]
 *        Better for forward pass (more precision)
 * E5M2: 5-bit exponent, 2-bit mantissa — range [-57344, 57344]
 *        Better for gradients (wider range)
 *
 * Hopper (sm_90) has native FP8 tensor cores.
 * On Ampere (sm_86) we emulate via software conversion + INT8 storage.
 */

/* Software FP8 E4M3 encode/decode */
__device__ __forceinline__ uint8_t fp32_to_e4m3(float x) {
    if (x != x) return 0x7F;  /* NaN */
    float ax = fabsf(x);
    if (ax > 448.0f) ax = 448.0f;
    if (ax < 1.9531e-3f) return (x < 0.0f) ? 0x80 : 0x00;  /* underflow to zero */

    unsigned int bits = __float_as_uint(x);
    int sign = (bits >> 31) & 1;
    int exp = ((bits >> 23) & 0xFF) - 127;  /* unbias FP32 exponent */
    unsigned int frac = bits & 0x7FFFFF;

    /* Bias to E4M3: bias = 7, range [-6, 8] */
    int e4 = exp + 7;
    if (e4 < 1) { e4 = 0; frac = 0; }  /* subnormal handling simplified */
    if (e4 > 15) { e4 = 15; frac = 0x7FFFFF; }  /* clamp to max */

    unsigned int m3 = (frac >> 20) & 0x7;  /* top 3 mantissa bits */

    /* Round: check bit below m3 */
    if (frac & (1u << 19)) {
        m3++;
        if (m3 > 7) { m3 = 0; e4++; }
        if (e4 > 15) { e4 = 15; m3 = 7; }
    }

    return (uint8_t)((sign << 7) | (e4 << 3) | m3);
}

__device__ __forceinline__ float e4m3_to_fp32(uint8_t x) {
    int sign = (x >> 7) & 1;
    int exp = (x >> 3) & 0xF;
    int mant = x & 0x7;

    float result;
    if (exp == 0) {
        /* Subnormal */
        result = ldexpf((float)mant, -9);  /* 2^(-6-3) = 2^-9 */
    } else if (exp == 15 && mant == 7) {
        result = __int_as_float(0x7FC00000);  /* NaN */
    } else {
        result = ldexpf(1.0f + (float)mant / 8.0f, exp - 7);
    }
    return sign ? -result : result;
}

/* Software FP8 E5M2 encode/decode */
__device__ __forceinline__ uint8_t fp32_to_e5m2(float x) {
    if (x != x) return 0x7F;  /* NaN */
    float ax = fabsf(x);
    if (ax > 57344.0f) ax = 57344.0f;
    if (ax < 1.526e-5f) return (x < 0.0f) ? 0x80 : 0x00;

    unsigned int bits = __float_as_uint(x);
    int sign = (bits >> 31) & 1;
    int exp = ((bits >> 23) & 0xFF) - 127;
    unsigned int frac = bits & 0x7FFFFF;

    /* Bias to E5M2: bias = 15, range [-14, 16] */
    int e5 = exp + 15;
    if (e5 < 1) { e5 = 0; frac = 0; }
    if (e5 > 31) { e5 = 30; frac = 0x7FFFFF; }  /* max normal, not inf */

    unsigned int m2 = (frac >> 21) & 0x3;

    if (frac & (1u << 20)) {
        m2++;
        if (m2 > 3) { m2 = 0; e5++; }
        if (e5 > 30) { e5 = 30; m2 = 3; }
    }

    return (uint8_t)((sign << 7) | (e5 << 2) | m2);
}

__device__ __forceinline__ float e5m2_to_fp32(uint8_t x) {
    int sign = (x >> 7) & 1;
    int exp = (x >> 2) & 0x1F;
    int mant = x & 0x3;

    float result;
    if (exp == 0) {
        result = ldexpf((float)mant, -16);
    } else if (exp == 31) {
        result = (mant == 0) ? INFINITY : __int_as_float(0x7FC00000);
    } else {
        result = ldexpf(1.0f + (float)mant / 4.0f, exp - 15);
    }
    return sign ? -result : result;
}

/* FP8 E4M3 conversion kernels */
__global__ void cast_fp32_to_e4m3_kernel(
    const float* __restrict__ in,
    uint8_t* __restrict__ out,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) out[idx] = fp32_to_e4m3(in[idx]);
}

__global__ void cast_e4m3_to_fp32_kernel(
    const uint8_t* __restrict__ in,
    float* __restrict__ out,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) out[idx] = e4m3_to_fp32(in[idx]);
}

/* FP8 E5M2 conversion kernels */
__global__ void cast_fp32_to_e5m2_kernel(
    const float* __restrict__ in,
    uint8_t* __restrict__ out,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) out[idx] = fp32_to_e5m2(in[idx]);
}

__global__ void cast_e5m2_to_fp32_kernel(
    const uint8_t* __restrict__ in,
    float* __restrict__ out,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) out[idx] = e5m2_to_fp32(in[idx]);
}

extern "C" {

void prec_cast_fp32_to_e4m3(const float* d_in, void* d_out, int N) {
    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    cast_fp32_to_e4m3_kernel<<<blocks, BLOCK_SIZE, 0, _prec_stream>>>(
        d_in, (uint8_t*)d_out, N);
}

void prec_cast_e4m3_to_fp32(const void* d_in, float* d_out, int N) {
    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    cast_e4m3_to_fp32_kernel<<<blocks, BLOCK_SIZE, 0, _prec_stream>>>(
        (const uint8_t*)d_in, d_out, N);
}

void prec_cast_fp32_to_e5m2(const float* d_in, void* d_out, int N) {
    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    cast_fp32_to_e5m2_kernel<<<blocks, BLOCK_SIZE, 0, _prec_stream>>>(
        d_in, (uint8_t*)d_out, N);
}

void prec_cast_e5m2_to_fp32(const void* d_in, float* d_out, int N) {
    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    cast_e5m2_to_fp32_kernel<<<blocks, BLOCK_SIZE, 0, _prec_stream>>>(
        (const uint8_t*)d_in, d_out, N);
}

}  /* extern "C" FP8 */


/* ================================================================
 * FP64 — Double Precision
 * ================================================================
 * 64-bit IEEE 754 double. RTX 3090: ~0.56 TFLOPS (1/64th of FP32).
 * Useful for scientific computing, numerical stability analysis,
 * or verifying correctness of lower-precision implementations.
 */

__global__ void cast_fp32_to_fp64_kernel(
    const float* __restrict__ in,
    double* __restrict__ out,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) out[idx] = (double)in[idx];
}

__global__ void cast_fp64_to_fp32_kernel(
    const double* __restrict__ in,
    float* __restrict__ out,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) out[idx] = (float)in[idx];
}

__global__ void fp64_add_kernel(
    const double* __restrict__ a,
    const double* __restrict__ b,
    double* __restrict__ out,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) out[idx] = a[idx] + b[idx];
}

__global__ void fp64_scale_kernel(
    const double* __restrict__ in,
    double* __restrict__ out,
    double scale,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) out[idx] = in[idx] * scale;
}

extern "C" {

void prec_cast_fp32_to_fp64(const float* d_in, void* d_out, int N) {
    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    cast_fp32_to_fp64_kernel<<<blocks, BLOCK_SIZE, 0, _prec_stream>>>(
        d_in, (double*)d_out, N);
}

void prec_cast_fp64_to_fp32(const void* d_in, float* d_out, int N) {
    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    cast_fp64_to_fp32_kernel<<<blocks, BLOCK_SIZE, 0, _prec_stream>>>(
        (const double*)d_in, d_out, N);
}

void prec_fp64_add(const void* d_a, const void* d_b, void* d_out, int N) {
    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    fp64_add_kernel<<<blocks, BLOCK_SIZE, 0, _prec_stream>>>(
        (const double*)d_a, (const double*)d_b, (double*)d_out, N);
}

void prec_fp64_scale(const void* d_in, void* d_out, double scale, int N) {
    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    fp64_scale_kernel<<<blocks, BLOCK_SIZE, 0, _prec_stream>>>(
        (const double*)d_in, (double*)d_out, scale, N);
}

/* FP64 matmul via cuBLAS dgemm */
void prec_fp64_matmul(
    const void* d_A,    /* (M, K) FP64 */
    const void* d_B,    /* (K, N) FP64 */
    void* d_C,          /* (M, N) FP64 */
    int M, int N, int K
) {
    ensure_cublas();
    double alpha = 1.0, beta = 0.0;
    CUBLAS_CHECK(cublasDgemm(
        _prec_cublas,
        CUBLAS_OP_N, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        (const double*)d_B, N,
        (const double*)d_A, K,
        &beta,
        (double*)d_C, N
    ));
}

}  /* extern "C" FP64 */


/* ================================================================
 * FP128 — Quad Precision (Double-Double Software Emulation)
 * ================================================================
 * No hardware support on any GPU. Implemented as double-double:
 * a value x is stored as (hi, lo) where x = hi + lo,
 * with |lo| <= 0.5 * ulp(hi).
 *
 * Provides ~31 decimal digits of precision (vs 15 for FP64).
 * Extremely slow — use only for reference/verification.
 */

/* Double-double representation: 2 doubles per value */
struct dd_t {
    double hi;
    double lo;
};

/* Double-double addition (Knuth's 2Sum) */
__device__ __forceinline__ dd_t dd_add(dd_t a, dd_t b) {
    double s = a.hi + b.hi;
    double v = s - a.hi;
    double t = (a.hi - (s - v)) + (b.hi - v);
    t += a.lo + b.lo;
    dd_t r;
    r.hi = s + t;
    r.lo = t - (r.hi - s);
    return r;
}

/* Double-double multiplication */
__device__ __forceinline__ dd_t dd_mul(dd_t a, dd_t b) {
    double p = a.hi * b.hi;
    double e = fma(a.hi, b.hi, -p);
    e += a.hi * b.lo + a.lo * b.hi;
    dd_t r;
    r.hi = p + e;
    r.lo = e - (r.hi - p);
    return r;
}

/* Convert FP32 to DD */
__device__ __forceinline__ dd_t fp32_to_dd(float x) {
    dd_t r;
    r.hi = (double)x;
    r.lo = 0.0;
    return r;
}

/* Convert DD to FP32 (with rounding) */
__device__ __forceinline__ float dd_to_fp32(dd_t x) {
    return (float)(x.hi + x.lo);
}

__global__ void cast_fp32_to_fp128_kernel(
    const float* __restrict__ in,
    double* __restrict__ out,  /* 2 doubles per element: [hi0, lo0, hi1, lo1, ...] */
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        out[idx * 2] = (double)in[idx];
        out[idx * 2 + 1] = 0.0;
    }
}

__global__ void cast_fp128_to_fp32_kernel(
    const double* __restrict__ in,
    float* __restrict__ out,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        out[idx] = (float)(in[idx * 2] + in[idx * 2 + 1]);
    }
}

__global__ void fp128_add_kernel(
    const double* __restrict__ a,  /* 2N doubles */
    const double* __restrict__ b,
    double* __restrict__ out,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        dd_t va = {a[idx * 2], a[idx * 2 + 1]};
        dd_t vb = {b[idx * 2], b[idx * 2 + 1]};
        dd_t vr = dd_add(va, vb);
        out[idx * 2] = vr.hi;
        out[idx * 2 + 1] = vr.lo;
    }
}

__global__ void fp128_scale_kernel(
    const double* __restrict__ in,
    double* __restrict__ out,
    double scale_hi, double scale_lo,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        dd_t va = {in[idx * 2], in[idx * 2 + 1]};
        dd_t vs = {scale_hi, scale_lo};
        dd_t vr = dd_mul(va, vs);
        out[idx * 2] = vr.hi;
        out[idx * 2 + 1] = vr.lo;
    }
}

/* FP128 matmul — extremely slow, for verification only */
__global__ void fp128_matmul_kernel(
    const double* __restrict__ A,  /* (M, K) as dd_t */
    const double* __restrict__ B,  /* (K, N) as dd_t */
    double* __restrict__ C,        /* (M, N) as dd_t */
    int M, int N, int K
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;

    dd_t sum = {0.0, 0.0};
    for (int k = 0; k < K; k++) {
        dd_t a = {A[(row * K + k) * 2], A[(row * K + k) * 2 + 1]};
        dd_t b = {B[(k * N + col) * 2], B[(k * N + col) * 2 + 1]};
        dd_t prod = dd_mul(a, b);
        sum = dd_add(sum, prod);
    }
    C[(row * N + col) * 2] = sum.hi;
    C[(row * N + col) * 2 + 1] = sum.lo;
}

extern "C" {

void prec_cast_fp32_to_fp128(const float* d_in, void* d_out, int N) {
    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    cast_fp32_to_fp128_kernel<<<blocks, BLOCK_SIZE, 0, _prec_stream>>>(
        d_in, (double*)d_out, N);
}

void prec_cast_fp128_to_fp32(const void* d_in, float* d_out, int N) {
    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    cast_fp128_to_fp32_kernel<<<blocks, BLOCK_SIZE, 0, _prec_stream>>>(
        (const double*)d_in, d_out, N);
}

void prec_fp128_add(const void* d_a, const void* d_b, void* d_out, int N) {
    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    fp128_add_kernel<<<blocks, BLOCK_SIZE, 0, _prec_stream>>>(
        (const double*)d_a, (const double*)d_b, (double*)d_out, N);
}

void prec_fp128_scale(const void* d_in, void* d_out, double scale, int N) {
    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    fp128_scale_kernel<<<blocks, BLOCK_SIZE, 0, _prec_stream>>>(
        (const double*)d_in, (double*)d_out, scale, 0.0, N);
}

void prec_fp128_matmul(
    const void* d_A, const void* d_B, void* d_C,
    int M, int N, int K
) {
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (M + 15) / 16);
    fp128_matmul_kernel<<<grid, block, 0, _prec_stream>>>(
        (const double*)d_A, (const double*)d_B, (double*)d_C, M, N, K);
}

}  /* extern "C" FP128 */


/* ================================================================
 * Utility: Memory info and precision comparison
 * ================================================================ */

extern "C" {

/* Get bytes per element for a precision type (0=INT4, 1=INT8, 2=FP8, 3=FP16, 4=BF16, 5=FP32, 6=FP64, 7=FP128) */
float prec_bytes_per_element(int precision_type) {
    switch (precision_type) {
        case 0: return 0.5f;   /* INT4 */
        case 1: return 1.0f;   /* INT8 */
        case 2: return 1.0f;   /* FP8 */
        case 3: return 2.0f;   /* FP16 */
        case 4: return 2.0f;   /* BF16 */
        case 5: return 4.0f;   /* FP32 */
        case 6: return 8.0f;   /* FP64 */
        case 7: return 16.0f;  /* FP128 */
        default: return 4.0f;
    }
}

/* Estimate VRAM for model at given precision */
float prec_estimate_vram_mb(long long num_params, int precision_type) {
    float bpe = prec_bytes_per_element(precision_type);
    return (float)(num_params * bpe) / (1024.0f * 1024.0f);
}

}  /* extern "C" utility */
