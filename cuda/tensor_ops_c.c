/*
 * tensor_ops_c.c — C-accelerated tensor operations with OpenMP.
 *
 * Phase 4 of the optimization roadmap: replace NumPy with hand-written C.
 * All functions operate on contiguous double* arrays in row-major order.
 *
 * Build:
 *   gcc -shared -fPIC -O3 -Wall -std=c11 -fopenmp -lm -o tensor_ops_c.so tensor_ops_c.c
 *
 * Test:
 *   gcc -DTEST_MAIN -O3 -Wall -std=c11 -fopenmp -lm -o tensor_ops_test tensor_ops_c.c
 */

#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <omp.h>

/* ================================================================
 * Matrix multiplication — tiled + OpenMP
 *
 * C = A @ B
 * A: (M, K), B: (K, N), C: (M, N)  — all row-major
 * ================================================================ */
#define TILE 32

void c_matmul_2d(const double *A, const double *B, double *C,
                 int64_t M, int64_t K, int64_t N)
{
    /* Zero output */
    memset(C, 0, M * N * sizeof(double));

    #pragma omp parallel for collapse(2) schedule(static)
    for (int64_t ii = 0; ii < M; ii += TILE) {
        for (int64_t jj = 0; jj < N; jj += TILE) {
            for (int64_t kk = 0; kk < K; kk += TILE) {
                int64_t i_end = ii + TILE < M ? ii + TILE : M;
                int64_t j_end = jj + TILE < N ? jj + TILE : N;
                int64_t k_end = kk + TILE < K ? kk + TILE : K;

                for (int64_t i = ii; i < i_end; i++) {
                    for (int64_t k = kk; k < k_end; k++) {
                        double a_ik = A[i * K + k];
                        for (int64_t j = jj; j < j_end; j++) {
                            C[i * N + j] += a_ik * B[k * N + j];
                        }
                    }
                }
            }
        }
    }
}

/* Batched matmul: C[b] = A[b] @ B[b] for b in 0..batch-1 */
void c_matmul_3d(const double *A, const double *B, double *C,
                 int64_t batch, int64_t M, int64_t K, int64_t N)
{
    #pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < batch; b++) {
        const double *Ab = A + b * M * K;
        const double *Bb = B + b * K * N;
        double *Cb = C + b * M * N;
        c_matmul_2d(Ab, Bb, Cb, M, K, N);
    }
}

/* ================================================================
 * GELU activation (tanh approximation)
 *
 * gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
 * ================================================================ */
static const double GELU_CONST = 0.7978845608028654; /* sqrt(2/pi) */

void c_gelu(const double *x, double *out, int64_t size)
{
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < size; i++) {
        double xi = x[i];
        double z = GELU_CONST * (xi + 0.044715 * xi * xi * xi);
        out[i] = 0.5 * xi * (1.0 + tanh(z));
    }
}

/* GELU backward: dgelu/dx * grad_out */
void c_gelu_backward(const double *x, const double *grad_out,
                     double *out, int64_t size)
{
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < size; i++) {
        double xi = x[i];
        double z = GELU_CONST * (xi + 0.044715 * xi * xi * xi);
        double th = tanh(z);
        double sech2 = 1.0 - th * th;
        double dz = GELU_CONST * (1.0 + 3.0 * 0.044715 * xi * xi);
        double dgelu = 0.5 * (1.0 + th) + 0.5 * xi * sech2 * dz;
        out[i] = grad_out[i] * dgelu;
    }
}

/* ================================================================
 * Softmax along last dimension
 *
 * For a 2D (rows, cols) input, computes softmax per row.
 * Works for any flattened ND tensor where last dim = cols.
 * ================================================================ */
void c_softmax(const double *logits, double *out,
               int64_t rows, int64_t cols)
{
    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < rows; r++) {
        const double *row_in = logits + r * cols;
        double *row_out = out + r * cols;

        /* Find max for numerical stability */
        double max_val = row_in[0];
        for (int64_t c = 1; c < cols; c++) {
            if (row_in[c] > max_val) max_val = row_in[c];
        }

        /* Exp and sum */
        double sum_exp = 0.0;
        for (int64_t c = 0; c < cols; c++) {
            row_out[c] = exp(row_in[c] - max_val);
            sum_exp += row_out[c];
        }

        /* Normalize */
        double inv_sum = 1.0 / sum_exp;
        for (int64_t c = 0; c < cols; c++) {
            row_out[c] *= inv_sum;
        }
    }
}

/* ================================================================
 * Sigmoid — numerically stable
 * ================================================================ */
void c_sigmoid(const double *x, double *out, int64_t size)
{
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < size; i++) {
        double xi = x[i];
        if (xi >= 0.0) {
            out[i] = 1.0 / (1.0 + exp(-xi));
        } else {
            double ex = exp(xi);
            out[i] = ex / (1.0 + ex);
        }
    }
}

/* ================================================================
 * Layer Normalization — forward
 *
 * Input x: (outer, D) where outer = B*S
 * gamma, beta: (D,)
 * Output: out (outer, D), mean_out (outer,), rstd_out (outer,)
 * ================================================================ */
void c_layer_norm_forward(const double *x, const double *gamma,
                          const double *beta, double *out,
                          double *mean_out, double *rstd_out,
                          int64_t outer, int64_t D, double eps)
{
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < outer; i++) {
        const double *row = x + i * D;
        double *out_row = out + i * D;

        /* Compute mean */
        double mean = 0.0;
        for (int64_t d = 0; d < D; d++) mean += row[d];
        mean /= D;

        /* Compute variance */
        double var = 0.0;
        for (int64_t d = 0; d < D; d++) {
            double diff = row[d] - mean;
            var += diff * diff;
        }
        var /= D;

        double rstd = 1.0 / sqrt(var + eps);

        mean_out[i] = mean;
        rstd_out[i] = rstd;

        /* Normalize and apply affine */
        for (int64_t d = 0; d < D; d++) {
            out_row[d] = (row[d] - mean) * rstd * gamma[d] + beta[d];
        }
    }
}

/* Layer Normalization — backward
 *
 * grad_out: (outer, D) — incoming gradient
 * x: (outer, D) — original input (cached)
 * gamma: (D,) — scale parameter
 * mean: (outer,), rstd: (outer,) — cached from forward
 *
 * Returns:
 *   grad_x: (outer, D)
 *   grad_gamma: (D,) — accumulated
 *   grad_beta: (D,) — accumulated
 */
void c_layer_norm_backward(const double *grad_out, const double *x,
                           const double *gamma, const double *mean,
                           const double *rstd,
                           double *grad_x, double *grad_gamma,
                           double *grad_beta,
                           int64_t outer, int64_t D)
{
    /* Zero accumulators */
    memset(grad_gamma, 0, D * sizeof(double));
    memset(grad_beta, 0, D * sizeof(double));

    /* Per-row backward (parallelized) */
    /* Use local accumulators per thread for grad_gamma/grad_beta */
    #pragma omp parallel
    {
        double *local_dgamma = (double *)calloc(D, sizeof(double));
        double *local_dbeta = (double *)calloc(D, sizeof(double));

        #pragma omp for schedule(static)
        for (int64_t i = 0; i < outer; i++) {
            const double *go = grad_out + i * D;
            const double *xi = x + i * D;
            double *gx = grad_x + i * D;
            double m = mean[i];
            double rs = rstd[i];

            /* x_hat = (x - mean) * rstd */
            /* Sum of grad_out * gamma and grad_out * gamma * x_hat */
            double sum_dxhat = 0.0;
            double sum_dxhat_xhat = 0.0;

            for (int64_t d = 0; d < D; d++) {
                double x_hat = (xi[d] - m) * rs;
                double dxhat = go[d] * gamma[d];
                sum_dxhat += dxhat;
                sum_dxhat_xhat += dxhat * x_hat;
                /* Accumulate grad_gamma and grad_beta */
                local_dgamma[d] += go[d] * x_hat;
                local_dbeta[d] += go[d];
            }

            /* grad_x = rstd / D * (D * dxhat - sum_dxhat - x_hat * sum_dxhat_xhat) */
            double inv_D = 1.0 / D;
            for (int64_t d = 0; d < D; d++) {
                double x_hat = (xi[d] - m) * rs;
                double dxhat = go[d] * gamma[d];
                gx[d] = rs * inv_D * (D * dxhat - sum_dxhat - x_hat * sum_dxhat_xhat);
            }
        }

        /* Reduce local accumulators */
        #pragma omp critical
        {
            for (int64_t d = 0; d < D; d++) {
                grad_gamma[d] += local_dgamma[d];
                grad_beta[d] += local_dbeta[d];
            }
        }

        free(local_dgamma);
        free(local_dbeta);
    }
}

/* ================================================================
 * Cross-entropy loss + gradient
 *
 * logits: (N, V) — raw logits
 * targets: (N,) — integer class indices
 *
 * Returns loss as return value.
 * Writes gradient to grad_out: (N, V)
 * ================================================================ */
double c_cross_entropy_forward(const double *logits, const int64_t *targets,
                               double *grad_out,
                               int64_t N, int64_t V)
{
    double total_loss = 0.0;

    #pragma omp parallel for reduction(+:total_loss) schedule(static)
    for (int64_t i = 0; i < N; i++) {
        const double *row = logits + i * V;
        double *grow = grad_out + i * V;
        int64_t target = targets[i];

        /* Find max for stability */
        double max_val = row[0];
        for (int64_t v = 1; v < V; v++) {
            if (row[v] > max_val) max_val = row[v];
        }

        /* Softmax + loss + gradient in one pass */
        double sum_exp = 0.0;
        for (int64_t v = 0; v < V; v++) {
            grow[v] = exp(row[v] - max_val);
            sum_exp += grow[v];
        }

        double inv_sum = 1.0 / sum_exp;
        double inv_N = 1.0 / N;

        /* Log-prob of target class */
        total_loss += -(log(grow[target] * inv_sum));

        /* Gradient: probs/N, with -1/N at target */
        for (int64_t v = 0; v < V; v++) {
            grow[v] = grow[v] * inv_sum * inv_N;
        }
        grow[target] -= inv_N;
    }

    return total_loss / N;
}

/* ================================================================
 * Reduction operations
 * ================================================================ */

/* Sum along last dimension: (outer, inner) -> (outer,) */
void c_sum_last_dim(const double *x, double *out,
                    int64_t outer, int64_t inner)
{
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < outer; i++) {
        const double *row = x + i * inner;
        double s = 0.0;
        for (int64_t j = 0; j < inner; j++) s += row[j];
        out[i] = s;
    }
}

/* Mean along last dimension: (outer, inner) -> (outer,) */
void c_mean_last_dim(const double *x, double *out,
                     int64_t outer, int64_t inner)
{
    double inv = 1.0 / inner;
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < outer; i++) {
        const double *row = x + i * inner;
        double s = 0.0;
        for (int64_t j = 0; j < inner; j++) s += row[j];
        out[i] = s * inv;
    }
}


/* ================================================================
 * Test harness
 * ================================================================ */
#ifdef TEST_MAIN

#include <time.h>

static double rand_double(void) {
    return ((double)rand() / RAND_MAX) * 2.0 - 1.0;
}

static void test_matmul(void) {
    printf("=== test_matmul ===\n");
    /* 3x2 @ 2x4 = 3x4 */
    double A[] = {1, 2, 3, 4, 5, 6};
    double B[] = {1, 2, 3, 4, 5, 6, 7, 8};
    double C[12];
    c_matmul_2d(A, B, C, 3, 2, 4);
    /* Expected row 0: 1*1+2*5, 1*2+2*6, 1*3+2*7, 1*4+2*8 = 11, 14, 17, 20 */
    int ok = (fabs(C[0] - 11.0) < 1e-10 &&
              fabs(C[1] - 14.0) < 1e-10 &&
              fabs(C[2] - 17.0) < 1e-10 &&
              fabs(C[3] - 20.0) < 1e-10);
    printf("  Row 0: %.1f %.1f %.1f %.1f %s\n", C[0], C[1], C[2], C[3],
           ok ? "" : "(UNEXPECTED)");
    /* Row 1: 3*1+4*5, 3*2+4*6, 3*3+4*7, 3*4+4*8 = 23, 30, 37, 44 */
    ok = ok && (fabs(C[4] - 23.0) < 1e-10);
    printf("  %s\n", ok ? "PASS" : "FAIL");
}

static void test_gelu(void) {
    printf("=== test_gelu ===\n");
    double x[] = {-2.0, -1.0, 0.0, 1.0, 2.0};
    double out[5];
    c_gelu(x, out, 5);
    /* GELU(0) = 0 */
    int ok = fabs(out[2]) < 1e-10;
    /* GELU(1) ≈ 0.8412 */
    ok = ok && fabs(out[3] - 0.8412) < 0.001;
    printf("  GELU values: %.4f %.4f %.4f %.4f %.4f\n",
           out[0], out[1], out[2], out[3], out[4]);
    printf("  %s\n", ok ? "PASS" : "FAIL");
}

static void test_softmax(void) {
    printf("=== test_softmax ===\n");
    double logits[] = {1.0, 2.0, 3.0, 1.0, 2.0, 3.0};
    double out[6];
    c_softmax(logits, out, 2, 3);
    /* Each row should sum to 1 */
    double sum0 = out[0] + out[1] + out[2];
    double sum1 = out[3] + out[4] + out[5];
    int ok = fabs(sum0 - 1.0) < 1e-10 && fabs(sum1 - 1.0) < 1e-10;
    printf("  Row sums: %.10f %.10f\n", sum0, sum1);
    printf("  %s\n", ok ? "PASS" : "FAIL");
}

static void test_cross_entropy(void) {
    printf("=== test_cross_entropy ===\n");
    /* 2 samples, 3 classes */
    double logits[] = {1.0, 2.0, 3.0,  1.0, 2.0, 0.5};
    int64_t targets[] = {2, 0};
    double grad[6];
    double loss = c_cross_entropy_forward(logits, targets, grad, 2, 3);
    printf("  Loss: %.4f\n", loss);
    /* Loss should be positive and reasonable */
    int ok = loss > 0.0 && loss < 5.0;
    /* Grad should sum to ~0 per row */
    double gsum0 = grad[0] + grad[1] + grad[2];
    double gsum1 = grad[3] + grad[4] + grad[5];
    ok = ok && fabs(gsum0) < 1e-10 && fabs(gsum1) < 1e-10;
    printf("  Grad row sums: %.2e %.2e\n", gsum0, gsum1);
    printf("  %s\n", ok ? "PASS" : "FAIL");
}

static void test_layer_norm(void) {
    printf("=== test_layer_norm ===\n");
    double x[] = {1.0, 2.0, 3.0, 4.0,  5.0, 6.0, 7.0, 8.0};
    double gamma[] = {1.0, 1.0, 1.0, 1.0};
    double beta[] = {0.0, 0.0, 0.0, 0.0};
    double out[8], mean_out[2], rstd_out[2];
    c_layer_norm_forward(x, gamma, beta, out, mean_out, rstd_out, 2, 4, 1e-5);
    /* Mean of row 0: 2.5, row 1: 6.5 */
    int ok = fabs(mean_out[0] - 2.5) < 1e-10 && fabs(mean_out[1] - 6.5) < 1e-10;
    /* Output should be ~zero mean per row */
    double sum0 = out[0] + out[1] + out[2] + out[3];
    ok = ok && fabs(sum0) < 1e-8;
    printf("  Means: %.4f %.4f, Row0 sum: %.2e\n", mean_out[0], mean_out[1], sum0);
    printf("  %s\n", ok ? "PASS" : "FAIL");
}

static void bench_matmul(void) {
    printf("=== bench_matmul (256x256) ===\n");
    int64_t N = 256;
    double *A = (double *)malloc(N * N * sizeof(double));
    double *B = (double *)malloc(N * N * sizeof(double));
    double *C = (double *)malloc(N * N * sizeof(double));
    srand(42);
    for (int64_t i = 0; i < N * N; i++) {
        A[i] = rand_double();
        B[i] = rand_double();
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int iters = 100;
    for (int r = 0; r < iters; r++) {
        c_matmul_2d(A, B, C, N, N, N);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
    printf("  %d iterations: %.3f s (%.3f ms/iter)\n", iters, elapsed, elapsed/iters*1000);

    free(A); free(B); free(C);
}

int main(void) {
    printf("OpenMP threads: %d\n\n", omp_get_max_threads());

    test_matmul();
    test_gelu();
    test_softmax();
    test_cross_entropy();
    test_layer_norm();
    printf("\n");
    bench_matmul();

    printf("\nAll tests done.\n");
    return 0;
}

#endif /* TEST_MAIN */
