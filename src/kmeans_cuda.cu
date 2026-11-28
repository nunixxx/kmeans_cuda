/*
 * kmeans_cuda.cu — K-means (Lloyd's algorithm), CUDA
 *
 * CUDA implementation based on the supplied sequential kmeans.c.
 * Dataset generation and centroid initialization preserve the same RNG.
 *
 * Build (Windows, from an x64 Native Tools prompt):
 *   nvcc -O2 -std=c++14 kmeans_cuda.cu -o kmeans_cuda.exe
 *
 * Run:
 *   .\kmeans_cuda.exe [n_points] [n_dims] [k] [max_iter] [seed]
 */

#include <cuda_runtime.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define TOL    1e-4
#define PI_CTE 3.14159265358979323846
#define THREADS_PER_BLOCK 256

#define CUDA_CHECK(call) do {                                           \
    cudaError_t err__ = (call);                                         \
    if (err__ != cudaSuccess) {                                         \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",                    \
                __FILE__, __LINE__, cudaGetErrorString(err__));          \
        exit(EXIT_FAILURE);                                              \
    }                                                                    \
} while (0)

static double wall_time(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Reproducible sequential RNG: same as kmeans.c */
static unsigned long long rng_state;

static void rng_seed(unsigned long long s) {
    rng_state = (s == 0) ? 0x9E3779B97F4A7C15ULL : s;
}

static unsigned long long rng_next(void) {
    unsigned long long x = rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static double rng_uniform(void) {
    return (double)(rng_next() >> 11) * (1.0 / 9007199254740992.0);
}

static double rng_normal(void) {
    double u1 = rng_uniform();
    double u2 = rng_uniform();
    if (u1 < 1e-300) u1 = 1e-300;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * PI_CTE * u2);
}

/* Dataset generation: same order of RNG calls as the sequential version. */
static void generate_dataset(double *points, int n, int d, int k_true,
                             double spread) {
    double *true_centers =
        (double *)malloc((size_t)k_true * d * sizeof(double));
    if (!true_centers) {
        perror("malloc");
        exit(EXIT_FAILURE);
    }

    for (int c = 0; c < k_true; c++)
        for (int j = 0; j < d; j++)
            true_centers[(size_t)c * d + j] = rng_uniform() * 100.0;

    for (int i = 0; i < n; i++) {
        int c = (int)(rng_next() % (unsigned long long)k_true);
        for (int j = 0; j < d; j++)
            points[(size_t)i * d + j] =
                true_centers[(size_t)c * d + j] + spread * rng_normal();
    }

    free(true_centers);
}

static void init_centroids(const double *points, double *centroids,
                           int n, int d, int k) {
    int *chosen = (int *)calloc((size_t)n, sizeof(int));
    if (!chosen) {
        perror("calloc");
        exit(EXIT_FAILURE);
    }

    for (int c = 0; c < k; c++) {
        int idx;
        do {
            idx = (int)(rng_next() % (unsigned long long)n);
        } while (chosen[idx]);

        chosen[idx] = 1;
        memcpy(&centroids[(size_t)c * d], &points[(size_t)idx * d],
               (size_t)d * sizeof(double));
    }

    free(chosen);
}

/* Phase 1: one CUDA thread assigns one point to its nearest centroid. */
__global__ void assign_clusters_kernel(
    const double *points, const double *centroids, int *labels,
    int n, int d, int k, double *sse) {

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const double *p = points + (size_t)i * d;
    int best_c = 0;
    double best_dist = 0.0;

    for (int j = 0; j < d; j++) {
        double diff = p[j] - centroids[j];
        best_dist += diff * diff;
    }

    for (int c = 1; c < k; c++) {
        const double *center = centroids + (size_t)c * d;
        double dist = 0.0;
        for (int j = 0; j < d; j++) {
            double diff = p[j] - center[j];
            dist += diff * diff;
        }
        if (dist < best_dist) {
            best_dist = dist;
            best_c = c;
        }
    }

    labels[i] = best_c;
    atomicAdd(sse, best_dist);
}

/* Phase 2: each point contributes to its cluster's sums and count.
 * Atomic operations prevent races when points share a cluster. */
__global__ void accumulate_kernel(
    const double *points, const int *labels,
    double *sums, int *counts, int n, int d) {

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    int c = labels[i];
    const double *p = points + (size_t)i * d;
    double *cluster_sum = sums + (size_t)c * d;

    for (int j = 0; j < d; j++)
        atomicAdd(&cluster_sum[j], p[j]);

    atomicAdd(&counts[c], 1);
}

/* Phase 3: one thread per cluster updates all its coordinates.
 * max_shift_bits stores the bit representation of a non-negative double;
 * unsigned integer atomicMax therefore finds the maximum shift. */
__global__ void update_centroids_kernel(
    const double *centroids, const double *sums, const int *counts,
    double *new_centroids, int d, int k,
    unsigned long long *max_shift_bits) {

    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= k) return;

    const double *old_center = centroids + (size_t)c * d;
    const double *cluster_sum = sums + (size_t)c * d;
    double *new_center = new_centroids + (size_t)c * d;

    double shift = 0.0;

    if (counts[c] == 0) {
        for (int j = 0; j < d; j++)
            new_center[j] = old_center[j];
    } else {
        double inv_count = 1.0 / (double)counts[c];
        for (int j = 0; j < d; j++) {
            new_center[j] = cluster_sum[j] * inv_count;
            double diff = new_center[j] - old_center[j];
            shift += diff * diff;
        }
    }

    unsigned long long shift_bits =
        (unsigned long long)__double_as_longlong(shift);
    atomicMax(max_shift_bits, shift_bits);
}

static int kmeans_cuda(const double *points, double *centroids, int *labels,
                       int n, int d, int k, int max_iter,
                       double *out_sse, double *out_phase_times) {
    double *d_points = NULL, *d_centroids = NULL, *d_new_centroids = NULL;
    double *d_sums = NULL, *d_sse = NULL;
    int *d_labels = NULL, *d_counts = NULL;
    unsigned long long *d_max_shift_bits = NULL;

    size_t points_bytes = (size_t)n * d * sizeof(double);
    size_t centroids_bytes = (size_t)k * d * sizeof(double);
    size_t sums_bytes = centroids_bytes;
    size_t labels_bytes = (size_t)n * sizeof(int);
    size_t counts_bytes = (size_t)k * sizeof(int);

    CUDA_CHECK(cudaMalloc((void **)&d_points, points_bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_centroids, centroids_bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_new_centroids, centroids_bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_labels, labels_bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_sums, sums_bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_counts, counts_bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_sse, sizeof(double)));
    CUDA_CHECK(cudaMalloc((void **)&d_max_shift_bits,
                          sizeof(unsigned long long)));

    CUDA_CHECK(cudaMemcpy(d_points, points, points_bytes,
                         cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_centroids, centroids, centroids_bytes,
                         cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    double t_assign = 0.0, t_accum = 0.0, t_update = 0.0;
    double sse = 0.0;
    int iter = 0;
    int point_blocks = (n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    int cluster_blocks = (k + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    for (iter = 0; iter < max_iter; iter++) {
        /* Phase 1: assignment and SSE. */
        CUDA_CHECK(cudaMemset(d_sse, 0, sizeof(double)));
        CUDA_CHECK(cudaEventRecord(start));

        assign_clusters_kernel<<<point_blocks, THREADS_PER_BLOCK>>>(
            d_points, d_centroids, d_labels, n, d, k, d_sse);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        t_assign += (double)ms * 1e-3;

        /* Phase 2: accumulation. */
        CUDA_CHECK(cudaMemset(d_sums, 0, sums_bytes));
        CUDA_CHECK(cudaMemset(d_counts, 0, counts_bytes));
        CUDA_CHECK(cudaEventRecord(start));

        accumulate_kernel<<<point_blocks, THREADS_PER_BLOCK>>>(
            d_points, d_labels, d_sums, d_counts, n, d);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        t_accum += (double)ms * 1e-3;

        /* Phase 3: centroid update and convergence metric. */
        CUDA_CHECK(cudaMemset(d_max_shift_bits, 0,
                             sizeof(unsigned long long)));
        CUDA_CHECK(cudaEventRecord(start));

        update_centroids_kernel<<<cluster_blocks, THREADS_PER_BLOCK>>>(
            d_centroids, d_sums, d_counts, d_new_centroids,
            d, k, d_max_shift_bits);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        t_update += (double)ms * 1e-3;

        unsigned long long max_shift_bits = 0;
        CUDA_CHECK(cudaMemcpy(&max_shift_bits, d_max_shift_bits,
                             sizeof(unsigned long long),
                             cudaMemcpyDeviceToHost));
        double max_shift = 0.0;
        memcpy(&max_shift, &max_shift_bits, sizeof(max_shift));

        double *tmp = d_centroids;
        d_centroids = d_new_centroids;
        d_new_centroids = tmp;

        if (sqrt(max_shift) < TOL) {
            iter++;
            break;
        }
    }

    CUDA_CHECK(cudaMemcpy(centroids, d_centroids, centroids_bytes,
                         cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(labels, d_labels, labels_bytes,
                         cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&sse, d_sse, sizeof(double),
                         cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    CUDA_CHECK(cudaFree(d_points));
    CUDA_CHECK(cudaFree(d_centroids));
    CUDA_CHECK(cudaFree(d_new_centroids));
    CUDA_CHECK(cudaFree(d_labels));
    CUDA_CHECK(cudaFree(d_sums));
    CUDA_CHECK(cudaFree(d_counts));
    CUDA_CHECK(cudaFree(d_sse));
    CUDA_CHECK(cudaFree(d_max_shift_bits));

    if (out_sse) *out_sse = sse;
    if (out_phase_times) {
        out_phase_times[0] = t_assign;
        out_phase_times[1] = t_accum;
        out_phase_times[2] = t_update;
    }

    return iter;
}

int main(int argc, char **argv) {
    int n = (argc > 1) ? atoi(argv[1]) : 200000;
    int d = (argc > 2) ? atoi(argv[2]) : 4;
    int k = (argc > 3) ? atoi(argv[3]) : 8;
    int max_iter = (argc > 4) ? atoi(argv[4]) : 100;
    unsigned long long seed =
        (argc > 5) ? strtoull(argv[5], NULL, 10) : 42ULL;

    if (n <= 0 || d <= 0 || k <= 0 || k > n || max_iter <= 0) {
        fprintf(stderr,
                "invalid parameters (need n,d,k,max_iter > 0 and k <= n)\n");
        return EXIT_FAILURE;
    }

    double *points = (double *)malloc((size_t)n * d * sizeof(double));
    double *centroids = (double *)malloc((size_t)k * d * sizeof(double));
    int *labels = (int *)malloc((size_t)n * sizeof(int));
    if (!points || !centroids || !labels) {
        perror("malloc");
        free(points);
        free(centroids);
        free(labels);
        return EXIT_FAILURE;
    }

    rng_seed(seed);
    generate_dataset(points, n, d, k, 5.0);
    init_centroids(points, centroids, n, d, k);

    double sse = 0.0, phases[3];
    double t0 = wall_time();
    int iters = kmeans_cuda(points, centroids, labels, n, d, k, max_iter,
                             &sse, phases);
    double t1 = wall_time();
    double total = t1 - t0;

    printf("n=%d d=%d k=%d seed=%llu\n", n, d, k, seed);
    printf("iterations : %d\n", iters);
    printf("SSE        : %.6f\n", sse);
    printf("time       : %.6f s\n", total);
    printf("  assign   : %.6f s (%.1f%%)\n",
           phases[0], 100.0 * phases[0] / total);
    printf("  accum    : %.6f s (%.1f%%)\n",
           phases[1], 100.0 * phases[1] / total);
    printf("  update   : %.6f s (%.1f%%)\n",
           phases[2], 100.0 * phases[2] / total);

    for (int c = 0; c < k; c++) {
        printf("centroid %2d :", c);
        for (int j = 0; j < d; j++)
            printf(" %9.4f", centroids[(size_t)c * d + j]);
        printf("\n");
    }

    free(points);
    free(centroids);
    free(labels);
    return EXIT_SUCCESS;
}
