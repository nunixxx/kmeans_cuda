/*
 * kmeans.c — K-means (Lloyd's algorithm), sequential
 *
 * Sequential implementation of Lloyd's K-means algorithm.
 *
 * Build:
 *   gcc -O2 -std=c11 -o kmeans kmeans.c -lm
 *
 * Run:
 *   ./kmeans [n_points] [n_dims] [k] [max_iter] [seed]
 */

#define _POSIX_C_SOURCE 200809L   /* clock/posix_memalign under -std=c11 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define TOL    1e-4
#define PI_CTE 3.14159265358979323846

static double wall_time(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ------------------------------------------------------------------ */
/* Reproducible sequential RNG.                                      */
/* ------------------------------------------------------------------ */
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

/* ------------------------------------------------------------------ */
static void generate_dataset(double *points, int n, int d, int k_true,
                             double spread) {
    double *true_centers = (double *)malloc((size_t)k_true * d * sizeof(double));
    if (!true_centers) { perror("malloc"); exit(EXIT_FAILURE); }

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
    if (!chosen) { perror("calloc"); exit(EXIT_FAILURE); }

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

static inline double dist2(const double *a, const double *b, int d) {
    double s = 0.0;
    for (int j = 0; j < d; j++) {
        double diff = a[j] - b[j];
        s += diff * diff;
    }
    return s;
}

/* ------------------------------------------------------------------ */
/* Sequential Lloyd's algorithm                                       */
/* ------------------------------------------------------------------ */
static int kmeans(const double *points, double *centroids, int *labels,
                      int n, int d, int k, int max_iter,
                      double *out_sse, double *out_phase_times) {
    double *newc = (double *)malloc((size_t)k * d * sizeof(double));
    int  *counts = (int *)malloc((size_t)k * sizeof(int));
    double *sums = (double *)malloc((size_t)k * d * sizeof(double));
    if (!newc || !counts || !sums) { perror("malloc"); exit(EXIT_FAILURE); }

    double t_assign = 0.0, t_accum = 0.0, t_update = 0.0;
    double sse = 0.0;
    int iter;

    for (iter = 0; iter < max_iter; iter++) {

        /* ============================================================
        * Phase 1: Assignment — O(n*k*d).
        *
        * Each point is assigned to the cluster whose centroid has
        * the smallest squared Euclidean distance.
        *
        * The loop processes points one by one in a single thread.
        * Each iteration processes a different point and writes only
        * to its corresponding labels[i], avoiding data races.
        *
        * The SSE (Sum of Squared Errors) is accumulated directly.
        *
        * Centroids and points are read, and each label is updated sequentially.
        * ============================================================ */
        double t0 = wall_time();
        sse = 0.0;

        for (int i = 0; i < n; i++) {
            const double *p = &points[(size_t)i * d];
            int    best_c = 0;
            double best_D = dist2(p, &centroids[0], d);

            for (int c = 1; c < k; c++) {
                double D = dist2(p, &centroids[(size_t)c * d], d);
                if (D < best_D) { best_D = D; best_c = c; }
            }
            labels[i] = best_c;
            sse += best_D;
        }
        double t1 = wall_time();

        /* ============================================================
        * Phase 2: Accumulation — O(n*d).
        *
        * Each point contributes its coordinates to the sum of its
        * assigned cluster, while the corresponding point count is
        * incremented.
        *
        * The sums and counts are accumulated directly into their arrays.
        *
        * Each point is processed sequentially.
        * ============================================================ */
        memset(sums, 0, (size_t)k * d * sizeof(double));
        memset(counts, 0, (size_t)k * sizeof(int));

        for (int i = 0; i < n; i++) {
            const int c = labels[i];
            const double *p = &points[(size_t)i * d];
            double *s = &sums[(size_t)c * d];
            
            for (int j = 0; j < d; j++) {
                s[j] += p[j];
            }
            counts[c]++;
        }

        double t2 = wall_time();

        /* ============================================================
        * Phase 3: Centroid Update — O(k*d).

        * Centroids are updated sequentially after accumulation.
        * ============================================================ */
        double max_shift = 0.0;
        for (int c = 0; c < k; c++) {
            if (counts[c] == 0) {
                memcpy(&newc[(size_t)c * d], &centroids[(size_t)c * d],
                       (size_t)d * sizeof(double));
                continue;
            }
            double inv = 1.0 / (double)counts[c];
            for (int j = 0; j < d; j++)
                newc[(size_t)c * d + j] = sums[(size_t)c * d + j] * inv;

            double shift = dist2(&newc[(size_t)c * d],
                                 &centroids[(size_t)c * d], d);
            if (shift > max_shift) max_shift = shift;
        }
        memcpy(centroids, newc, (size_t)k * d * sizeof(double));
        double t3 = wall_time();

        t_assign += t1 - t0;
        t_accum  += t2 - t1;
        t_update += t3 - t2;

        if (sqrt(max_shift) < TOL) { iter++; break; }
    }

    free(newc); free(counts); free(sums);

    if (out_sse) *out_sse = sse;
    if (out_phase_times) {
        out_phase_times[0] = t_assign;
        out_phase_times[1] = t_accum;
        out_phase_times[2] = t_update;
    }
    return iter;
}

/* ------------------------------------------------------------------ */
int main(int argc, char **argv) {
    int n        = (argc > 1) ? atoi(argv[1]) : 200000;
    int d        = (argc > 2) ? atoi(argv[2]) : 4;
    int k        = (argc > 3) ? atoi(argv[3]) : 8;
    int max_iter = (argc > 4) ? atoi(argv[4]) : 100;
    unsigned long long seed = (argc > 5) ? strtoull(argv[5], NULL, 10) : 42ULL;

    if (n <= 0 || d <= 0 || k <= 0 || k > n) {
        fprintf(stderr, "invalid parameters (need n,d,k > 0 and k <= n)\n");
        return EXIT_FAILURE;
    }

    double *points    = (double *)malloc((size_t)n * d * sizeof(double));
    double *centroids = (double *)malloc((size_t)k * d * sizeof(double));
    int    *labels    = (int *)malloc((size_t)n * sizeof(int));
    if (!points || !centroids || !labels) { perror("malloc"); return EXIT_FAILURE; }

    rng_seed(seed);
    generate_dataset(points, n, d, k, 5.0);
    init_centroids(points, centroids, n, d, k);

    double sse, phases[3];
    double t0 = wall_time();
    int iters = kmeans(points, centroids, labels, n, d, k, max_iter,
                           &sse, phases);
    double t1 = wall_time();

    printf("n=%d d=%d k=%d seed=%llu\n", n, d, k, seed);
    printf("iterations : %d\n", iters);
    printf("SSE        : %.6f\n", sse);
    printf("time       : %.6f s\n", t1 - t0);
    printf("  assign   : %.6f s (%.1f%%)\n", phases[0], 100.0 * phases[0] / (t1 - t0));
    printf("  accum    : %.6f s (%.1f%%)\n", phases[1], 100.0 * phases[1] / (t1 - t0));
    printf("  update   : %.6f s (%.1f%%)\n", phases[2], 100.0 * phases[2] / (t1 - t0));

    for (int c = 0; c < k; c++) {
        printf("centroid %2d :", c);
        for (int j = 0; j < d; j++)
            printf(" %9.4f", centroids[(size_t)c * d + j]);
        printf("\n");
    }

    free(points); free(centroids); free(labels);
    return EXIT_SUCCESS;
}