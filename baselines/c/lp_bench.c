/*
 * Matched clang -O3 -mcpu=native C baseline for lp-silicon (C2SLP001 binary format).
 *
 * Implements the exact same algorithms as build/silicon_lp:
 *   - Jorda (2005) Local Projections (LP-OLS) & Stock-Watson (2018) LP-IV
 *   - Incremental rank-1 Z'X downdate across horizons (or shared inverse on common sample)
 *   - Projected influence-score Newey-West Bartlett HAC (exact algebraic identity)
 *   - Montiel Olea-Plagborg-Moller (2021) lag-augmented EHW inference (hac_lag == 0)
 *   - Moving-block bootstrap with block-Gram sufficient statistics & XorShift64* PRNG
 */

#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define FLAG_COMMON_SAMPLE 1ULL
#define FLAG_DFK           2ULL
#define FLAG_LPIV          4ULL
#define FLAG_HAC_HORIZON   8ULL

static inline uint64_t xorshift64star_next(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static int invert_matrix(const double *A, double *A_inv, double *aug, size_t K) {
    size_t K2 = 2 * K;
    for (size_t i = 0; i < K; ++i) {
        for (size_t j = 0; j < K; ++j) {
            aug[i * K2 + j] = A[i * K + j];
            aug[i * K2 + K + j] = (i == j) ? 1.0 : 0.0;
        }
    }
    for (size_t col = 0; col < K; ++col) {
        size_t piv = col;
        double maxv = fabs(aug[col * K2 + col]);
        for (size_t r = col + 1; r < K; ++r) {
            double v = fabs(aug[r * K2 + col]);
            if (v > maxv) {
                maxv = v;
                piv = r;
            }
        }
        if (maxv < 1e-15) {
            return -1;
        }
        if (piv != col) {
            for (size_t j = 0; j < K2; ++j) {
                double tmp = aug[col * K2 + j];
                aug[col * K2 + j] = aug[piv * K2 + j];
                aug[piv * K2 + j] = tmp;
            }
        }
        double inv_p = 1.0 / aug[col * K2 + col];
        for (size_t j = 0; j < K2; ++j) {
            aug[col * K2 + j] *= inv_p;
        }
        for (size_t r = 0; r < K; ++r) {
            if (r == col) continue;
            double f = aug[r * K2 + col];
            if (f == 0.0) continue;
            for (size_t j = 0; j < K2; ++j) {
                aug[r * K2 + j] -= f * aug[col * K2 + j];
            }
        }
    }
    for (size_t i = 0; i < K; ++i) {
        for (size_t j = 0; j < K; ++j) {
            A_inv[i * K + j] = aug[i * K2 + K + j];
        }
    }
    return 0;
}

static double dot_f64(const double *a, const double *b, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

static double compute_projected_hac_var(
    const double *w_proj,
    const double *u,
    double *psi,
    size_t N,
    size_t L,
    double dfk_scale
) {
    double s0 = 0.0;
    for (size_t t = 0; t < N; ++t) {
        double p = w_proj[t] * u[t];
        psi[t] = p;
        s0 += p * p;
    }
    double var = s0;
    if (L > 0) {
        size_t L_eff = (L < N - 1) ? L : (N - 1);
        double inv_lp1 = 1.0 / (double)(L + 1);
        for (size_t lag = 1; lag <= L_eff; ++lag) {
            double wt = 1.0 - (double)lag * inv_lp1;
            double gl = dot_f64(psi + lag, psi, N - lag);
            var += 2.0 * wt * gl;
        }
    }
    if (var < 0.0) var = 0.0;
    return var * dfk_scale;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <data.bin>\n", argv[0]);
        return 1;
    }
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) {
        perror("open");
        return 2;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 64) {
        close(fd);
        return 2;
    }
    void *mapped = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) {
        perror("mmap");
        return 3;
    }

    const uint64_t *hdr = (const uint64_t *)mapped;
    if (memcmp(hdr, "C2SLP001", 8) != 0) {
        fprintf(stderr, "Invalid C2SLP001 magic\n");
        return 4;
    }
    size_t T = (size_t)hdr[1];
    size_t K = (size_t)hdr[2];
    size_t H = (size_t)hdr[3];
    size_t hac_lag = (size_t)hdr[4];
    uint64_t flags = hdr[5];
    size_t n_boot = (size_t)hdr[6];
    size_t boot_block = (size_t)hdr[7];

    int common_sample = (flags & FLAG_COMMON_SAMPLE) != 0;
    int use_dfk = (flags & FLAG_DFK) != 0;
    int is_lpiv = (flags & FLAG_LPIV) != 0;
    int hac_horizon = (flags & FLAG_HAC_HORIZON) != 0;

    size_t T_stride = (T + 1) & ~((size_t)1);
    const double *base = (const double *)((const uint8_t *)mapped + 64);
    const double *y = base;
    const double *X_cols[32];
    const double *Z_cols[32];
    for (size_t j = 0; j < K; ++j) {
        X_cols[j] = base + (1 + j) * T_stride;
        Z_cols[j] = X_cols[j];
    }
    if (is_lpiv) {
        Z_cols[0] = base + (1 + K) * T_stride;
    }

    double *ZX_cur = (double *)calloc(K * K, sizeof(double));
    double *ZX_inv = (double *)calloc(K * K, sizeof(double));
    double *aug = (double *)calloc(2 * K * K, sizeof(double));
    double *Zy = (double *)calloc(K, sizeof(double));
    double *beta = (double *)calloc(K, sizeof(double));
    double *u = (double *)calloc(T_stride, sizeof(double));
    double *w_proj = (double *)calloc(T_stride, sizeof(double));
    double *psi = (double *)calloc(T_stride, sizeof(double));
    double *out_beta = (double *)calloc(H + 1, sizeof(double));
    double *out_se = (double *)calloc(H + 1, sizeof(double));
    size_t *out_n = (size_t *)calloc(H + 1, sizeof(size_t));

    struct timespec ts0, ts1;
    clock_gettime(CLOCK_UPTIME_RAW, &ts0);

    size_t N0 = common_sample ? (T - H) : T;

    /* Optional First-Stage HAC-robust Effective F-statistic for LP-IV */
    double fs_fstat = 0.0;
    if (is_lpiv) {
        double *ZZ = (double *)calloc(K * K, sizeof(double));
        double *ZZ_inv = (double *)calloc(K * K, sizeof(double));
        for (size_t i = 0; i < K; ++i) {
            for (size_t j = i; j < K; ++j) {
                double v = dot_f64(Z_cols[i], Z_cols[j], N0);
                ZZ[i * K + j] = v;
                ZZ[j * K + i] = v;
            }
        }
        if (invert_matrix(ZZ, ZZ_inv, aug, K) != 0) return 5;
        for (size_t i = 0; i < K; ++i) {
            Zy[i] = dot_f64(Z_cols[i], X_cols[0], N0);
        }
        for (size_t i = 0; i < K; ++i) {
            double s = 0.0;
            for (size_t j = 0; j < K; ++j) s += ZZ_inv[i * K + j] * Zy[j];
            beta[i] = s;
        }
        memcpy(u, X_cols[0], N0 * sizeof(double));
        for (size_t j = 0; j < K; ++j) {
            double bj = beta[j];
            const double *zj = Z_cols[j];
            for (size_t t = 0; t < N0; ++t) u[t] -= bj * zj[t];
        }
        memset(w_proj, 0, N0 * sizeof(double));
        for (size_t j = 0; j < K; ++j) {
            double r0j = ZZ_inv[j];
            const double *zj = Z_cols[j];
            for (size_t t = 0; t < N0; ++t) w_proj[t] += r0j * zj[t];
        }
        double dfk_s = use_dfk ? ((double)N0 / (double)(N0 - K)) : 1.0;
        double var_pi0 = compute_projected_hac_var(w_proj, u, psi, N0, hac_lag, dfk_s);
        if (var_pi0 > 0.0) {
            fs_fstat = (beta[0] * beta[0]) / var_pi0;
        }
        free(ZZ);
        free(ZZ_inv);
    }

    /* Initial Gram matrix Z_0' X_0 */
    if (!is_lpiv) {
        for (size_t i = 0; i < K; ++i) {
            for (size_t j = i; j < K; ++j) {
                double v = dot_f64(X_cols[i], X_cols[j], N0);
                ZX_cur[i * K + j] = v;
                ZX_cur[j * K + i] = v;
            }
        }
    } else {
        for (size_t i = 0; i < K; ++i) {
            for (size_t j = 0; j < K; ++j) {
                ZX_cur[i * K + j] = dot_f64(Z_cols[i], X_cols[j], N0);
            }
        }
    }

    if (common_sample) {
        if (invert_matrix(ZX_cur, ZX_inv, aug, K) != 0) return 5;
        memset(w_proj, 0, N0 * sizeof(double));
        for (size_t j = 0; j < K; ++j) {
            double r0j = ZX_inv[j];
            const double *zj = Z_cols[j];
            for (size_t t = 0; t < N0; ++t) w_proj[t] += r0j * zj[t];
        }
    }

    for (size_t h = 0; h <= H; ++h) {
        size_t Nh = common_sample ? (T - H) : (T - h);
        out_n[h] = Nh;
        if (!common_sample) {
            if (h > 0) {
                size_t drop = T - h;
                for (size_t i = 0; i < K; ++i) {
                    double zi = Z_cols[i][drop];
                    for (size_t j = 0; j < K; ++j) {
                        ZX_cur[i * K + j] -= zi * X_cols[j][drop];
                    }
                }
            }
            if (invert_matrix(ZX_cur, ZX_inv, aug, K) != 0) return 5;
            memset(w_proj, 0, Nh * sizeof(double));
            for (size_t j = 0; j < K; ++j) {
                double r0j = ZX_inv[j];
                const double *zj = Z_cols[j];
                for (size_t t = 0; t < Nh; ++t) w_proj[t] += r0j * zj[t];
            }
        }

        const double *yh = y + h;
        for (size_t i = 0; i < K; ++i) {
            Zy[i] = dot_f64(Z_cols[i], yh, Nh);
        }
        for (size_t i = 0; i < K; ++i) {
            double s = 0.0;
            for (size_t j = 0; j < K; ++j) s += ZX_inv[i * K + j] * Zy[j];
            beta[i] = s;
        }
        out_beta[h] = beta[0];

        memcpy(u, yh, Nh * sizeof(double));
        for (size_t j = 0; j < K; ++j) {
            double bj = beta[j];
            const double *xj = X_cols[j];
            for (size_t t = 0; t < Nh; ++t) u[t] -= bj * xj[t];
        }

        size_t Lh = hac_horizon ? h : hac_lag;
        double dfk_s = use_dfk ? ((double)Nh / (double)(Nh - K)) : 1.0;
        double vh = compute_projected_hac_var(w_proj, u, psi, Nh, Lh, dfk_s);
        out_se[h] = sqrt(vh);
    }

    /* Optional Moving-Block Bootstrap via Block-Gram Sufficient Statistics */
    double *boot_mean = NULL;
    double *boot_se = NULL;
    if (n_boot > 0 && boot_block >= 1) {
        size_t Nc = T - H;
        size_t b = boot_block;
        size_t M = Nc - b + 1;
        size_t n_blk = Nc / b;
        size_t K2 = K * K;
        size_t H1 = H + 1;

        double *B_ZX = (double *)calloc(M * K2, sizeof(double));
        double *B_Zy = (double *)calloc(M * H1 * K, sizeof(double));
        double *ZX_b = (double *)calloc(K2, sizeof(double));
        double *ZX_bi = (double *)calloc(K2, sizeof(double));
        double *Zy_b = (double *)calloc(H1 * K, sizeof(double));
        double *sum_b = (double *)calloc(H1, sizeof(double));
        double *sumsq_b = (double *)calloc(H1, sizeof(double));
        boot_mean = (double *)calloc(H1, sizeof(double));
        boot_se = (double *)calloc(H1, sizeof(double));

        /* Block 0: t = 0 .. b-1 */
        for (size_t i = 0; i < K; ++i) {
            for (size_t j = 0; j < K; ++j) {
                B_ZX[i * K + j] = dot_f64(Z_cols[i], X_cols[j], b);
            }
        }
        for (size_t h = 0; h < H1; ++h) {
            const double *yh = y + h;
            for (size_t i = 0; i < K; ++i) {
                B_Zy[h * K + i] = dot_f64(Z_cols[i], yh, b);
            }
        }
        /* Rolling slide m = 1 .. M-1 */
        for (size_t m = 1; m < M; ++m) {
            size_t add_t = m + b - 1;
            size_t sub_t = m - 1;
            const double *prev_zx = B_ZX + (m - 1) * K2;
            double *cur_zx = B_ZX + m * K2;
            for (size_t i = 0; i < K; ++i) {
                double z_add = Z_cols[i][add_t];
                double z_sub = Z_cols[i][sub_t];
                for (size_t j = 0; j < K; ++j) {
                    cur_zx[i * K + j] = prev_zx[i * K + j]
                        + z_add * X_cols[j][add_t]
                        - z_sub * X_cols[j][sub_t];
                }
            }
            const double *prev_zy = B_Zy + (m - 1) * H1 * K;
            double *cur_zy = B_Zy + m * H1 * K;
            for (size_t h = 0; h < H1; ++h) {
                double y_add = y[add_t + h];
                double y_sub = y[sub_t + h];
                for (size_t i = 0; i < K; ++i) {
                    cur_zy[h * K + i] = prev_zy[h * K + i]
                        + Z_cols[i][add_t] * y_add
                        - Z_cols[i][sub_t] * y_sub;
                }
            }
        }

        uint64_t rng = 0x9E3779B97F4A7C15ULL;
        for (size_t rep = 0; rep < n_boot; ++rep) {
            memset(ZX_b, 0, K2 * sizeof(double));
            memset(Zy_b, 0, H1 * K * sizeof(double));
            for (size_t q = 0; q < n_blk; ++q) {
                size_t m = (size_t)(xorshift64star_next(&rng) % M);
                const double *src_zx = B_ZX + m * K2;
                for (size_t idx = 0; idx < K2; ++idx) ZX_b[idx] += src_zx[idx];
                const double *src_zy = B_Zy + m * H1 * K;
                for (size_t idx = 0; idx < H1 * K; ++idx) Zy_b[idx] += src_zy[idx];
            }
            if (invert_matrix(ZX_b, ZX_bi, aug, K) != 0) continue;
            for (size_t h = 0; h < H1; ++h) {
                double bh = dot_f64(ZX_bi, Zy_b + h * K, K);
                sum_b[h] += bh;
                sumsq_b[h] += bh * bh;
            }
        }
        for (size_t h = 0; h < H1; ++h) {
            double mean = sum_b[h] / (double)n_boot;
            double var = (sumsq_b[h] - (double)n_boot * mean * mean) / (double)(n_boot > 1 ? n_boot - 1 : 1);
            if (var < 0.0) var = 0.0;
            boot_mean[h] = mean;
            boot_se[h] = sqrt(var);
        }
        free(B_ZX);
        free(B_Zy);
        free(ZX_b);
        free(ZX_bi);
        free(Zy_b);
        free(sum_b);
        free(sumsq_b);
    }

    clock_gettime(CLOCK_UPTIME_RAW, &ts1);
    double compute_ms = ((double)(ts1.tv_sec - ts0.tv_sec) * 1e3)
        + ((double)(ts1.tv_nsec - ts0.tv_nsec) * 1e-6);

    printf("T=%zu\nK=%zu\nH=%zu\nHAC_LAG=%zu\nFLAGS=%llu\nN_BOOT=%zu\n",
           T, K, H, hac_lag, (unsigned long long)flags, n_boot);
    if (is_lpiv) {
        printf("FS_FSTAT=%.16e\n", fs_fstat);
    }
    for (size_t h = 0; h <= H; ++h) {
        printf("H_%zu_N=%zu\n", h, out_n[h]);
        printf("H_%zu_BETA=%.16e\n", h, out_beta[h]);
        printf("H_%zu_SE_HAC=%.16e\n", h, out_se[h]);
    }
    if (n_boot > 0 && boot_mean && boot_se) {
        for (size_t h = 0; h <= H; ++h) {
            printf("H_%zu_BOOT_MEAN=%.16e\n", h, boot_mean[h]);
            printf("H_%zu_BOOT_SE=%.16e\n", h, boot_se[h]);
        }
        free(boot_mean);
        free(boot_se);
    }
    printf("COMPUTE_MS=%.16e\n", compute_ms);

    free(ZX_cur);
    free(ZX_inv);
    free(aug);
    free(Zy);
    free(beta);
    free(u);
    free(w_proj);
    free(psi);
    free(out_beta);
    free(out_se);
    free(out_n);
    munmap(mapped, (size_t)st.st_size);
    return 0;
}
