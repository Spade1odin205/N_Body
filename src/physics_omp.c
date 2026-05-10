/*
 * physics_omp.c -- Tinh luc hap dan SONG SONG voi OpenMP
 *
 * File chinh cua de tai lan 1.
 * Da sua: bo default(none) de tuong thich MinGW/Windows
 *
 * 3 chien luoc song song hoa (de so sanh trong bao cao):
 *   1. All-pairs   : bo Newton 3rd, schedule(static), 100% parallel
 *   2. Atomic       : giu Newton 3rd, dung omp atomic
 *   3. Private buf  : tot nhat, moi thread co mang luc rieng
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <omp.h>
#include "physics.h"
#include "particle.h"

/* ============================================================
 *  Chien luoc 1: All-pairs -- don gian nhat
 *
 *  Moi i tinh luc tu TAT CA j (ke ca j < i)
 *  Bo Newton 3rd -> khong co data dependency giua cac thread
 *  Ghi fx[i] rieng cua moi i -> tuyet doi an toan
 *
 *  Nhuoc diem: tinh 2x nhieu hon can thiet
 *  Uu diem: song song 100%, de hieu, scale tot
 * ============================================================ */
void physics_compute_forces_omp_allpairs(ParticleSystem *sys, int num_threads) {
    int     n    = sys->n;
    double *x    = sys->x;
    double *y    = sys->y;
    double *z    = sys->z;
    double *fx   = sys->fx;
    double *fy   = sys->fy;
    double *fz   = sys->fz;
    double *mass = sys->mass;
    int     i, j;

    physics_reset_forces(sys);
    omp_set_num_threads(num_threads > 0 ? num_threads : omp_get_max_threads());

    /*
     * [SONG SONG HOA -- Tang 1]
     * Moi i hoan toan doc lap: doc x[j] (read-only), ghi fx[i] (rieng)
     * schedule(static): chia deu N iteration cho T thread
     * Khong co shared clause phuc tap -> tuong thich moi compiler
     */
    #pragma omp parallel for schedule(static) private(i, j)
    for (i = 0; i < n; i++) {
        double fxi = 0.0, fyi = 0.0, fzi = 0.0;
        double xi  = x[i], yi = y[i], zi = z[i];
        double mi  = mass[i];

        for (j = 0; j < n; j++) {
            if (i == j) continue;

            double dx    = x[j] - xi;
            double dy    = y[j] - yi;
            double dz    = z[j] - zi;
            double r2    = dx*dx + dy*dy + dz*dz + SOFTENING*SOFTENING;
            double inv_r3 = 1.0 / (r2 * sqrt(r2));
            double f     = mi * mass[j] * inv_r3;

            fxi += f * dx;
            fyi += f * dy;
            fzi += f * dz;
        }

        /* Ghi luc -- moi thread ghi vao o nho rieng cua minh -> safe */
        fx[i] = fxi;
        fy[i] = fyi;
        fz[i] = fzi;
    }
}

/* ============================================================
 *  Chien luoc 2: Atomic
 *
 *  Giu Newton 3rd (N^2/2 cap) nhung bao ve viec ghi fx[j]
 *  bang #pragma omp atomic
 *
 *  Thuong cham hon chien luoc 1 vi atomic serialize memory
 *  Dung de so sanh va phan tich trong bao cao
 * ============================================================ */
void physics_compute_forces_omp_atomic(ParticleSystem *sys, int num_threads) {
    int     n    = sys->n;
    double *x    = sys->x;
    double *y    = sys->y;
    double *z    = sys->z;
    double *fx   = sys->fx;
    double *fy   = sys->fy;
    double *fz   = sys->fz;
    double *mass = sys->mass;
    int     i, j;

    physics_reset_forces(sys);
    omp_set_num_threads(num_threads > 0 ? num_threads : omp_get_max_threads());

    /*
     * [SONG SONG HOA -- Tang 1: vong ngoai i, Newton 3rd]
     * schedule(dynamic): i lon lam it viec hon (j bat dau tu i+1)
     *   -> dynamic can bang tai tot hon static
     * Van de: fx[j] -= ... -> nhieu thread cung ghi -> RACE CONDITION
     * Giai phap: #pragma omp atomic bao ve tung phep ghi
     */
    #pragma omp parallel for schedule(dynamic, 16) private(i, j)
    for (i = 0; i < n - 1; i++) {
        double xi = x[i], yi = y[i], zi = z[i], mi = mass[i];

        for (j = i + 1; j < n; j++) {
            double dx    = x[j] - xi;
            double dy    = y[j] - yi;
            double dz    = z[j] - zi;
            double r2    = dx*dx + dy*dy + dz*dz + SOFTENING*SOFTENING;
            double inv_r3 = 1.0 / (r2 * sqrt(r2));
            double f     = mi * mass[j] * inv_r3;
            double ffx   = f * dx;
            double ffy   = f * dy;
            double ffz   = f * dz;

            /* Ghi vao j: nhieu thread co the cung ghi -> can atomic */
            #pragma omp atomic
            fx[j] -= ffx;
            #pragma omp atomic
            fy[j] -= ffy;
            #pragma omp atomic
            fz[j] -= ffz;

            /* Ghi vao i: chi thread nay ghi vao i nay -> van can atomic
             * vi thread khac co the tinh cap (i, j') dong thoi           */
            #pragma omp atomic
            fx[i] += ffx;
            #pragma omp atomic
            fy[i] += ffy;
            #pragma omp atomic
            fz[i] += ffz;
        }
    }
}

/* ============================================================
 *  Chien luoc 3: Private buffer + Manual reduction (TOT NHAT)
 *
 *  Y tuong:
 *    - Moi thread co mang luc rieng fx_priv[tid * N .. (tid+1)*N]
 *    - Ghi vao mang rieng -> KHONG co race condition, khong can atomic
 *    - Sau khi xong: cong tat ca mang lai (reduction song song)
 *
 *  Bo nho them: T * N * 3 * 8 byte
 *    Vi du: 12 thread * 5000 hat * 3 * 8 = 1.4 MB -> chap nhan duoc
 *
 *  DAY LA PHIEN BAN DUOC DUNG LAM KET QUA CHINH
 * ============================================================ */
void physics_compute_forces_omp(ParticleSystem *sys, int num_threads) {
    int     n    = sys->n;
    double *x    = sys->x;
    double *y    = sys->y;
    double *z    = sys->z;
    double *fx   = sys->fx;
    double *fy   = sys->fy;
    double *fz   = sys->fz;
    double *mass = sys->mass;

    physics_reset_forces(sys);

    int nthreads = (num_threads > 0) ? num_threads : omp_get_max_threads();
    omp_set_num_threads(nthreads);

    /* Cap phat private buffer cho tung thread */
    double *fx_priv = (double*)calloc((size_t)nthreads * n, sizeof(double));
    double *fy_priv = (double*)calloc((size_t)nthreads * n, sizeof(double));
    double *fz_priv = (double*)calloc((size_t)nthreads * n, sizeof(double));

    if (!fx_priv || !fy_priv || !fz_priv) {
        fprintf(stderr, "[WARN] Khong du RAM cho private buffer, dung all-pairs\n");
        free(fx_priv); free(fy_priv); free(fz_priv);
        physics_compute_forces_omp_allpairs(sys, num_threads);
        return;
    }

    /*
     * [SONG SONG HOA -- Tang 1: vong i phan phoi cho cac thread]
     *
     * Moi thread tid:
     *   - Nhan dai i tu scheduler
     *   - Ghi vao fx_priv[tid*n + i] va fx_priv[tid*n + j]
     *   -> Moi thread co vung nho rieng -> ZERO race condition
     *
     * schedule(dynamic, 32):
     *   - i lon lam it viec hon (j bat dau tu i+1)
     *   - dynamic can bang tai, chunk=32 giam overhead scheduler
     */
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        double *fxp = fx_priv + (size_t)tid * n;
        double *fyp = fy_priv + (size_t)tid * n;
        double *fzp = fz_priv + (size_t)tid * n;
        int i, j;

        /* [SONG SONG HOA] Vong i -- moi thread xu ly 1 tap i */
        #pragma omp for schedule(dynamic, 32)
        for (i = 0; i < n - 1; i++) {
            double xi = x[i], yi = y[i], zi = z[i], mi = mass[i];

            for (j = i + 1; j < n; j++) {
                double dx    = x[j] - xi;
                double dy    = y[j] - yi;
                double dz    = z[j] - zi;
                double r2    = dx*dx + dy*dy + dz*dz + SOFTENING*SOFTENING;
                double inv_r3 = 1.0 / (r2 * sqrt(r2));
                double f     = mi * mass[j] * inv_r3;
                double ffx   = f * dx;
                double ffy   = f * dy;
                double ffz   = f * dz;

                /* Ghi vao buffer rieng cua thread -> khong can dong bo */
                fxp[i] += ffx;  fyp[i] += ffy;  fzp[i] += ffz;
                fxp[j] -= ffx;  fyp[j] -= ffy;  fzp[j] -= ffz;
            }
        }

        /*
         * [SONG SONG HOA -- Tang 2: Reduction song song]
         * Moi thread cong 1 phan cua mang -> khong overlap
         */
        #pragma omp for schedule(static)
        for (i = 0; i < n; i++) {
            double sumx = 0.0, sumy = 0.0, sumz = 0.0;
            int t;
            for (t = 0; t < nthreads; t++) {
                sumx += fx_priv[(size_t)t * n + i];
                sumy += fy_priv[(size_t)t * n + i];
                sumz += fz_priv[(size_t)t * n + i];
            }
            fx[i] = sumx;
            fy[i] = sumy;
            fz[i] = sumz;
        }
    } /* het #pragma omp parallel */

    free(fx_priv);
    free(fy_priv);
    free(fz_priv);
}

/* ============================================================
 *  Phien ban schedule(guided) -- dung trong so sanh bao cao
 * ============================================================ */
void physics_compute_forces_omp_reduction(ParticleSystem *sys, int num_threads) {
    /* Dung all-pairs voi schedule(guided) de so sanh */
    int     n    = sys->n;
    double *x    = sys->x;
    double *y    = sys->y;
    double *z    = sys->z;
    double *fx   = sys->fx;
    double *fy   = sys->fy;
    double *fz   = sys->fz;
    double *mass = sys->mass;
    int     i, j;

    physics_reset_forces(sys);
    omp_set_num_threads(num_threads > 0 ? num_threads : omp_get_max_threads());

    /*
     * [SONG SONG HOA -- schedule(guided)]
     * Chunk giam dan: ban dau lon (it overhead), cuoi nho (can bang tai)
     */
    #pragma omp parallel for schedule(guided, 8) private(i, j)
    for (i = 0; i < n; i++) {
        double fxi = 0.0, fyi = 0.0, fzi = 0.0;
        double xi  = x[i], yi = y[i], zi = z[i];
        double mi  = mass[i];

        for (j = 0; j < n; j++) {
            if (i == j) continue;
            double dx    = x[j] - xi;
            double dy    = y[j] - yi;
            double dz    = z[j] - zi;
            double r2    = dx*dx + dy*dy + dz*dz + SOFTENING*SOFTENING;
            double inv_r3 = 1.0 / (r2 * sqrt(r2));
            double f     = mi * mass[j] * inv_r3;
            fxi += f * dx;
            fyi += f * dy;
            fzi += f * dz;
        }
        fx[i] = fxi;
        fy[i] = fyi;
        fz[i] = fzi;
    }
}
