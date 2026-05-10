/*
 * ============================================================
 *  physics_serial.c — Tính lực hấp dẫn TUẦN TỰ (Baseline)
 *
 *  Đây là phiên bản SERIAL — chạy 1 thread, không có OpenMP.
 *  Dùng để:
 *    1. Làm baseline đo speedup
 *    2. Verify kết quả của phiên bản song song
 *    3. Hiểu thuật toán trước khi song song hóa
 * ============================================================
 */

#include <math.h>
#include <string.h>
#include "physics.h"
#include "particle.h"

/* ============================================================
 *  Reset lực về 0 trước mỗi bước
 * ============================================================ */
void physics_reset_forces(ParticleSystem *sys) {
    int n = sys->n;
    memset(sys->fx, 0, n * sizeof(double));
    memset(sys->fy, 0, n * sizeof(double));
    memset(sys->fz, 0, n * sizeof(double));
}

/* ============================================================
 *  physics_compute_forces_serial
 *
 *  Thuật toán O(N²) — tính tất cả các cặp (i,j)
 *
 *  Tối ưu: dùng Newton's 3rd law → F_ji = -F_ij
 *           chỉ cần tính N*(N-1)/2 cặp thay vì N*(N-1)
 *
 *  Công thức:
 *    dx  = x_j - x_i
 *    r²  = dx² + dy² + dz² + ε²      (softening tránh chia 0)
 *    f   = G*mi*mj / r² × (1/√r²)   = G*mi*mj / r³
 *    fx_i += f * dx
 *    fx_j -= f * dx                   (Newton 3rd)
 *
 *  MỤC TIÊU SONG SONG HÓA:
 *    Vòng lặp i (0..N) → chia cho các thread
 *    Vấn đề: fx[j] -= ... → race condition khi dùng Newton 3rd
 *    Giải pháp trong physics_omp.c
 * ============================================================ */
void physics_compute_forces_serial(ParticleSystem *sys) {
    int    n  = sys->n;
    double *x = sys->x,  *y = sys->y,  *z = sys->z;
    double *fx= sys->fx, *fy= sys->fy, *fz= sys->fz;
    double *m = sys->mass;

    /* Reset lực */
    physics_reset_forces(sys);

    /* ---- VÒNG LẶP CHÍNH — O(N²/2) cặp hạt ---- */
    for (int i = 0; i < n - 1; i++) {
        double xi = x[i], yi = y[i], zi = z[i];
        double mi = m[i];
        double fxi = 0.0, fyi = 0.0, fzi = 0.0;  /* tích luỹ lực trên i */

        for (int j = i + 1; j < n; j++) {

            /* Vectơ khoảng cách i→j */
            double dx = x[j] - xi;
            double dy = y[j] - yi;
            double dz = z[j] - zi;

            /* r² + softening² — tránh singularity khi r→0 */
            double r2  = dx*dx + dy*dy + dz*dz + SOFTENING*SOFTENING;

            /*
             * f = G * mi * mj / r^3
             *   = G * mi * mj / (r2 * sqrt(r2))
             *
             * Dùng sqrt một lần duy nhất (đắt)
             * Tối ưu: inv_r3 = 1 / (r2 * sqrt(r2))
             */
            double inv_r3 = 1.0 / (r2 * sqrt(r2));
            double f = mi * m[j] * inv_r3;   /* G=1 chuẩn hoá */

            /* Lực theo từng trục (vô hướng × vectơ đơn vị) */
            double ffx = f * dx;
            double ffy = f * dy;
            double ffz = f * dz;

            /* Tích luỹ lực trên i */
            fxi += ffx;
            fyi += ffy;
            fzi += ffz;

            /* Newton 3rd: lực trên j ngược chiều với lực trên i */
            fx[j] -= ffx;
            fy[j] -= ffy;
            fz[j] -= ffz;
        }

        /* Ghi lực tổng hợp vào hạt i */
        fx[i] += fxi;
        fy[i] += fyi;
        fz[i] += fzi;
    }
}

/* ============================================================
 *  Wrapper thống nhất — chọn implementation
 * ============================================================ */
void physics_compute_forces(ParticleSystem *sys, RunMode mode, int num_threads) {
    switch (mode) {
        case MODE_SERIAL:
            physics_compute_forces_serial(sys);
            break;
        case MODE_PARALLEL:
            physics_compute_forces_omp(sys, num_threads);
            break;
        default:
            physics_compute_forces_serial(sys);
    }
}
