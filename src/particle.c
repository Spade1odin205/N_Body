/*
 * ============================================================
 *  particle.c — Khởi tạo và quản lý hệ hạt
 * ============================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "particle.h"

/* ============================================================
 *  Cấp phát / giải phóng
 * ============================================================ */

ParticleSystem* particle_create(int n) {
    if (n < N_MIN || n > N_MAX) {
        fprintf(stderr, "[ERROR] N phải trong khoảng [%d, %d]\n", N_MIN, N_MAX);
        return NULL;
    }

    ParticleSystem *sys = (ParticleSystem*)malloc(sizeof(ParticleSystem));
    if (!sys) return NULL;

    sys->n = n;

    /* Cấp phát từng mảng liên tiếp (SoA layout — cache-friendly)
     * Dùng malloc thay aligned_alloc de tuong thich Windows/MinGW */
#define ALLOC(field) sys->field = (double*)malloc(n * sizeof(double)); \
                     if (!sys->field) { particle_free(sys); return NULL; }

    ALLOC(x)  ALLOC(y)  ALLOC(z)
    ALLOC(vx) ALLOC(vy) ALLOC(vz)
    ALLOC(fx) ALLOC(fy) ALLOC(fz)
    ALLOC(mass)
#undef ALLOC

    /* Reset lực về 0 */
    memset(sys->fx, 0, n * sizeof(double));
    memset(sys->fy, 0, n * sizeof(double));
    memset(sys->fz, 0, n * sizeof(double));

    return sys;
}

void particle_free(ParticleSystem *sys) {
    if (!sys) return;
    free(sys->x);   free(sys->y);   free(sys->z);
    free(sys->vx);  free(sys->vy);  free(sys->vz);
    free(sys->fx);  free(sys->fy);  free(sys->fz);
    free(sys->mass);
    free(sys);
}

/* ============================================================
 *  Khởi tạo ngẫu nhiên — dùng cho benchmark
 * ============================================================ */

void particle_init_random(ParticleSystem *sys, unsigned int seed) {
    srand(seed);
    int n = sys->n;

    /* ---- [SONG SONG HOÁ Ở ĐÂY trong main benchmark] ----
     * Vòng khởi tạo này là O(N), có thể dùng parallel for.
     * Tuy nhiên rand() không thread-safe → dùng erand48() mỗi thread.
     * Ở đây giữ serial vì thời gian init << thời gian tính toán.
     */
    for (int i = 0; i < n; i++) {
        /* Phân bố đều trong hình cầu đơn vị */
        double r     = (double)rand() / RAND_MAX;
        double theta = ((double)rand() / RAND_MAX) * M_PI;
        double phi   = ((double)rand() / RAND_MAX) * 2.0 * M_PI;

        sys->x[i] = r * sin(theta) * cos(phi);
        sys->y[i] = r * sin(theta) * sin(phi);
        sys->z[i] = r * cos(theta);

        /* Vận tốc Maxwellian nhỏ */
        sys->vx[i] = ((double)rand()/RAND_MAX - 0.5) * 0.1;
        sys->vy[i] = ((double)rand()/RAND_MAX - 0.5) * 0.1;
        sys->vz[i] = ((double)rand()/RAND_MAX - 0.5) * 0.1;

        /* Khối lượng đồng nhất (chuẩn hóa) */
        sys->mass[i] = 1.0 / n;
    }

    memset(sys->fx, 0, n * sizeof(double));
    memset(sys->fy, 0, n * sizeof(double));
    memset(sys->fz, 0, n * sizeof(double));

    
}

/* ============================================================
 *  Khởi tạo hình thiên hà — demo trực quan đẹp
 *  Tạo đĩa quay với nhân trung tâm nặng → sau vài bước thấy
 *  các hạt quay thành vòng — rất ấn tượng khi demo
 * ============================================================ */

void particle_init_galaxy(ParticleSystem *sys, unsigned int seed) {
    srand(seed);
    int n = sys->n;

    /* Hạt 0: nhân trung tâm — nặng gấp 1000 lần hạt khác */
    sys->x[0] = sys->y[0] = sys->z[0] = 0.0;
    sys->vx[0]= sys->vy[0]= sys->vz[0]= 0.0;
    sys->mass[0] = 1000.0 / n;

    for (int i = 1; i < n; i++) {
        /* Phân bố đĩa phẳng (Gaussian radial, flat Z) */
        double r   = 0.1 + 0.4 * pow((double)rand()/RAND_MAX, 0.5);
        double phi = ((double)rand()/RAND_MAX) * 2.0 * M_PI;
        double z   = ((double)rand()/RAND_MAX - 0.5) * 0.05;

        sys->x[i] =  r * cos(phi);
        sys->y[i] =  r * sin(phi);
        sys->z[i] =  z;

        /* Vận tốc tiếp tuyến — tạo chuyển động quay */
        double v_circ = sqrt(sys->mass[0] / (r + SOFTENING)); /* v ≈ √(GM/r) */
        sys->vx[i] = -v_circ * sin(phi);
        sys->vy[i] =  v_circ * cos(phi);
        sys->vz[i] =  0.0;

        sys->mass[i] = 1.0 / n;
    }

    memset(sys->fx, 0, n * sizeof(double));
    memset(sys->fy, 0, n * sizeof(double));
    memset(sys->fz, 0, n * sizeof(double));

    printf("[INIT] Galaxy model: N=%d, central mass=%.4f\n",
           n, sys->mass[0]);
}

/* ============================================================
 *  Bảo toàn năng lượng và động lượng — dùng để kiểm thử
 * ============================================================ */

Conservation particle_conservation(const ParticleSystem *sys) {
    Conservation c = {0};
    int n = sys->n;

    /* Động năng K = Σ ½ mv² */
    for (int i = 0; i < n; i++) {
        double v2 = sys->vx[i]*sys->vx[i]
                  + sys->vy[i]*sys->vy[i]
                  + sys->vz[i]*sys->vz[i];
        c.kinetic    += 0.5 * sys->mass[i] * v2;
        c.momentum_x += sys->mass[i] * sys->vx[i];
        c.momentum_y += sys->mass[i] * sys->vy[i];
        c.momentum_z += sys->mass[i] * sys->vz[i];
    }

    /* Thế năng U = -Σ_{i<j} G*mi*mj / r_ij */
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            double dx = sys->x[j] - sys->x[i];
            double dy = sys->y[j] - sys->y[i];
            double dz = sys->z[j] - sys->z[i];
            double r  = sqrt(dx*dx + dy*dy + dz*dz + SOFTENING*SOFTENING);
            c.potential -= sys->mass[i] * sys->mass[j] / r;
        }
    }

    c.total = c.kinetic + c.potential;
    return c;
}

void particle_print_info(const ParticleSystem *sys) {
    printf("[SYS] N=%d hạt | Bộ nhớ: %.2f MB\n",
           sys->n,
           sys->n * 10 * sizeof(double) / (1024.0 * 1024.0));
}
