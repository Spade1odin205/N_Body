#ifndef PARTICLE_H
#define PARTICLE_H

/*
 * ============================================================
 *  particle.h — Cấu trúc dữ liệu cốt lõi và hằng số
 *  Dự án: Song song hóa mô phỏng hệ N vật thể hấp dẫn
 * ============================================================
 */

#include <stddef.h>

/* ---- Hằng số vật lý ---- */
#define G_CONST     6.674e-11   /* Hằng số hấp dẫn (m³/kg/s²) */
#define SOFTENING   1e-4        /* Epsilon tránh chia cho 0 khi r→0 */
#define DT          0.01        /* Bước thời gian mô phỏng (s) */

/* ---- Giới hạn số hạt ---- */
#define N_MIN       100
#define N_MAX       100000
#define N_DEFAULT   5000

/* ---- Chế độ chạy ---- */
typedef enum {
    MODE_SERIAL   = 0,  /* Tuần tự — baseline */
    MODE_PARALLEL = 1,  /* Song song OpenMP  */
    MODE_CUDA     = 2   /* Song song CUDA (lần 2) */
} RunMode;

/* ---- Cấu trúc một hạt (Structure of Arrays thân thiện với cache) ---- */
/*
 * Dùng SoA (Structure of Arrays) thay vì AoS (Array of Structures):
 *   AoS: [x0,y0,z0,vx0,vy0,vz0, x1,y1,z1,...] — truy cập không liên tục
 *   SoA: [x0,x1,x2,...] [y0,y1,y2,...] [z0,z1,z2,...] — cache-friendly
 * → Tăng hiệu năng cache khi song song hóa
 */
typedef struct {
    double *x,  *y,  *z;     /* Vị trí */
    double *vx, *vy, *vz;    /* Vận tốc */
    double *fx, *fy, *fz;    /* Lực tổng hợp */
    double *mass;             /* Khối lượng */
    int     n;                /* Số hạt */
} ParticleSystem;

/* ---- Thống kê bảo toàn ---- */
typedef struct {
    double kinetic;     /* Động năng   K = Σ½mv² */
    double potential;   /* Thế năng    U = -Σ Gm₁m₂/r */
    double total;       /* Tổng năng lượng E = K + U */
    double momentum_x;  /* Động lượng theo x */
    double momentum_y;
    double momentum_z;
} Conservation;

/* ---- API khởi tạo và giải phóng ---- */
ParticleSystem* particle_create(int n);
void            particle_free(ParticleSystem *sys);

/* Khởi tạo phân bố hạt theo các mô hình */
void particle_init_random(ParticleSystem *sys, unsigned int seed);
void particle_init_galaxy(ParticleSystem *sys, unsigned int seed);  /* Demo đẹp */
void particle_init_solar (ParticleSystem *sys);                      /* Hệ Mặt Trời */

/* Tính các đại lượng bảo toàn để kiểm thử */
Conservation particle_conservation(const ParticleSystem *sys);

/* In thông tin hệ */
void particle_print_info(const ParticleSystem *sys);

#endif /* PARTICLE_H */
