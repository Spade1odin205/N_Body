#ifndef PHYSICS_H
#define PHYSICS_H

/*
 * ============================================================
 *  physics.h — API tính lực hấp dẫn
 *
 *  Cung cấp 3 implementation cùng interface:
 *    1. physics_serial   — O(N²), 1 thread, baseline
 *    2. physics_omp      — O(N²), OpenMP multi-thread (lần 1)
 *    3. physics_cuda     — O(N²), CUDA GPU (lần 2)
 * ============================================================
 */

#include "particle.h"

/*
 * Công thức lực hấp dẫn Newton:
 *
 *         G × mᵢ × mⱼ
 * F_ij = ─────────────────
 *         (r_ij² + ε²)^(3/2)
 *
 * Trong đó ε (softening) tránh singularity khi r→0
 */

/* ================================================================
 *  PHIÊN BẢN TUẦN TỰ — Baseline
 * ================================================================ */
void physics_compute_forces_serial(ParticleSystem *sys);

/* ================================================================
 *  PHIÊN BẢN OPENMP — Song song hóa tầng hạt
 *
 *  Chiến lược song song hóa:
 *    - Vòng ngoài i: chia đều cho T thread (schedule dynamic)
 *    - Dùng Newton's 3rd law: F_ji = -F_ij → giảm ½ tính toán
 *    - reduction tránh race condition khi cộng lực
 *
 *  Tham số:
 *    num_threads: số thread OpenMP (0 = auto detect)
 * ================================================================ */
void physics_compute_forces_omp(ParticleSystem *sys, int num_threads);

/*
 * Phiên bản all-pairs: bỏ Newton 3rd, schedule(static), 100% parallel
 */
void physics_compute_forces_omp_allpairs(ParticleSystem *sys, int num_threads);

/*
 * Phiên bản atomic: Newton 3rd + #pragma omp atomic
 */
void physics_compute_forces_omp_atomic(ParticleSystem *sys, int num_threads);

/*
 * Phiên bản tối ưu dùng reduction array — ít atomic hơn
 * Phù hợp với N lớn (N > 10000)
 */
void physics_compute_forces_omp_reduction(ParticleSystem *sys, int num_threads);

/*
 * Phiên bản thuật toán Barnes-Hut sử dụng Private Buffer
 * O(N log N)
 */
void physics_compute_forces_bh(ParticleSystem *sys, int num_threads);

/* ================================================================
 *  PHIÊN BẢN CUDA — (Lần 2, khai báo ở đây để main.c biết)
 * ================================================================ */
#ifdef USE_CUDA
void physics_compute_forces_cuda(ParticleSystem *sys);
void physics_cuda_init(int device_id);
void physics_cuda_cleanup(void);
#endif

/* ---- Reset lực về 0 trước mỗi bước ---- */
void physics_reset_forces(ParticleSystem *sys);

/* ---- Wrapper thống nhất — chọn implementation theo mode ---- */
void physics_compute_forces(ParticleSystem *sys, RunMode mode, int num_threads);

#endif /* PHYSICS_H */
