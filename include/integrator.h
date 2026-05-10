#ifndef INTEGRATOR_H
#define INTEGRATOR_H

/*
 * ============================================================
 *  integrator.h — Tích phân thời gian (time integration)
 *
 *  Các phương pháp:
 *    Euler  : đơn giản nhất, O(dt) — chỉ dùng để verify
 *    Leapfrog: bảo toàn năng lượng tốt hơn, O(dt²) — dùng chính
 * ============================================================
 */

#include "particle.h"

/*
 * Leapfrog (Velocity Verlet) — bảo toàn năng lượng tốt nhất
 *
 *  v(t + dt/2) = v(t) + a(t) × dt/2        [kick]
 *  x(t + dt)   = x(t) + v(t + dt/2) × dt   [drift]
 *  tính F(x(t+dt)) → a(t+dt)
 *  v(t + dt)   = v(t + dt/2) + a(t+dt)×dt/2 [kick]
 *
 * Song song hóa: bước kick và drift đều là O(N) độc lập → parallel for
 */
void integrator_leapfrog_kick (ParticleSystem *sys, double dt);  /* bước 1 và 3 */
void integrator_leapfrog_drift(ParticleSystem *sys, double dt);  /* bước 2 */

/* Euler đơn giản — chỉ dùng trong verify và so sánh */
void integrator_euler(ParticleSystem *sys, double dt);

#endif /* INTEGRATOR_H */
