/*
 * integrator.c -- Tich phan thoi gian (Leapfrog)
 * Da sua: bo default(none) de tuong thich MinGW/Windows
 */
#include <omp.h>
#include "integrator.h"
#include "particle.h"

/*
 * Leapfrog Kick: v += (F/m) * dt/2
 *
 * [SONG SONG HOA]: moi i hoan toan doc lap
 * schedule(static): workload deu (moi i nhu nhau)
 */
void integrator_leapfrog_kick(ParticleSystem *sys, double dt) {
    int    n       = sys->n;
    double half_dt = 0.5 * dt;
    int    i;

    #pragma omp parallel for schedule(static) private(i)
    for (i = 0; i < n; i++) {
        double inv_m = 1.0 / sys->mass[i];
        sys->vx[i] += sys->fx[i] * inv_m * half_dt;
        sys->vy[i] += sys->fy[i] * inv_m * half_dt;
        sys->vz[i] += sys->fz[i] * inv_m * half_dt;
    }
}

/*
 * Leapfrog Drift: x += v * dt
 *
 * [SONG SONG HOA]: hoan toan doc lap
 */
void integrator_leapfrog_drift(ParticleSystem *sys, double dt) {
    int n = sys->n;
    int i;

    #pragma omp parallel for schedule(static) private(i)
    for (i = 0; i < n; i++) {
        sys->x[i] += sys->vx[i] * dt;
        sys->y[i] += sys->vy[i] * dt;
        sys->z[i] += sys->vz[i] * dt;
    }
}

void integrator_euler(ParticleSystem *sys, double dt) {
    int n = sys->n;
    for (int i = 0; i < n; i++) {
        double inv_m = 1.0 / sys->mass[i];
        sys->vx[i] += sys->fx[i] * inv_m * dt;
        sys->vy[i] += sys->fy[i] * inv_m * dt;
        sys->vz[i] += sys->fz[i] * inv_m * dt;
        sys->x[i]  += sys->vx[i] * dt;
        sys->y[i]  += sys->vy[i] * dt;
        sys->z[i]  += sys->vz[i] * dt;
    }
}
