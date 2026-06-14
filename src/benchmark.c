/*
 * benchmark.c -- Do hieu nang, Speedup, Efficiency
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include "benchmark.h"
#include "particle.h"
#include "physics.h"
#include "integrator.h"

double get_wall_time(void) {
    return omp_get_wtime();
}

double get_cpu_time(void) {
    return (double)clock() / CLOCKS_PER_SEC;
}

/* ~20 FLOP moi cap (i,j) */
double calc_gflops(int N, int steps, double time_sec) {
    double n_pairs   = (double)N * (N - 1) / 2.0;
    double total_flop = n_pairs * 20.0 * steps;
    return total_flop / time_sec / 1e9;
}

/* ----------------------------------------------------------------
 * benchmark_run
 * Chay serial + nhieu muc thread, moi cau hinh lap REPEAT lan
 * ---------------------------------------------------------------- */
BenchTable benchmark_run(int N, int steps,
                          int *thread_counts, int num_thread_tests)
{
    BenchTable table = { .count = 0 };
    const int REPEAT = 3;

    printf("\n[BENCHMARK] N=%d hat, %d buoc, lap %dx\n", N, steps, REPEAT);
    printf("-----------------------------------------------------\n");

    ParticleSystem *sys = particle_create(N);
    if (!sys) {
        fprintf(stderr, "[ERROR] Khong cap phat duoc he hat N=%d\n", N);
        return table;
    }

    /* ---- Do serial ---- */
    double best_serial = 1e18;
    for (int r = 0; r < REPEAT; r++) {
        particle_init_random(sys, 42);   /* init im lang (no print) */
        double t0 = get_wall_time();
        for (int s = 0; s < steps; s++) {
            physics_compute_forces_serial(sys);
            integrator_leapfrog_kick(sys, DT);
            integrator_leapfrog_drift(sys, DT);
            integrator_leapfrog_kick(sys, DT);
        }
        double t1 = get_wall_time();
        if ((t1 - t0) < best_serial) best_serial = t1 - t0;
    }

    BenchResult *r0 = &table.rows[table.count++];
    r0->N           = N;  r0->steps = steps;
    r0->num_threads = 1;  r0->time_sec = best_serial;
    r0->speedup     = 1.0; r0->efficiency = 100.0;
    r0->gflops      = calc_gflops(N, steps, best_serial);

    printf("  O(N^2) Sequential | %7.4f s | (Baseline cu)           | %.2f GFLOPS\n",
           best_serial, r0->gflops);

    /* ---- Đo 1 luồng Barnes-Hut ---- */
    double best_bh_serial = 1e18;
    for (int r = 0; r < REPEAT; r++) {
        particle_init_random(sys, 42);
        double t0 = get_wall_time();
        for (int s = 0; s < steps; s++) {
            physics_compute_forces_bh(sys, 1);
            integrator_leapfrog_kick(sys, DT);
            integrator_leapfrog_drift(sys, DT);
            integrator_leapfrog_kick(sys, DT);
        }
        double t1 = get_wall_time();
        if ((t1 - t0) < best_bh_serial) best_bh_serial = t1 - t0;
    }

    BenchResult *r1 = &table.rows[table.count++];
    r1->N           = N;  r1->steps = steps;
    r1->num_threads = 1;  r1->time_sec = best_bh_serial;
    r1->speedup     = best_serial / best_bh_serial; // Speedup thuật toán
    r1->efficiency  = 100.0;
    r1->gflops      = calc_gflops(N, steps, best_bh_serial);

    printf("  BH Sequential 1T  | %7.4f s | Speedup (Algo): %5.2fx | (Baseline moi)\n",
           best_bh_serial, r1->speedup);

    /* ---- Do song song voi nhieu muc thread (Barnes-Hut) ---- */
    for (int t = 0; t < num_thread_tests; t++) {
        int nthreads = thread_counts[t];
        double best_par = 1e18;
        for (int r = 0; r < REPEAT; r++) {
            particle_init_random(sys, 42);
            double t0 = get_wall_time();
            for (int s = 0; s < steps; s++) {
                physics_compute_forces_bh(sys, nthreads);
                integrator_leapfrog_kick(sys, DT);
                integrator_leapfrog_drift(sys, DT);
                integrator_leapfrog_kick(sys, DT);
            }
            double t1 = get_wall_time();
            if ((t1 - t0) < best_par) best_par = t1 - t0;
        }

        BenchResult *ri  = &table.rows[table.count++];
        ri->N            = N;  ri->steps = steps;
        ri->num_threads  = nthreads;
        ri->time_sec     = best_par;
        // Tính Speedup phần cứng: So sánh BH Par với BH Serial
        ri->speedup      = best_bh_serial / best_par;
        ri->efficiency   = (best_bh_serial / best_par) / nthreads * 100.0;
        ri->gflops       = calc_gflops(N, steps, best_par);

        printf("  BH Par   %3dT  | %7.4f s | Speedup (HW)  : %5.2fx | Eff: %5.1f%%\n",
               nthreads, best_par, ri->speedup, ri->efficiency);
    }

    printf("-----------------------------------------------------\n");
    particle_free(sys);
    return table;
}

/* In bang ket qua (ASCII thuần) */
void benchmark_print_table(const BenchTable *t) {
    printf("\n+-------------+----------+----------+---------+----------+\n");
    printf("|   Threads   |   Time   | Speedup  |   Eff%%  |  GFLOPS  |\n");
    printf("+-------------+----------+----------+---------+----------+\n");
    for (int i = 0; i < t->count; i++) {
        const BenchResult *r = &t->rows[i];
        printf("|  %-11d| %7.4f s |  %5.2fx  | %6.1f%% |  %6.2f  |\n",
               r->num_threads, r->time_sec, r->speedup,
               r->efficiency, r->gflops);
    }
    printf("+-------------+----------+----------+---------+----------+\n");
}

void benchmark_export_csv(const BenchTable *t, const char *filename) {
    FILE *f = fopen(filename, "w");
    if (!f) { perror("Khong mo duoc CSV"); return; }
    fprintf(f, "threads,time_sec,speedup,efficiency,gflops,N,steps\n");
    for (int i = 0; i < t->count; i++) {
        const BenchResult *r = &t->rows[i];
        fprintf(f, "%d,%.6f,%.4f,%.2f,%.4f,%d,%d\n",
                r->num_threads, r->time_sec, r->speedup,
                r->efficiency, r->gflops, r->N, r->steps);
    }
    fclose(f);
    printf("[CSV] Da xuat: %s\n", filename);
}

void benchmark_print_amdahl(double s) {
    printf("\n[AMDAHL'S LAW]  Phan tuan tu s = %.0f%%\n", s * 100.0);
    printf("---------------------------------------------\n");
    printf("  %-8s | %-16s\n", "Threads", "Speedup ly thuyet");
    
    int max_t = omp_get_max_threads();
    int current = 1;
    while (current <= max_t) {
        double sp = 1.0 / (s + (1.0 - s) / current);
        printf("  %-8d | %.2fx\n", current, sp);
        if (current == max_t) break;
        current *= 2;
        if (current > max_t) {
            current = max_t;
        }
    }
    
    printf("  %-8s | %.2fx  (gioi han toi da)\n", "inf", 1.0 / s);
    printf("---------------------------------------------\n");
}
