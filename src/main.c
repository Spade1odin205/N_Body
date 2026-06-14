/*
 * main.c -- Diem vao chuong trinh N-Body OpenMP
 *
 * Su dung:
 *   ./nbody benchmark  [-N <so>] [-steps <so>] [-csv <file>]
 *   ./nbody simulate   [-N <so>] [-steps <so>] [-threads <so>] [-init galaxy|random] [-save]
 *   ./nbody verify     [-N <so>]
 *   ./nbody compare    [-N <so>] [-threads <so>]
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

#include "particle.h"
#include "physics.h"
#include "integrator.h"
#include "benchmark.h"
#include "io.h"

#define DEFAULT_N       3000
#define DEFAULT_STEPS   50

static void print_usage(const char *prog) {
    printf("Su dung: %s <che_do> [tuy_chon]\n\n", prog);
    printf("Che do:\n");
    printf("  benchmark  -- Do speedup voi nhieu muc thread\n");
    printf("  benchmark2 -- So sanh Tang toc Thuat toan vs Phan cung\n");
    printf("  simulate   -- Mo phong truc quan ASCII\n");
    printf("  verify     -- Kiem tra serial == parallel\n");
    printf("  compare    -- So sanh 4 chien luoc song song hoa\n\n");
    printf("Tuy chon:\n");
    printf("  -N <so>        So hat (mac dinh: %d)\n", DEFAULT_N);
    printf("  -steps <so>    So buoc (mac dinh: %d)\n", DEFAULT_STEPS);
    printf("  -threads <so>  So thread (mac dinh: auto)\n");
    printf("  -init random|galaxy\n");
    printf("  -save          Luu vi tri ra file\n");
    printf("  -csv <file>    Xuat CSV\n");
}

/* ----------------------------------------------------------------
 *  BENCHMARK
 * ---------------------------------------------------------------- */
static void mode_benchmark(int N, int steps, const char *csv_file) {
    printf("\n=====================================================\n");
    printf("  BENCHMARK -- N-Body OpenMP\n");
    printf("  OpenMP %d | Max threads: %d\n", _OPENMP, omp_get_max_threads());
    printf("=====================================================\n");

    int max_t = omp_get_max_threads();
    int base_counts[] = {1, 2, 4, 8, 16, 32, 64};
    int thread_counts[10];
    int num_tests = 0;
    
    for (int i = 0; i < 7; i++) {
        if (base_counts[i] < max_t) {
            thread_counts[num_tests++] = base_counts[i];
        } else {
            if (num_tests == 0 || thread_counts[num_tests-1] != max_t) {
                thread_counts[num_tests++] = max_t;
            }
            break;
        }
    }

    int N_arr[4]; int n_arr = 0;
    if (N != DEFAULT_N) {
        N_arr[0] = N; n_arr = 1;
    } else {
        int def[] = {1000, 3000, 5000, 10000};
        for (int i = 0; i < 4; i++) N_arr[i] = def[i];
        n_arr = 4;
    }

    BenchTable last = {0};
    for (int s = 0; s < n_arr; s++) {
        last = benchmark_run(N_arr[s], steps, thread_counts, num_tests);
        benchmark_print_table(&last);
        io_print_speedup_chart(&last);
        benchmark_print_amdahl(0.05);
    }

    if (csv_file) benchmark_export_csv(&last, csv_file);
}

/* ----------------------------------------------------------------
 *  SIMULATE
 * ---------------------------------------------------------------- */
static void mode_simulate(int N, int steps, int nthreads,
                           const char *model, int save) {
    printf("[SIM] N=%d hat, model=%s, threads=%d\n", N, model, nthreads);

    ParticleSystem *sys = particle_create(N);
    if (!sys) return;

    if (strcmp(model, "galaxy") == 0) particle_init_galaxy(sys, 42);
    else                               particle_init_random(sys, 42);

    particle_print_info(sys);
    io_print_conservation(sys, 0);

    physics_compute_forces_omp(sys, nthreads);
    integrator_leapfrog_kick(sys, DT);

    for (int step = 1; step <= steps; step++) {
        /*
         * [SONG SONG HOA] Moi buoc thoi gian:
         *  1. Drift  -- parallel for O(N)
         *  2. Tinh luc -- parallel for O(N^2)  <-- chinh
         *  3. Kick   -- parallel for O(N)
         */
        integrator_leapfrog_drift(sys, DT);
        physics_compute_forces_omp(sys, nthreads);
        integrator_leapfrog_kick(sys, DT);

        if (step % 5 == 0)
            io_draw_ascii(sys, step, step * DT, 60, 20);

        if (step % 50 == 0)
            io_print_conservation(sys, step);

        if (save && step % 10 == 0)
            io_save_positions(sys, "frames", step);
    }

    printf("\n[SIM] Hoan tat %d buoc\n", steps);
    io_print_conservation(sys, steps);
    particle_free(sys);
}

/* ----------------------------------------------------------------
 *  VERIFY
 * ---------------------------------------------------------------- */
static void mode_verify(int N) {
    printf("\n[VERIFY] N=%d -- So sanh serial vs parallel\n", N);

    ParticleSystem *s1 = particle_create(N);
    ParticleSystem *s2 = particle_create(N);
    particle_init_random(s1, 123);
    particle_init_random(s2, 123);

    physics_compute_forces_serial(s1);
    physics_compute_forces_omp(s2, 0);

    double max_err = 0.0, mean_err = 0.0;
    for (int i = 0; i < N; i++) {
        double ex = fabs(s1->fx[i] - s2->fx[i]);
        double ey = fabs(s1->fy[i] - s2->fy[i]);
        double ez = fabs(s1->fz[i] - s2->fz[i]);
        double e  = sqrt(ex*ex + ey*ey + ez*ez);
        mean_err += e;
        if (e > max_err) max_err = e;
    }
    mean_err /= N;

    printf("[VERIFY] Max error  = %.3e\n", max_err);
    printf("[VERIFY] Mean error = %.3e\n", mean_err);
    printf("[VERIFY] Threshold  = 1.00e-10\n");
    if (max_err < 1e-10) printf("[VERIFY] PASS -- Ket qua khop nhau\n");
    else                  printf("[VERIFY] FAIL -- Sai so qua lon!\n");

    particle_free(s1); particle_free(s2);
}

/* ----------------------------------------------------------------
 *  COMPARE -- so sanh 4 chien luoc song song hoa
 * ---------------------------------------------------------------- */
static void mode_compare(int N, int nthreads) {
    printf("\n[COMPARE] N=%d, threads=%d\n", N, nthreads);
    printf("So sanh 4 chien luoc song song hoa:\n");
    printf("---------------------------------------------\n");

    ParticleSystem *sys = particle_create(N);
    if (!sys) return;
    const int REP = 3;

    /* macro do thoi gian 1 chien luoc */
#define BENCH_ONE(label, call) do { \
    double best = 1e18; \
    for (int r = 0; r < REP; r++) { \
        particle_init_random(sys, 42); \
        double t0 = get_wall_time(); call; double t1 = get_wall_time(); \
        if ((t1-t0)<best) best=t1-t0; \
    } \
    printf("  %-28s: %.4f s  (%.2fx)\n", label, best, t_serial/best); \
} while(0)

    /* --- serial baseline --- */
    double t_serial = 1e18;
    for (int r = 0; r < REP; r++) {
        particle_init_random(sys, 42);
        double t0 = get_wall_time();
        physics_compute_forces_serial(sys);
        double t1 = get_wall_time();
        if ((t1-t0) < t_serial) t_serial = t1-t0;
    }
    printf("  %-28s: %.4f s  (1.00x) <-- baseline\n", "Sequential", t_serial);
    t_serial = t_serial;  /* suppress warning */

    BENCH_ONE("1. All-pairs OMP schedule(static)",
              physics_compute_forces_omp_allpairs(sys, nthreads));
    BENCH_ONE("2. Newton3rd + atomic",
              physics_compute_forces_omp_atomic(sys, nthreads));
    BENCH_ONE("3. Private buffer (khuyên dùng)",
              physics_compute_forces_omp(sys, nthreads));
    BENCH_ONE("4. Barnes-Hut + Private buffer",
              physics_compute_forces_bh(sys, nthreads));

#undef BENCH_ONE
    printf("---------------------------------------------\n");
    particle_free(sys);
}

/* ----------------------------------------------------------------
 *  BENCHMARK V2 -- So sánh Tăng tốc thuật toán vs Tăng tốc phần cứng
 * ---------------------------------------------------------------- */
static void mode_benchmark_v2(int N, int nthreads) {
    printf("\n[BENCHMARK V2] N=%d, threads=%d\n", N, nthreads);
    printf("Phân tích: Tăng tốc thuật toán (Barnes-Hut) vs Tăng tốc phần cứng (OpenMP)\n");
    printf("-----------------------------------------------------------------------\n");

    ParticleSystem *sys = particle_create(N);
    if (!sys) return;
    const int REP = 3;
    
    double t_serial_base = 1e18;
    double t_serial_bh = 1e18;
    double t_parallel_base = 1e18;
    double t_parallel_bh = 1e18;
    
    // 1. Base O(N^2) (Thuật toán gốc - 1 luồng)
    for (int r = 0; r < REP; r++) {
        particle_init_random(sys, 42);
        double t0 = get_wall_time();
        physics_compute_forces_serial(sys);
        double t1 = get_wall_time();
        if ((t1-t0) < t_serial_base) t_serial_base = t1-t0;
    }
    printf("  1. Sequential Base O(N^2)  : %.4f s (Baseline)\n", t_serial_base);
    
    // 2. Base Barnes-Hut (Thuật toán BH - 1 luồng)
    for (int r = 0; r < REP; r++) {
        particle_init_random(sys, 42);
        double t0 = get_wall_time();
        physics_compute_forces_bh(sys, 1);
        double t1 = get_wall_time();
        if ((t1-t0) < t_serial_bh) t_serial_bh = t1-t0;
    }
    printf("  2. Sequential Barnes-Hut   : %.4f s (Algorithmic Speedup: %.2fx)\n", 
            t_serial_bh, t_serial_base / t_serial_bh);

    // 3. Parallel O(N^2) (Thuật toán gốc - Đa luồng)
    for (int r = 0; r < REP; r++) {
        particle_init_random(sys, 42);
        double t0 = get_wall_time();
        physics_compute_forces_omp(sys, nthreads);
        double t1 = get_wall_time();
        if ((t1-t0) < t_parallel_base) t_parallel_base = t1-t0;
    }
    printf("  3. Parallel Base O(N^2)     : %.4f s (Parallel Speedup vs 1: %.2fx)\n", 
            t_parallel_base, t_serial_base / t_parallel_base);

    // 4. Parallel Barnes-Hut (Thuật toán BH - Đa luồng)
    for (int r = 0; r < REP; r++) {
        particle_init_random(sys, 42);
        double t0 = get_wall_time();
        physics_compute_forces_bh(sys, nthreads);
        double t1 = get_wall_time();
        if ((t1-t0) < t_parallel_bh) t_parallel_bh = t1-t0;
    }
    printf("  4. Parallel Barnes-Hut      : %.4f s (Parallel Speedup vs 2: %.2fx)\n", 
            t_parallel_bh, t_serial_bh / t_parallel_bh);
            
    printf("-----------------------------------------------------------------------\n");
    printf("=> TỔNG TỐC ĐỘ (Thuật toán + Phần cứng): %.2fx nhanh hơn Baseline!\n", t_serial_base / t_parallel_bh);
    particle_free(sys);
}

/* ----------------------------------------------------------------
 *  MAIN
 * ---------------------------------------------------------------- */
int main(int argc, char *argv[]) {
    if (argc < 2) { print_usage(argv[0]); return 0; }

    int   N        = DEFAULT_N;
    int   steps    = DEFAULT_STEPS;
    int   nthreads = 0;
    int   save     = 0;
    char *model    = "random";
    char *csvfile  = NULL;

    for (int i = 2; i < argc; i++) {
        if      (!strcmp(argv[i],"-N")       && i+1<argc) N        = atoi(argv[++i]);
        else if (!strcmp(argv[i],"-steps")   && i+1<argc) steps    = atoi(argv[++i]);
        else if (!strcmp(argv[i],"-threads") && i+1<argc) nthreads = atoi(argv[++i]);
        else if (!strcmp(argv[i],"-init")    && i+1<argc) model    = argv[++i];
        else if (!strcmp(argv[i],"-csv")     && i+1<argc) csvfile  = argv[++i];
        else if (!strcmp(argv[i],"-save"))                save     = 1;
    }
    if (nthreads <= 0) nthreads = omp_get_max_threads();

    printf("N-Body Simulation | Mode: %-10s | N=%-6d | Steps=%-4d | Threads=%d\n\n",
           argv[1], N, steps, nthreads);

    if      (!strcmp(argv[1],"benchmark")) mode_benchmark(N, steps, csvfile);
    else if (!strcmp(argv[1],"benchmark2")) mode_benchmark_v2(N, nthreads);
    else if (!strcmp(argv[1],"simulate"))  mode_simulate(N, steps, nthreads, model, save);
    else if (!strcmp(argv[1],"verify"))    mode_verify(N);
    else if (!strcmp(argv[1],"compare"))   mode_compare(N, nthreads);
    else { fprintf(stderr,"Che do khong hop le: %s\n", argv[1]); return 1; }

    return 0;
}
