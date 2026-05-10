#ifndef BENCHMARK_H
#define BENCHMARK_H

/*
 * ============================================================
 *  benchmark.h — Đo hiệu năng và tính Speedup / Efficiency
 * ============================================================
 */

#include <stddef.h>

/* ---- Kết quả 1 lần đo ---- */
typedef struct {
    double time_sec;        /* Thời gian (giây) */
    double gflops;          /* Hiệu năng (tỷ FLOP/giây) */
    double speedup;         /* So với serial */
    double efficiency;      /* Speedup / num_threads × 100% */
    int    num_threads;
    int    N;               /* Số hạt */
    int    steps;           /* Số bước mô phỏng */
} BenchResult;

/* ---- Bảng kết quả đầy đủ ---- */
#define MAX_BENCH_ROWS 64
typedef struct {
    BenchResult rows[MAX_BENCH_ROWS];
    int         count;
} BenchTable;

/* ---- API ---- */
double get_wall_time(void);     /* Đồng hồ thực (wall clock) */
double get_cpu_time(void);      /* Thời gian CPU */

/* Tính FLOP/s: mỗi cặp (i,j) tốn ~20 FLOP */
double calc_gflops(int N, int steps, double time_sec);

/* Chạy benchmark đầy đủ: serial + nhiều mức thread */
BenchTable benchmark_run(int N, int steps,
                         int *thread_counts, int num_thread_tests);

/* In bảng kết quả ra stdout */
void benchmark_print_table(const BenchTable *table);

/* Xuất CSV để vẽ biểu đồ */
void benchmark_export_csv(const BenchTable *table, const char *filename);

/* In phân tích Amdahl */
void benchmark_print_amdahl(double serial_fraction);

#endif /* BENCHMARK_H */
