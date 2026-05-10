#ifndef IO_H
#define IO_H

/*
 * ============================================================
 *  io.h — Xuất dữ liệu và trực quan hóa
 *
 *  Hỗ trợ:
 *    - Xuất trạng thái hệ ra file .csv / .dat
 *    - Vẽ ASCII realtime trên terminal
 *    - Tạo script gnuplot để vẽ animation
 * ============================================================
 */

#include "particle.h"
#include "benchmark.h"

/* Xuất vị trí hạt ra file (dùng để tạo animation ngoài) */
void io_save_positions(const ParticleSystem *sys, const char *filename,
                       int step);

/* Vẽ ASCII trực tiếp trên terminal — 40×20 ký tự */
void io_draw_ascii(const ParticleSystem *sys, int step, double time,
                   int width, int height);

/* Tạo script gnuplot chạy animation từ các file đã lưu */
void io_write_gnuplot_script(const char *data_dir, int total_steps,
                              const char *output_script);

/* In bảng conservation (bảo toàn năng lượng/động lượng) */
void io_print_conservation(const ParticleSystem *sys, int step);

/* Xuất biểu đồ speedup dạng text bar chart */
void io_print_speedup_chart(const BenchTable *table);

#endif /* IO_H */
