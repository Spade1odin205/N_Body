/*
 * io.c -- Xuat du lieu va truc quan hoa (ASCII thuan)
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "io.h"
#include "particle.h"

void io_save_positions(const ParticleSystem *sys, const char *dir, int step) {
    char path[256];
    snprintf(path, sizeof(path), "%s/step_%06d.dat", dir, step);
    FILE *f = fopen(path, "w");
    if (!f) return;
    fprintf(f, "# step=%d N=%d\n# x y z mass\n", step, sys->n);
    for (int i = 0; i < sys->n; i++)
        fprintf(f, "%.6e %.6e %.6e %.6e\n",
                sys->x[i], sys->y[i], sys->z[i], sys->mass[i]);
    fclose(f);
}

/* Ve ASCII tren terminal -- khong dung Unicode box */
void io_draw_ascii(const ParticleSystem *sys, int step, double sim_time,
                   int W, int H) {
    char *grid = (char*)malloc(W * H);
    if (!grid) return;
    memset(grid, ' ', W * H);

    double xmin = -2.0, xmax = 2.0, ymin = -2.0, ymax = 2.0;
    for (int i = 0; i < sys->n; i++) {
        int col = (int)((sys->x[i] - xmin) / (xmax - xmin) * (W - 1));
        int row = (int)((sys->y[i] - ymin) / (ymax - ymin) * (H - 1));
        row = H - 1 - row;
        if (col >= 0 && col < W && row >= 0 && row < H) {
            char *c = &grid[row * W + col];
            if      (*c == ' ') *c = '.';
            else if (*c == '.') *c = 'o';
            else if (*c == 'o') *c = 'O';
            else                *c = '#';
        }
    }

    printf("\033[2J\033[H");
    printf("N-Body | Step: %d | Time: %.2f\n", step, sim_time);
    /* Khung bang ky tu + va - thuan ASCII */
    printf("+");
    for (int c = 0; c < W; c++) printf("-");
    printf("+\n");
    for (int r = 0; r < H; r++) {
        printf("|");
        for (int c = 0; c < W; c++) printf("%c", grid[r * W + c]);
        printf("|\n");
    }
    printf("+");
    for (int c = 0; c < W; c++) printf("-");
    printf("+\n");
    printf("Nhan Ctrl+C de dung\n");
    free(grid);
}

void io_print_conservation(const ParticleSystem *sys, int step) {
    Conservation c = particle_conservation(sys);
    printf("[Step %5d] E_total=%+.6e  K=%.6e  U=%.6e  |p|=%.2e\n",
           step, c.total, c.kinetic, c.potential,
           sqrt(c.momentum_x*c.momentum_x
              + c.momentum_y*c.momentum_y
              + c.momentum_z*c.momentum_z));
}

void io_write_gnuplot_script(const char *data_dir, int total_steps,
                              const char *out_script) {
    FILE *f = fopen(out_script, "w");
    if (!f) return;
    fprintf(f, "#!/usr/bin/gnuplot\n");
    fprintf(f, "set terminal gif animate delay 5 size 800,600\n");
    fprintf(f, "set output 'nbody.gif'\n");
    fprintf(f, "set xrange [-2:2]\nset yrange [-2:2]\nset size square\n");
    fprintf(f, "do for [i=0:%d:10] {\n", total_steps - 1);
    fprintf(f, "  f = sprintf('%s/step_%%06d.dat', i)\n", data_dir);
    fprintf(f, "  set title sprintf('N-Body Step %%d', i)\n");
    fprintf(f, "  plot f using 1:2 with points pt 7 ps 0.4 notitle\n}\n");
    fclose(f);
    printf("[GNUPLOT] Script: %s  |  Chay: gnuplot %s\n", out_script, out_script);
}

/* Bar chart speedup bang ky tu = thuan ASCII */
void io_print_speedup_chart(const BenchTable *table) {
    printf("\n[SPEEDUP CHART]  (moi '=' ~ %.2fx)\n",
           table->count > 0 ? table->rows[table->count-1].speedup / 40.0 : 0.1);
    int   max_bar = 40;
    double max_sp = 0.01;
    for (int i = 0; i < table->count; i++)
        if (table->rows[i].speedup > max_sp) max_sp = table->rows[i].speedup;

    for (int i = 0; i < table->count; i++) {
        const BenchResult *r = &table->rows[i];
        int len = (int)(r->speedup / max_sp * max_bar);
        if (len < 1) len = 1;
        printf("  %3dT | ", r->num_threads);
        for (int b = 0; b < len; b++) printf("=");
        for (int b = len; b < max_bar; b++) printf(" ");
        printf("| %.2fx\n", r->speedup);
    }
}
