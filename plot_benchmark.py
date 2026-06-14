"""
plot_benchmark.py -- Ve do thi so sanh speedup
N-Body Simulation: OpenMP + CUDA

Cai dat: pip install matplotlib numpy
Chay:    python3 plot_benchmark.py
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

# ============================================================
#  Du lieu benchmark (lay tu ket qua thuc nghiem)
# ============================================================

# --- OpenMP + Barnes-Hut (N=10000, Steps=10) ---
omp_threads   = [1,    1,     2,     4,     8,     12   ]
omp_labels    = ['Sequential\nO(N²)', 'BH\n1T', 'BH\n2T', 'BH\n4T', 'BH\n8T', 'BH\n12T']
omp_time_s    = [3.1907, 1.3738, 0.7407, 0.3747, 0.2413, 0.3299]
omp_speedup   = [1.00,   2.32,   4.30,   8.51,  13.21,   9.67 ]
# Speedup tong hop vs O(N^2) Serial: t_serial / t_bh_par
omp_speedup_total = [t / omp_time_s[0] * omp_time_s[0] / t if i > 0 else 1.0
                     for i, t in enumerate(omp_time_s)]
# Tinh lai: speedup vs O(N^2) baseline
omp_speedup_vs_serial = [omp_time_s[0] / t for t in omp_time_s]

# Amdahl ideal (s=0.05, do 5% phan tuan tu)
amdahl_threads = [1, 2, 4, 8, 12]
s = 0.05
amdahl_ideal   = [1.0 / (s + (1-s)/p) for p in amdahl_threads]

# --- CUDA 6 phien ban (N=50000, Steps=10) ---
cuda_labels  = ['V1\nNaive', 'V2\nShared\n(AoS)', 'V3\nShared\n+SoA',
                'V4\nTiled\n+SoA', 'V5\nTiled\n+FM', 'V6\nSoA\n+ldg']
cuda_time_ms = [369.24, 327.98, 316.16, 314.13, 485.37, 361.59]
cuda_gflops  = [677.05, 762.22, 790.71, 795.84, 515.06, 691.37]
cuda_speedup = [t / cuda_time_ms[0] for t in cuda_time_ms]
# Invert: speedup la thoi gian ngan hon
cuda_speedup = [cuda_time_ms[0] / t for t in cuda_time_ms]

# --- CPU vs GPU (N=10000) ---
cpugpu_labels  = ['CPU\nSequential', 'OpenMP\nBH 8T', 'CUDA V4\nTiled+SoA']
cpugpu_time_ms = [3190.7, 241.3, 13.57]
cpugpu_speedup = [3190.7 / t for t in cpugpu_time_ms]

# --- Scale N voi V4 ---
scale_N      = [1000, 5000, 10000, 50000, 100000]
scale_time   = [0.45, 3.88, 14.97, 311.03, 1248.40]   # ms
scale_gflops = [221.93, 643.87, 667.75, 803.76, 801.02]

# ============================================================
#  Mau sac
# ============================================================
C_BLUE   = '#2196F3'
C_GREEN  = '#4CAF50'
C_ORANGE = '#FF9800'
C_RED    = '#F44336'
C_PURPLE = '#9C27B0'
C_TEAL   = '#009688'
C_GREY   = '#9E9E9E'
C_GOLD   = '#FFC107'

# ============================================================
#  Ve do thi
# ============================================================
fig = plt.figure(figsize=(18, 14))
fig.patch.set_facecolor('#1a1a2e')
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

def style_ax(ax, title, xlabel, ylabel):
    ax.set_facecolor('#16213e')
    ax.set_title(title, color='white', fontsize=12, fontweight='bold', pad=10)
    ax.set_xlabel(xlabel, color='#aaaacc', fontsize=10)
    ax.set_ylabel(ylabel, color='#aaaacc', fontsize=10)
    ax.tick_params(colors='#aaaacc', labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor('#333366')
    ax.grid(True, color='#333366', linestyle='--', alpha=0.5, linewidth=0.8)

# ----------------------------------------------------------
#  1. OpenMP Speedup vs Threads (tong the vs O(N^2) baseline)
# ----------------------------------------------------------
ax1 = fig.add_subplot(gs[0, 0])
style_ax(ax1, 'OpenMP + BH Speedup\n(N=10,000 vs O(N²) baseline)', 'Phuong phap', 'Speedup (x)')

colors_omp = [C_GREY, C_BLUE, C_GREEN, C_TEAL, C_ORANGE, C_PURPLE]
bars = ax1.bar(omp_labels, omp_speedup_vs_serial, color=colors_omp,
               edgecolor='white', linewidth=0.5, alpha=0.85)
for bar, val in zip(bars, omp_speedup_vs_serial):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.15,
             f'{val:.2f}x', ha='center', va='bottom', color='white',
             fontsize=8, fontweight='bold')
ax1.axhline(y=1.0, color=C_GREY, linestyle='--', linewidth=1, alpha=0.7, label='Baseline')
ax1.set_ylim(0, max(omp_speedup_vs_serial) * 1.25)
ax1.legend(facecolor='#16213e', labelcolor='white', fontsize=8)

# ----------------------------------------------------------
#  2. Amdahl's Law: Ly thuyet vs Thuc te
# ----------------------------------------------------------
ax2 = fig.add_subplot(gs[0, 1])
style_ax(ax2, "Amdahl's Law vs Thực tế\n(BH, s=5%, N=10,000)", 'So threads', 'Speedup (x)')

hw_threads = [1, 2, 4, 8, 12]
hw_actual  = [omp_time_s[1] / omp_time_s[t_idx]
              for t_idx in [1, 2, 3, 4, 5]]  # BH speedup vs BH-serial-1T

ax2.plot(amdahl_threads, amdahl_ideal, 'o--', color=C_ORANGE,
         linewidth=2, markersize=6, label='Ly thuyet (Amdahl)')
ax2.plot(hw_threads, hw_actual, 's-', color=C_GREEN,
         linewidth=2, markersize=7, label='Thuc te (BH+OMP)')
ax2.plot(amdahl_threads, amdahl_threads, '^:', color=C_GREY,
         linewidth=1, markersize=5, alpha=0.5, label='Ly tuong (linear)')
ax2.fill_between(amdahl_threads, hw_actual, amdahl_ideal,
                 alpha=0.1, color=C_RED, label='Hieu qua mat di')

for x, y in zip(hw_threads, hw_actual):
    ax2.annotate(f'{y:.2f}x', (x, y), textcoords="offset points",
                 xytext=(5, 5), color='#aaffaa', fontsize=8)

ax2.set_ylim(0, max(amdahl_threads) * 1.1)
ax2.legend(facecolor='#16213e', labelcolor='white', fontsize=8)
ax2.set_xticks(hw_threads)

# ----------------------------------------------------------
#  3. CUDA 6 phien ban: Speedup va GFLOPS
# ----------------------------------------------------------
ax3 = fig.add_subplot(gs[0, 2])
style_ax(ax3, 'CUDA 6 Phiên Bản — Speedup\n(N=50,000, vs V1 Naive)', 'Phien ban', 'Speedup (x)')

cuda_colors = [C_GREY, C_BLUE, C_GREEN, C_GOLD, C_RED, C_TEAL]
bars3 = ax3.bar(cuda_labels, cuda_speedup, color=cuda_colors,
                edgecolor='white', linewidth=0.5, alpha=0.85)
for bar, val in zip(bars3, cuda_speedup):
    color_txt = 'white' if val >= 0.9 else C_RED
    ax3.text(bar.get_x() + bar.get_width()/2,
             max(bar.get_height(), 0) + 0.01,
             f'{val:.2f}x', ha='center', va='bottom',
             color=color_txt, fontsize=8, fontweight='bold')
ax3.axhline(y=1.0, color='white', linestyle='--', linewidth=1, alpha=0.6)
ax3.set_ylim(0, max(cuda_speedup) * 1.3)

# Danh dau BEST
best_idx = cuda_speedup.index(max(cuda_speedup))
bars3[best_idx].set_edgecolor(C_GOLD)
bars3[best_idx].set_linewidth(2.5)

# ----------------------------------------------------------
#  4. CUDA GFLOPS theo phien ban
# ----------------------------------------------------------
ax4 = fig.add_subplot(gs[1, 0])
style_ax(ax4, 'CUDA 6 Phiên Bản — GFLOPS\n(N=50,000)', 'Phien ban', 'GFLOPS')

bars4 = ax4.bar(cuda_labels, cuda_gflops, color=cuda_colors,
                edgecolor='white', linewidth=0.5, alpha=0.85)
for bar, val in zip(bars4, cuda_gflops):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
             f'{val:.0f}', ha='center', va='bottom', color='white',
             fontsize=8, fontweight='bold')
bars4[best_idx].set_edgecolor(C_GOLD)
bars4[best_idx].set_linewidth(2.5)
ax4.set_ylim(0, max(cuda_gflops) * 1.25)

# ----------------------------------------------------------
#  5. CPU vs GPU Speedup
# ----------------------------------------------------------
ax5 = fig.add_subplot(gs[1, 1])
style_ax(ax5, 'CPU / OpenMP+BH / CUDA\n(N=10,000, so voi CPU Sequential)', 'Thuat toan', 'Speedup (x)')

cpugpu_colors = [C_GREY, C_GREEN, C_GOLD]
bars5 = ax5.bar(cpugpu_labels, cpugpu_speedup, color=cpugpu_colors,
                edgecolor='white', linewidth=0.5, alpha=0.85, width=0.5)
for bar, val in zip(bars5, cpugpu_speedup):
    ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
             f'{val:.1f}x', ha='center', va='bottom', color='white',
             fontsize=10, fontweight='bold')
ax5.set_yscale('log')
ax5.set_ylabel('Speedup (log scale)', color='#aaaacc', fontsize=10)
ax5.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
    lambda x, _: f'{x:.0f}x'))

# ----------------------------------------------------------
#  6. Scale N voi V4: GFLOPS
# ----------------------------------------------------------
ax6 = fig.add_subplot(gs[1, 2])
style_ax(ax6, 'CUDA V4 — Scale N\n(GFLOPS theo N)', 'N (so hat)', 'GFLOPS')

ax6.plot(scale_N, scale_gflops, 'o-', color=C_GOLD,
         linewidth=2.5, markersize=8, markerfacecolor=C_ORANGE,
         markeredgecolor='white', markeredgewidth=1.5)
ax6.fill_between(scale_N, 0, scale_gflops, alpha=0.15, color=C_GOLD)
for x, y in zip(scale_N, scale_gflops):
    ax6.annotate(f'{y:.0f}', (x, y), textcoords="offset points",
                 xytext=(5, 5), color='#ffee99', fontsize=8)

ax6.axhline(y=max(scale_gflops), color=C_RED, linestyle='--',
            linewidth=1, alpha=0.6, label=f'Peak: {max(scale_gflops):.0f} GFLOPS')
ax6.set_xscale('log')
ax6.set_xticks(scale_N)
ax6.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax6.set_ylim(0, max(scale_gflops) * 1.25)
ax6.legend(facecolor='#16213e', labelcolor='white', fontsize=9)

# ----------------------------------------------------------
#  Title tong
# ----------------------------------------------------------
fig.suptitle('N-Body Simulation — Kết Quả Benchmark Toàn Diện\n'
             'OpenMP (Barnes-Hut) + CUDA (6 Phiên Bản) | GTX 1650 sm_75',
             color='white', fontsize=14, fontweight='bold', y=0.98)

# ----------------------------------------------------------
#  Luu file
# ----------------------------------------------------------
out = '/mnt/files/2025.2/LTSS/BTL/N-Body/benchmark_results.png'
plt.savefig(out, dpi=150, bbox_inches='tight',
            facecolor=fig.get_facecolor())
print(f'[OK] Da luu: {out}')
plt.close()
