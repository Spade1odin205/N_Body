===================================================
  N-Body Simulation -- OpenMP + CUDA
  Mon: Lap trinh Song song
===================================================

TEN DE TAI:
  "Song song hoa Mo phong He N Vat The Hap dan
   voi Barnes-Hut, OpenMP va CUDA"

CAU TRUC THU MUC:
  include/
    particle.h           -- Cau truc du lieu hat, API
    physics.h            -- API tinh luc (serial/OMP/CUDA)
    integrator.h         -- API tich phan thoi gian
    benchmark.h          -- API do hieu nang
    io.h                 -- API xuat du lieu
  src/
    particle.c           -- Khoi tao he hat
    physics_serial.c     -- Tinh luc tuan tu (baseline O(N^2))
    physics_omp.c        -- [CHINH] Song song hoa OpenMP (3 chien luoc)
    physics_barnes_hut.c -- Barnes-Hut O(N log N) + OpenMP
    integrator.c         -- Tich phan Leapfrog (co OMP)
    benchmark.c          -- Do Speedup / Efficiency / GFLOPS
    io.c                 -- Xuat ASCII, CSV
    main.c               -- Diem vao, CLI
  cuda/
    nbody_benchmark_cuda.cu -- Benchmark 6 phien ban CUDA (V1~V6)
    run_cuda_bench.sh       -- Script build & chay tu dong (auto-detect arch)
  Makefile
  README.txt

BIEN DICH:
  CPU (OpenMP):
    make
  CUDA (thu cong):
    nvcc -O3 -arch=sm_75 -o cuda/nbody_cuda_bench cuda/nbody_benchmark_cuda.cu -lm
  CUDA (tu dong, auto-detect GPU arch):
    bash cuda/run_cuda_bench.sh

CHAY CPU (OpenMP + Barnes-Hut):
  ./nbody benchmark  -N 5000 -steps 30 -csv result.csv  -- Do speedup
  ./nbody benchmark2 -N 5000 -threads 8                 -- Algo vs HW speedup
  ./nbody verify     -N 2000                            -- Kiem tra chinh xac
  ./nbody compare    -N 10000 -threads 12               -- So sanh 4 chien luoc OMP
  ./nbody simulate   -N 1000 -init galaxy               -- Mo phong galaxy ASCII

CHAY CUDA (6 phien ban kernel):
  ./cuda/nbody_cuda_bench all -N 50000 -steps 10 -csv result_cuda.csv
  ./cuda/nbody_cuda_bench benchmark -N 100000           -- Chi so sanh 6 kernel
  ./cuda/nbody_cuda_bench scale     -N 100000 -steps 5  -- Scale N voi V4
  ./cuda/nbody_cuda_bench cpugpu    -N 10000 -steps 10  -- CPU vs GPU
  ./cuda/nbody_cuda_bench --help                        -- Xem huong dan

6 PHIEN BAN CUDA:
  V1: Naive                        -- Global memory truc tiep (baseline)
  V2: Shared Memory (AoS)          -- float4 trong shared memory
  V3: Shared Memory + SoA          -- Mang rieng trong shared
  V4: Tiled SM + SoA               -- Template TILE + #pragma unroll [BEST]
  V5: Tiled SM + SoA + Fast Math   -- V4 + __frsqrt_rn()
  V6: SoA + __ldg                  -- Read-only L1 cache, khong shared

KET QUA CHINH (GTX 1650, N=50000):
  V4 nhanh nhat: 314ms, ~796 GFLOPS, 1.18x vs Naive
  CPU vs GPU (N=10000): V1=250x, V4=356x nhanh hon CPU Sequential

GPU:  NVIDIA GeForce GTX 1650 (sm_75 / Turing)
      14 SM | VRAM 3904 MB | 896 CUDA cores

===================================================
