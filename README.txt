===================================================
  N-Body Simulation -- OpenMP + CUDA
  Mon: Lap trinh Song song
===================================================

TEN DE TAI:
  "Song song hoa Mo phong He N Vat The Hap dan
   voi OpenMP va CUDA"

CAU TRUC THU MUC:
  include/
    particle.h      -- Cau truc du lieu hat, API
    physics.h       -- API tinh luc (serial/OMP/CUDA)
    integrator.h    -- API tich phan thoi gian
    benchmark.h     -- API do hieu nang
    io.h            -- API xuat du lieu
  src/
    particle.c      -- Khoi tao he hat
    physics_serial.c -- Tinh luc tuan tu (baseline)
    physics_omp.c   -- [CHINH] Song song hoa OpenMP
    integrator.c    -- Tich phan Leapfrog (co OMP)
    benchmark.c     -- Do Speedup / Efficiency
    io.c            -- Xuat ASCII, gnuplot, CSV
    main.c          -- Diem vao, CLI
  cuda/
    physics_cuda.cu -- [LAN 2] CUDA kernel tiled
  Makefile
  README.txt

BIEN DICH:
  make

CHAY:
  ./nbody verify     -N 2000              -- Kiem tra chinh xac
  ./nbody benchmark  -N 5000 -steps 30    -- Do speedup
  ./nbody simulate   -N 1000 -init galaxy -- Mo phong galaxy
  ./nbody compare    -N 10000 -threads 12   -- So sanh 3 chien luoc

BAO CAO LAN 1 (OpenMP):
  - physics_serial.c  la baseline
  - physics_omp.c     la noi song song hoa chinh (3 chien luoc)
  - integrator.c      song song hoa kick/drift O(N)
  - benchmark.c       do speedup, xuat CSV de ve bieu do

BAO CAO LAN 2 (CUDA):
  - cuda/physics_cuda.cu  -- Tiled shared memory kernel
  - Bien dich: nvcc -O3 -arch=sm_86 ...
===================================================
