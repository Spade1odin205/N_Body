# ============================================================
#  Makefile -- N-Body OpenMP + CUDA Project
#  Su dung:
#    make              -- Bien dich CPU (OpenMP)
#    make run_verify   -- Kiem tra ket qua
#    make run_bench    -- Benchmark nhanh
#    make run_sim      -- Mo phong ASCII
#    make cuda_bench   -- Build & chay benchmark CUDA 4 kich ban
#    make clean
# ============================================================

# ---- Cau hinh CUDA ----
NVCC     = nvcc
CUDA_ARCH = $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.' || echo 75)
CUDA_SRC  = cuda/nbody_benchmark_cuda.cu
CUDA_BIN  = cuda/nbody_cuda_bench

CC      = gcc
CFLAGS  = -O2 -fopenmp -Wall -I include
LDFLAGS = -lm
SRC     = src/particle.c src/physics_serial.c src/physics_omp.c \
          src/physics_barnes_hut.c src/integrator.c src/benchmark.c src/io.c src/main.c
TARGET  = nbody

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)
	@echo "Bien dich thanh cong: ./$(TARGET)"

run_verify:
	./$(TARGET) verify -N 2000

run_bench:
	./$(TARGET) benchmark -N 3000 -steps 20 -csv result.csv

run_bench_full:
	./$(TARGET) benchmark -steps 30 -csv result_full.csv

run_sim:
	./$(TARGET) simulate -N 1000 -steps 200 -init galaxy -threads 4

run_compare:
	./$(TARGET) compare -N 2000 -threads 4

# ---- Build CUDA Benchmark ----
cuda_bench: $(CUDA_SRC)
	$(NVCC) -O3 -arch=sm_$(CUDA_ARCH) -o $(CUDA_BIN) $(CUDA_SRC) -lm
	@echo "Build CUDA OK: $(CUDA_BIN)"
	$(CUDA_BIN)

clean:
	rm -f $(TARGET) result*.csv frames/*.dat
	rm -f $(CUDA_BIN) results_cuda.txt

.PHONY: all run_verify run_bench run_bench_full run_sim run_compare cuda_bench clean
