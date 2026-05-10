# ============================================================
#  Makefile -- N-Body OpenMP Project
#  Su dung:
#    make          -- Bien dich
#    make run_verify    -- Kiem tra ket qua
#    make run_bench     -- Benchmark nhanh
#    make run_sim       -- Mo phong ASCII
#    make clean
# ============================================================

CC      = gcc
CFLAGS  = -O2 -fopenmp -Wall -I include
LDFLAGS = -lm
SRC     = src/particle.c src/physics_serial.c src/physics_omp.c \
          src/integrator.c src/benchmark.c src/io.c src/main.c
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

clean:
	rm -f $(TARGET) result*.csv frames/*.dat

.PHONY: all run_verify run_bench run_bench_full run_sim run_compare clean
