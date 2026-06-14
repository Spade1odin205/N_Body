#!/bin/bash
# ============================================================
#  run_cuda_bench.sh — Build & chạy benchmark CUDA N-Body
#  Sử dụng: bash run_cuda_bench.sh
# ============================================================

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

BIN="./nbody_cuda_bench"
SRC="nbody_benchmark_cuda.cu"
LOG="../results_cuda.txt"

# ---- Tự động tìm nvcc ----
NVCC=$(which nvcc 2>/dev/null || \
       ls /usr/local/cuda*/bin/nvcc 2>/dev/null | tail -1 || \
       ls /usr/cuda*/bin/nvcc 2>/dev/null | tail -1 || \
       ls /opt/cuda*/bin/nvcc 2>/dev/null | tail -1 || \
       echo "")

if [ -z "$NVCC" ]; then
    echo "=============================================="
    echo " LOI: Khong tim thay nvcc!"
    echo " Cai dat CUDA Toolkit:"
    echo "   Ubuntu/Debian:"
    echo "     sudo apt install nvidia-cuda-toolkit"
    echo "   Hoac tai tu: https://developer.nvidia.com/cuda-downloads"
    echo "   Sau do them vao PATH:"
    echo "     export PATH=/usr/local/cuda/bin:\$PATH"
    echo "=============================================="
    exit 1
fi

echo "=============================================="
echo " Kiem tra nvcc: $NVCC"
echo "=============================================="
"$NVCC" --version

# Tự động detect compute capability từ nvidia-smi
ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.')
if [ -z "$ARCH" ]; then
    ARCH="75"   # fallback GTX 1650
fi
echo " GPU Compute capability: sm_${ARCH}"

echo ""
echo "=============================================="
echo " Bien dich..."
echo "=============================================="
"$NVCC" -O3 -arch=sm_${ARCH} \
        -o "$BIN" "$SRC" \
        -lm \
        2>&1

echo " OK: $BIN"

echo ""
echo "=============================================="
echo " Chay benchmark (ket qua luu vao $LOG)"
echo "=============================================="
"$BIN" 2>&1 | tee "$LOG"

echo ""
echo "Hoan thanh. Ket qua: $LOG"
