#!/bin/bash
# push_to_github.sh
# Chay script nay trong terminal: bash push_to_github.sh YOUR_TOKEN

set -e
REPO_DIR="/mnt/files/2025.2/LTSS/BTL/N-Body"
TOKEN="$1"

if [ -z "$TOKEN" ]; then
    echo "Usage: bash push_to_github.sh YOUR_PERSONAL_ACCESS_TOKEN"
    echo ""
    echo "Tao token tai:"
    echo "  GitHub > Settings > Developer settings > Personal access tokens > Tokens (classic)"
    echo "  Scope can chon: repo"
    exit 1
fi

cd "$REPO_DIR"

# Config
git config user.name "Spade1odin205"
git config user.email "spade1odin@gmail.com"

# Set remote voi token embed
git remote set-url origin "https://Spade1odin205:${TOKEN}@github.com/Spade1odin205/N_Body.git"

# Stage files
git add cuda/nbody_benchmark_cuda.cu
git add cuda/run_cuda_bench.sh
git add src/physics_barnes_hut.c
git add src/benchmark.c
git add src/main.c
git add Makefile
git add README.txt
git add include/ 2>/dev/null || true

# Commit
git commit -m "Add CUDA 5-version benchmark: Naive, Shared, SoA, Tiled, FastMath

- V1: CUDA Naive (global memory direct)
- V2: CUDA Shared Memory (AoS float4)
- V3: CUDA Shared Memory + SoA
- V4: CUDA Tiled Shared Memory + SoA (template + unroll)
- V5: CUDA Tiled Shared Memory + SoA + Fast Math (__frsqrt_rn)

Tested on GTX 1650 (sm_75). CPU vs GPU: 234x speedup." 2>/dev/null || echo "[INFO] Nothing new to commit"

# Push
echo "Pushing to GitHub..."
git push -u origin main

# Xoa token khoi remote (bao mat)
git remote set-url origin "https://github.com/Spade1odin205/N_Body.git"

echo ""
echo "=== DONE === Push thanh cong!"
echo "Xem tai: https://github.com/Spade1odin205/N_Body"
