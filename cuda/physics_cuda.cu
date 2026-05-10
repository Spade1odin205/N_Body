/*
 * ============================================================
 *  physics_cuda.cu — Tính lực hấp dẫn trên GPU (CUDA)
 *  ĐÂY LÀ FILE CỦA BÁO CÁO LẦN 2
 *
 *  Chiến lược: Tiled shared memory N-Body
 *    - Mỗi thread tính lực cho 1 hạt i
 *    - Dùng shared memory để load tile j vào SMEM
 *    - Giảm global memory bandwidth ~TILE_SIZE lần
 *
 *  Biên dịch:
 *    nvcc -O3 -arch=sm_86 -o nbody_cuda main_cuda.cu physics_cuda.cu
 * ============================================================
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <math.h>

#define BLOCK_SIZE  256     /* Số thread mỗi block */
#define TILE_SIZE   256     /* Kích thước tile shared memory */
#define SOFTENING   1e-4f
#define G_CONST     1.0f    /* Chuẩn hoá */

/* ============================================================
 *  CUDA Kernel: Tính lực N-Body với Shared Memory Tiling
 *
 *  Ý tưởng tiling:
 *    Chia N hạt j thành các tile TILE_SIZE hạt
 *    Mỗi block load 1 tile vào shared memory (nhanh ~100x global)
 *    Tất cả thread trong block dùng chung tile → tiết kiệm bandwidth
 *
 *  Thread phân công:
 *    Thread tid → hạt i = blockIdx.x * BLOCK_SIZE + threadIdx.x
 *    Vòng tile → mỗi tile: tính lực từ TILE_SIZE hạt j
 *
 *  [SONG SONG HOÁ CUDA]:
 *    gridDim.x  = N / BLOCK_SIZE   (số block)
 *    blockDim.x = BLOCK_SIZE       (thread/block)
 *    Tổng: N thread song song, mỗi thread lo 1 hạt i
 * ============================================================ */
__global__ void kernel_compute_forces_tiled(
    float *x,  float *y,  float *z,
    float *fx, float *fy, float *fz,
    float *mass, int N)
{
    /* [CUDA PARALLEL] Mỗi thread xử lý 1 hạt i */
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    /* Shared memory: lưu tile hạt j */
    __shared__ float xs[TILE_SIZE], ys[TILE_SIZE], zs[TILE_SIZE], ms[TILE_SIZE];

    float xi, yi, zi, fxi = 0.0f, fyi = 0.0f, fzi = 0.0f;
    if (i < N) {
        xi = x[i]; yi = y[i]; zi = z[i];
    }

    /* Vòng qua từng tile của hạt j */
    for (int tile = 0; tile < (N + TILE_SIZE - 1) / TILE_SIZE; tile++) {

        /* Load tile vào shared memory — mỗi thread load 1 phần tử */
        int j_tile = tile * TILE_SIZE + threadIdx.x;
        if (j_tile < N) {
            xs[threadIdx.x] = x[j_tile];
            ys[threadIdx.x] = y[j_tile];
            zs[threadIdx.x] = z[j_tile];
            ms[threadIdx.x] = mass[j_tile];
        } else {
            xs[threadIdx.x] = ys[threadIdx.x] = zs[threadIdx.x] = 0.0f;
            ms[threadIdx.x] = 0.0f;
        }

        __syncthreads();  /* Đảm bảo tất cả thread đã load xong trước khi tính */

        /* Tính lực từ tất cả hạt trong tile — dùng shared memory */
        if (i < N) {
            #pragma unroll 8  /* Unroll 8 lần để tăng ILP */
            for (int k = 0; k < TILE_SIZE; k++) {
                float dx = xs[k] - xi;
                float dy = ys[k] - yi;
                float dz = zs[k] - zi;
                float r2 = dx*dx + dy*dy + dz*dz + SOFTENING*SOFTENING;

                /* rsqrtf: phần cứng GPU tính 1/sqrt nhanh hơn nhiều */
                float inv_r  = rsqrtf(r2);
                float inv_r3 = inv_r * inv_r * inv_r;
                float f = ms[k] * inv_r3;

                fxi += f * dx;
                fyi += f * dy;
                fzi += f * dz;
            }
        }

        __syncthreads();  /* Chờ tất cả thread dùng xong tile trước khi load tile mới */
    }

    /* Ghi kết quả ra global memory */
    if (i < N) {
        fx[i] = fxi;
        fy[i] = fyi;
        fz[i] = fzi;
    }
}

/* ============================================================
 *  Host function: Quản lý bộ nhớ GPU và gọi kernel
 * ============================================================ */

/* Con trỏ GPU (device memory) */
static float *d_x, *d_y, *d_z;
static float *d_fx, *d_fy, *d_fz;
static float *d_mass;
static int    d_N = 0;
static float *h_x_f, *h_y_f, *h_z_f;      /* Float copy của vị trí host */
static float *h_fx_f, *h_fy_f, *h_fz_f;   /* Float copy kết quả */

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "[CUDA ERROR] %s:%d — %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

void physics_cuda_init(int N) {
    d_N = N;
    size_t sz = N * sizeof(float);

    /* Cấp phát GPU memory */
    CUDA_CHECK(cudaMalloc(&d_x,    sz));
    CUDA_CHECK(cudaMalloc(&d_y,    sz));
    CUDA_CHECK(cudaMalloc(&d_z,    sz));
    CUDA_CHECK(cudaMalloc(&d_fx,   sz));
    CUDA_CHECK(cudaMalloc(&d_fy,   sz));
    CUDA_CHECK(cudaMalloc(&d_fz,   sz));
    CUDA_CHECK(cudaMalloc(&d_mass, sz));

    /* Buffer float trên host (double→float conversion) */
    h_x_f  = (float*)malloc(sz); h_y_f  = (float*)malloc(sz);
    h_z_f  = (float*)malloc(sz); h_fx_f = (float*)malloc(sz);
    h_fy_f = (float*)malloc(sz); h_fz_f = (float*)malloc(sz);

    printf("[CUDA] Khởi tạo GPU memory: %.2f MB\n",
           7.0 * sz / (1024.0 * 1024.0));

    /* In thông tin GPU */
    int dev;
    cudaDeviceProp prop;
    cudaGetDevice(&dev);
    cudaGetDeviceProperties(&prop, dev);
    printf("[CUDA] GPU: %s | SM: %d | Mem: %.0f MB\n",
           prop.name, prop.multiProcessorCount,
           prop.totalGlobalMem / (1024.0 * 1024.0));
}

void physics_cuda_cleanup(void) {
    cudaFree(d_x);  cudaFree(d_y);  cudaFree(d_z);
    cudaFree(d_fx); cudaFree(d_fy); cudaFree(d_fz);
    cudaFree(d_mass);
    free(h_x_f); free(h_y_f); free(h_z_f);
    free(h_fx_f); free(h_fy_f); free(h_fz_f);
}

/*
 * Gọi từ code C (double → float → GPU → float → double)
 * Lưu ý: dùng float32 trên GPU để tận dụng SIMD và tốc độ cao hơn
 */
void physics_compute_forces_cuda_host(
    double *x, double *y, double *z,
    double *fx, double *fy, double *fz,
    double *mass, int N)
{
    int n = (N > 0) ? N : d_N;
    size_t sz = n * sizeof(float);

    /* Convert double→float và copy lên GPU */
    for (int i = 0; i < n; i++) {
        h_x_f[i] = (float)x[i];
        h_y_f[i] = (float)y[i];
        h_z_f[i] = (float)z[i];
    }

    CUDA_CHECK(cudaMemcpy(d_x,    h_x_f, sz, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y,    h_y_f, sz, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_z,    h_z_f, sz, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mass, h_x_f, sz, cudaMemcpyHostToDevice));

    /* Cấu hình grid: mỗi thread 1 hạt i */
    int gridSize  = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int blockSize = BLOCK_SIZE;
    size_t smem   = TILE_SIZE * 4 * sizeof(float);  /* xs, ys, zs, ms */

    /* [CUDA KERNEL LAUNCH] — điểm song song hóa chính */
    kernel_compute_forces_tiled<<<gridSize, blockSize, smem>>>(
        d_x, d_y, d_z, d_fx, d_fy, d_fz, d_mass, n);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());  /* Chờ GPU xong */

    /* Copy kết quả về host + convert float→double */
    CUDA_CHECK(cudaMemcpy(h_fx_f, d_fx, sz, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_fy_f, d_fy, sz, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_fz_f, d_fz, sz, cudaMemcpyDeviceToHost));

    for (int i = 0; i < n; i++) {
        fx[i] = (double)h_fx_f[i];
        fy[i] = (double)h_fy_f[i];
        fz[i] = (double)h_fz_f[i];
    }
}
