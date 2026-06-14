/*
 * nbody_benchmark_cuda.cu
 * 5 Phien Ban CUDA N-Body:
 *   V1: Naive
 *   V2: Shared Memory
 *   V3: Shared Memory + SoA
 *   V4: Tiled Shared Memory + SoA
 *   V5: Tiled Shared Memory + SoA + Fast Math
 *
 * Bien dich: nvcc -O3 -arch=sm_75 -o nbody_cuda_bench nbody_benchmark_cuda.cu -lm
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string.h>

#define SOFTENING  1e-4f
#define STEPS      10
#define REPEAT     3
#define BLK        256

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr,"[CUDA ERR] %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while(0)

static double wall_time(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts);
    return ts.tv_sec + ts.tv_nsec*1e-9;
}

static void init_particles(float *x,float *y,float *z,
                            float *vx,float *vy,float *vz,
                            float *mass,int N,unsigned seed) {
    srand(seed);
    for(int i=0;i<N;i++){
        x[i]=((float)rand()/RAND_MAX-0.5f)*2.f;
        y[i]=((float)rand()/RAND_MAX-0.5f)*2.f;
        z[i]=((float)rand()/RAND_MAX-0.5f)*2.f;
        vx[i]=((float)rand()/RAND_MAX-0.5f)*0.1f;
        vy[i]=((float)rand()/RAND_MAX-0.5f)*0.1f;
        vz[i]=((float)rand()/RAND_MAX-0.5f)*0.1f;
        mass[i]=1.f/N;
    }
}

/* ============================================================
 *  V1: CUDA Naive — doc thang tu global memory
 * ============================================================ */
__global__ void kernel_v1_naive(
    const float* __restrict__ x,const float* __restrict__ y,const float* __restrict__ z,
    const float* __restrict__ mass,float *fx,float *fy,float *fz,int N)
{
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N) return;
    float xi=x[i],yi=y[i],zi=z[i],fxi=0,fyi=0,fzi=0;
    for(int j=0;j<N;j++){
        float dx=x[j]-xi,dy=y[j]-yi,dz=z[j]-zi;
        float r2=dx*dx+dy*dy+dz*dz+SOFTENING*SOFTENING;
        float inv_r3=rsqrtf(r2)*rsqrtf(r2)*rsqrtf(r2);
        float f=mass[j]*inv_r3;
        fxi+=f*dx; fyi+=f*dy; fzi+=f*dz;
    }
    fx[i]=fxi; fy[i]=fyi; fz[i]=fzi;
}

/* ============================================================
 *  V2: CUDA Shared Memory — AoS (float4) trong shared
 * ============================================================ */
__global__ void kernel_v2_shared(
    const float* __restrict__ x,const float* __restrict__ y,const float* __restrict__ z,
    const float* __restrict__ mass,float *fx,float *fy,float *fz,int N)
{
    __shared__ float4 tile[BLK];
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float xi=0,yi=0,zi=0,fxi=0,fyi=0,fzi=0;
    if(i<N){xi=x[i];yi=y[i];zi=z[i];}
    int ntiles=(N+BLK-1)/BLK;
    for(int t=0;t<ntiles;t++){
        int jg=t*BLK+threadIdx.x;
        float4 p;
        p.x=(jg<N)?x[jg]:0; p.y=(jg<N)?y[jg]:0;
        p.z=(jg<N)?z[jg]:0; p.w=(jg<N)?mass[jg]:0;
        tile[threadIdx.x]=p;
        __syncthreads();
        if(i<N){
            for(int k=0;k<BLK;k++){
                float dx=tile[k].x-xi,dy=tile[k].y-yi,dz=tile[k].z-zi;
                float r2=dx*dx+dy*dy+dz*dz+SOFTENING*SOFTENING;
                float inv_r3=rsqrtf(r2)*rsqrtf(r2)*rsqrtf(r2);
                float f=tile[k].w*inv_r3;
                fxi+=f*dx; fyi+=f*dy; fzi+=f*dz;
            }
        }
        __syncthreads();
    }
    if(i<N){fx[i]=fxi;fy[i]=fyi;fz[i]=fzi;}
}

/* ============================================================
 *  V3: CUDA Shared Memory + SoA — mang rieng trong shared
 * ============================================================ */
__global__ void kernel_v3_shared_soa(
    const float* __restrict__ x,const float* __restrict__ y,const float* __restrict__ z,
    const float* __restrict__ mass,float *fx,float *fy,float *fz,int N)
{
    __shared__ float xs[BLK],ys[BLK],zs[BLK],ms[BLK];
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float xi=0,yi=0,zi=0,fxi=0,fyi=0,fzi=0;
    if(i<N){xi=x[i];yi=y[i];zi=z[i];}
    int ntiles=(N+BLK-1)/BLK;
    for(int t=0;t<ntiles;t++){
        int jg=t*BLK+threadIdx.x;
        if(jg<N){xs[threadIdx.x]=x[jg];ys[threadIdx.x]=y[jg];zs[threadIdx.x]=z[jg];ms[threadIdx.x]=mass[jg];}
        else{xs[threadIdx.x]=ys[threadIdx.x]=zs[threadIdx.x]=ms[threadIdx.x]=0;}
        __syncthreads();
        if(i<N){
            for(int k=0;k<BLK;k++){
                float dx=xs[k]-xi,dy=ys[k]-yi,dz=zs[k]-zi;
                float r2=dx*dx+dy*dy+dz*dz+SOFTENING*SOFTENING;
                float inv_r=rsqrtf(r2);
                float f=ms[k]*inv_r*inv_r*inv_r;
                fxi+=f*dx; fyi+=f*dy; fzi+=f*dz;
            }
        }
        __syncthreads();
    }
    if(i<N){fx[i]=fxi;fy[i]=fyi;fz[i]=fzi;}
}

/* ============================================================
 *  V4: CUDA Tiled Shared Memory + SoA — template TILE
 * ============================================================ */
template<int TILE>
__global__ void kernel_v4_tiled_soa(
    const float* __restrict__ x,const float* __restrict__ y,const float* __restrict__ z,
    const float* __restrict__ mass,float *fx,float *fy,float *fz,int N)
{
    __shared__ float xs[TILE],ys[TILE],zs[TILE],ms[TILE];
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float xi=0,yi=0,zi=0,fxi=0,fyi=0,fzi=0;
    if(i<N){xi=x[i];yi=y[i];zi=z[i];}
    int ntiles=(N+TILE-1)/TILE;
    for(int t=0;t<ntiles;t++){
        int jg=t*TILE+threadIdx.x;
        if(jg<N){xs[threadIdx.x]=x[jg];ys[threadIdx.x]=y[jg];zs[threadIdx.x]=z[jg];ms[threadIdx.x]=mass[jg];}
        else{xs[threadIdx.x]=ys[threadIdx.x]=zs[threadIdx.x]=ms[threadIdx.x]=0;}
        __syncthreads();
        if(i<N){
            #pragma unroll 8
            for(int k=0;k<TILE;k++){
                float dx=xs[k]-xi,dy=ys[k]-yi,dz=zs[k]-zi;
                float r2=dx*dx+dy*dy+dz*dz+SOFTENING*SOFTENING;
                float inv_r=rsqrtf(r2);
                float f=ms[k]*inv_r*inv_r*inv_r;
                fxi+=f*dx; fyi+=f*dy; fzi+=f*dz;
            }
        }
        __syncthreads();
    }
    if(i<N){fx[i]=fxi;fy[i]=fyi;fz[i]=fzi;}
}

/* ============================================================
 *  V5: Tiled Shared Memory + SoA + Fast Math
 *  Dung __frsqrt_rn(): hardware reciprocal sqrt
 * ============================================================ */
template<int TILE>
__global__ void kernel_v5_tiled_fastmath(
    const float* __restrict__ x,const float* __restrict__ y,const float* __restrict__ z,
    const float* __restrict__ mass,float *fx,float *fy,float *fz,int N)
{
    __shared__ float xs[TILE],ys[TILE],zs[TILE],ms[TILE];
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float xi=0,yi=0,zi=0,fxi=0,fyi=0,fzi=0;
    if(i<N){xi=x[i];yi=y[i];zi=z[i];}
    int ntiles=(N+TILE-1)/TILE;
    for(int t=0;t<ntiles;t++){
        int jg=t*TILE+threadIdx.x;
        if(jg<N){xs[threadIdx.x]=x[jg];ys[threadIdx.x]=y[jg];zs[threadIdx.x]=z[jg];ms[threadIdx.x]=mass[jg];}
        else{xs[threadIdx.x]=ys[threadIdx.x]=zs[threadIdx.x]=ms[threadIdx.x]=0;}
        __syncthreads();
        if(i<N){
            #pragma unroll 8
            for(int k=0;k<TILE;k++){
                float dx=xs[k]-xi,dy=ys[k]-yi,dz=zs[k]-zi;
                float r2=dx*dx+dy*dy+dz*dz+SOFTENING*SOFTENING;
                float inv_r=__frsqrt_rn(r2);  /* hardware fast rsqrt */
                float f=ms[k]*inv_r*inv_r*inv_r;
                fxi+=f*dx; fyi+=f*dy; fzi+=f*dz;
            }
        }
        __syncthreads();
    }
    if(i<N){fx[i]=fxi;fy[i]=fyi;fz[i]=fzi;}
}

/* ============================================================
 *  GPU Buffer management
 * ============================================================ */
typedef struct {
    float *d_x,*d_y,*d_z,*d_vx,*d_vy,*d_vz,*d_fx,*d_fy,*d_fz,*d_mass;
    int N;
} GPUBufs;

static GPUBufs gpu_alloc(int N){
    GPUBufs g; g.N=N; size_t sz=N*sizeof(float);
    CUDA_CHECK(cudaMalloc(&g.d_x,sz));CUDA_CHECK(cudaMalloc(&g.d_y,sz));
    CUDA_CHECK(cudaMalloc(&g.d_z,sz));CUDA_CHECK(cudaMalloc(&g.d_vx,sz));
    CUDA_CHECK(cudaMalloc(&g.d_vy,sz));CUDA_CHECK(cudaMalloc(&g.d_vz,sz));
    CUDA_CHECK(cudaMalloc(&g.d_fx,sz));CUDA_CHECK(cudaMalloc(&g.d_fy,sz));
    CUDA_CHECK(cudaMalloc(&g.d_fz,sz));CUDA_CHECK(cudaMalloc(&g.d_mass,sz));
    return g;
}
static void gpu_free(GPUBufs *g){
    cudaFree(g->d_x);cudaFree(g->d_y);cudaFree(g->d_z);
    cudaFree(g->d_vx);cudaFree(g->d_vy);cudaFree(g->d_vz);
    cudaFree(g->d_fx);cudaFree(g->d_fy);cudaFree(g->d_fz);cudaFree(g->d_mass);
}
static void gpu_upload(GPUBufs *g,float *x,float *y,float *z,
                        float *vx,float *vy,float *vz,float *mass){
    size_t sz=g->N*sizeof(float);
    CUDA_CHECK(cudaMemcpy(g->d_x,x,sz,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g->d_y,y,sz,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g->d_z,z,sz,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g->d_vx,vx,sz,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g->d_vy,vy,sz,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g->d_vz,vz,sz,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g->d_mass,mass,sz,cudaMemcpyHostToDevice));
}

/* ============================================================
 *  Do thoi gian kernel (lay min trong REPEAT lan)
 *  version: 1..5
 * ============================================================ */
static double measure(int N,int version,int steps,unsigned seed){
    size_t sz=N*sizeof(float);
    float *x=(float*)malloc(sz),*y=(float*)malloc(sz),*z=(float*)malloc(sz);
    float *vx=(float*)malloc(sz),*vy=(float*)malloc(sz),*vz=(float*)malloc(sz);
    float *mass=(float*)malloc(sz);
    double best=1e18;
    for(int rep=0;rep<REPEAT;rep++){
        init_particles(x,y,z,vx,vy,vz,mass,N,seed);
        GPUBufs g=gpu_alloc(N);
        gpu_upload(&g,x,y,z,vx,vy,vz,mass);
        int grid=(N+BLK-1)/BLK;
        CUDA_CHECK(cudaDeviceSynchronize());
        double t0=wall_time();
        for(int s=0;s<steps;s++){
            switch(version){
                case 1: kernel_v1_naive<<<grid,BLK>>>(g.d_x,g.d_y,g.d_z,g.d_mass,g.d_fx,g.d_fy,g.d_fz,N); break;
                case 2: kernel_v2_shared<<<grid,BLK>>>(g.d_x,g.d_y,g.d_z,g.d_mass,g.d_fx,g.d_fy,g.d_fz,N); break;
                case 3: kernel_v3_shared_soa<<<grid,BLK>>>(g.d_x,g.d_y,g.d_z,g.d_mass,g.d_fx,g.d_fy,g.d_fz,N); break;
                case 4: kernel_v4_tiled_soa<BLK><<<grid,BLK>>>(g.d_x,g.d_y,g.d_z,g.d_mass,g.d_fx,g.d_fy,g.d_fz,N); break;
                case 5: kernel_v5_tiled_fastmath<BLK><<<grid,BLK>>>(g.d_x,g.d_y,g.d_z,g.d_mass,g.d_fx,g.d_fy,g.d_fz,N); break;
            }
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        double t1=wall_time();
        if((t1-t0)<best) best=t1-t0;
        gpu_free(&g);
    }
    free(x);free(y);free(z);free(vx);free(vy);free(vz);free(mass);
    return best;
}

/* ============================================================
 *  CPU Serial (cho so sanh)
 * ============================================================ */
static double cpu_serial(int N,int steps){
    float *x=(float*)malloc(N*sizeof(float)),*y=(float*)malloc(N*sizeof(float)),*z=(float*)malloc(N*sizeof(float));
    float *vx=(float*)malloc(N*sizeof(float)),*vy=(float*)malloc(N*sizeof(float)),*vz=(float*)malloc(N*sizeof(float));
    float *mass=(float*)malloc(N*sizeof(float));
    float *fx=(float*)malloc(N*sizeof(float)),*fy=(float*)malloc(N*sizeof(float)),*fz=(float*)malloc(N*sizeof(float));
    init_particles(x,y,z,vx,vy,vz,mass,N,42);
    double t0=wall_time();
    for(int s=0;s<steps;s++){
        memset(fx,0,N*sizeof(float));memset(fy,0,N*sizeof(float));memset(fz,0,N*sizeof(float));
        for(int i=0;i<N;i++){
            for(int j=0;j<N;j++){
                float dx=x[j]-x[i],dy=y[j]-y[i],dz=z[j]-z[i];
                float r2=dx*dx+dy*dy+dz*dz+SOFTENING*SOFTENING;
                float inv_r3=1.f/(sqrtf(r2)*r2);
                float f=mass[j]*inv_r3;
                fx[i]+=f*dx;fy[i]+=f*dy;fz[i]+=f*dz;
            }
        }
        float dt=0.01f;
        for(int i=0;i<N;i++){vx[i]+=fx[i]*dt;vy[i]+=fy[i]*dt;vz[i]+=fz[i]*dt;}
        for(int i=0;i<N;i++){x[i]+=vx[i]*dt;y[i]+=vy[i]*dt;z[i]+=vz[i]*dt;}
    }
    double t1=wall_time();
    free(x);free(y);free(z);free(vx);free(vy);free(vz);free(mass);free(fx);free(fy);free(fz);
    return t1-t0;
}

static void sep(int w){for(int i=0;i<w;i++)putchar('-');putchar('\n');}

/* ============================================================
 *  Kịch bản 1~5: So sanh 5 phien ban, N co dinh = 50000
 * ============================================================ */
static void scenario_compare_versions(void){
    int N=50000;
    const char *names[]={"V1  Naive                ","V2  Shared Memory        ",
                          "V3  Shared Memory + SoA  ","V4  Tiled SM + SoA       ",
                          "V5  Tiled SM + SoA + FM  "};
    printf("\n");sep(72);
    printf("  SO SANH 5 PHIEN BAN CUDA  (N = %d, Block = %d, Steps = %d)\n",N,BLK,STEPS);
    sep(72);
    printf("  %-26s| %-12s| %-10s| %-10s\n","Phien ban","Time (ms)","GFLOPS","Speedup");
    sep(72);
    double base=-1;
    for(int v=1;v<=5;v++){
        double t=measure(N,v,STEPS,42);
        double gflops=(double)N*(N-1)/2.0*20.0*STEPS/t/1e9;
        if(base<0) base=t;
        printf("  %s| %-12.2f| %-10.4f| %-10.2f\n",names[v-1],t*1000.0,gflops,base/t);
    }
    sep(72);
}

/* ============================================================
 *  Scale N voi phien ban tot nhat (V5)
 * ============================================================ */
static void scenario_scale_N(void){
    int Ns[]={1000,5000,10000,50000,100000};
    int nN=5;
    printf("\n");sep(65);
    printf("  SCALE N — Phien ban V5 (Tiled SM + SoA + Fast Math)\n");
    sep(65);
    printf("  %-10s| %-14s| %-12s| %-10s\n","N","Time (ms)","GFLOPS","Speedup vs N=1K");
    sep(65);
    double base=-1;
    for(int i=0;i<nN;i++){
        int N=Ns[i];
        double t=measure(N,5,STEPS,42);
        double gflops=(double)N*(N-1)/2.0*20.0*STEPS/t/1e9;
        if(base<0) base=t;
        printf("  %-10d| %-14.2f| %-12.4f| %-10.2fx\n",N,t*1000.0,gflops,t/base);
    }
    sep(65);
}

/* ============================================================
 *  CPU Serial vs V1 Naive vs V5 Best  (N = 10000)
 * ============================================================ */
static void scenario_cpu_vs_gpu(void){
    int N=10000;
    printf("\n");sep(65);
    printf("  CPU vs GPU  (N = %d, Steps = %d)\n",N,STEPS);
    sep(65);
    printf("  %-28s| %-14s| %-10s\n","Thuat toan","Time (ms)","Speedup");
    sep(65);
    printf("  Dang do CPU Serial...\n");
    double t_cpu=cpu_serial(N,STEPS);
    double t_v1 =measure(N,1,STEPS,42);
    double t_v5 =measure(N,5,STEPS,42);
    printf("  %-28s| %-14.2f| %-10.2f\n","CPU Serial",t_cpu*1000.0,1.0);
    printf("  %-28s| %-14.2f| %-10.2f\n","CUDA V1 Naive",t_v1*1000.0,t_cpu/t_v1);
    printf("  %-28s| %-14.2f| %-10.2f\n","CUDA V5 Tiled+SoA+FastMath",t_v5*1000.0,t_cpu/t_v5);
    sep(65);
    printf("\n  >> V1 Speedup vs CPU : %.1fx\n",t_cpu/t_v1);
    printf("  >> V5 Speedup vs CPU : %.1fx\n",t_cpu/t_v5);
    printf("  >> V5 Speedup vs V1  : %.1fx\n",t_v1/t_v5);
}

/* ============================================================
 *  MAIN
 * ============================================================ */
int main(void){
    int dev; cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop,dev));

    printf("=============================================================\n");
    printf("  CUDA N-Body Benchmark — 5 Phien Ban Toi Uu Hoa\n");
    printf("=============================================================\n");
    printf("  GPU  : %s\n",prop.name);
    printf("  SMs  : %d\n",prop.multiProcessorCount);
    printf("  VRAM : %.0f MB\n",prop.totalGlobalMem/(1024.0*1024.0));
    printf("  Block: %d | Steps: %d | Repeat: %d (lay min)\n",BLK,STEPS,REPEAT);
    printf("=============================================================\n");
    printf("  V1: Naive\n");
    printf("  V2: Shared Memory\n");
    printf("  V3: Shared Memory + SoA\n");
    printf("  V4: Tiled Shared Memory + SoA\n");
    printf("  V5: Tiled Shared Memory + SoA + Fast Math\n");
    printf("=============================================================\n");

    scenario_compare_versions();
    scenario_scale_N();
    scenario_cpu_vs_gpu();

    printf("\n[DONE] Benchmark hoan thanh.\n");
    return 0;
}
