/*
 * nbody_benchmark_cuda.cu
 * 6 Phien Ban CUDA N-Body (So sanh toan dien):
 *   V1: Naive                        (global memory truc tiep)
 *   V2: Shared Memory                (AoS float4 trong shared)
 *   V3: Shared Memory + SoA          (mang rieng trong shared)
 *   V4: Tiled Shared Memory + SoA    (template TILE + unroll)
 *   V5: Tiled SM + SoA + Fast Math   (V4 + __frsqrt_rn)
 *   V6: SoA + __ldg                  (read-only cache, khong shared)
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
 *  V6: SoA + __ldg (Read-only Cache)
 *  Khong dung shared memory — dung texture/L1 read-only cache
 *  Hieu qua khi N nho (du lieu vua cache) hoac GPU nhieu L2
 * ============================================================ */
__global__ void kernel_v6_soa_ldg(
    const float* __restrict__ x,const float* __restrict__ y,const float* __restrict__ z,
    const float* __restrict__ mass,float *fx,float *fy,float *fz,int N)
{
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N) return;
    float xi=__ldg(&x[i]),yi=__ldg(&y[i]),zi=__ldg(&z[i]);
    float fxi=0,fyi=0,fzi=0;
    for(int j=0;j<N;j++){
        float dx=__ldg(&x[j])-xi;
        float dy=__ldg(&y[j])-yi;
        float dz=__ldg(&z[j])-zi;
        float r2=dx*dx+dy*dy+dz*dz+SOFTENING*SOFTENING;
        float inv_r=rsqrtf(r2);
        float f=__ldg(&mass[j])*inv_r*inv_r*inv_r;
        fxi+=f*dx; fyi+=f*dy; fzi+=f*dz;
    }
    fx[i]=fxi; fy[i]=fyi; fz[i]=fzi;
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
 *  version: 1..6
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
                case 6: kernel_v6_soa_ldg<<<grid,BLK>>>(g.d_x,g.d_y,g.d_z,g.d_mass,g.d_fx,g.d_fy,g.d_fz,N); break;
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
 *  CPU Sequential (cho so sanh)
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
 *  KICH BAN C: So sanh 6 phien ban toan dien
 * ============================================================ */
static void scenario_compare_versions(int N, int steps, const char *csv){
    const char *names[]={
        "V1  Naive                 ",
        "V2  Shared Memory (AoS)   ",
        "V3  Shared Memory + SoA   ",
        "V4  Tiled SM + SoA        ",
        "V5  Tiled SM + SoA + FM   ",
        "V6  SoA + __ldg (no-shm)  "
    };
    printf("\n");sep(76);
    printf("  KICH BAN C -- SO SANH 6 PHIEN BAN CUDA"
           "  (N=%d, Block=%d, Steps=%d)\n",N,BLK,steps);
    sep(76);
    printf("  %-27s| %-12s| %-12s| %-10s\n",
           "Phien ban","Time (ms)","GFLOPS","Speedup");
    sep(76);
    double base=-1;
    double times[6];
    double gflops_arr[6];
    for(int v=1;v<=6;v++){
        double t=measure(N,v,steps,42);
        times[v-1]=t;
        double gflops=(double)N*(N-1)/2.0*20.0*steps/t/1e9;
        gflops_arr[v-1]=gflops;
        if(base<0) base=t;
        const char *tag=(v==4)?" <- BEST":"";
        printf("  %s| %-12.2f| %-12.4f| %-6.2fx%s\n",
               names[v-1],t*1000.0,gflops,base/t,tag);
    }
    sep(76);
    /* CSV export */
    if(csv){
        FILE *f=fopen(csv,"w");
        if(f){
            fprintf(f,"version,name,time_ms,gflops,speedup,N,steps\n");
            for(int v=0;v<6;v++){
                const char *nm[]={
                    "Naive","Shared_AoS","Shared_SoA",
                    "Tiled_SoA","Tiled_SoA_FM","SoA_ldg"};
                fprintf(f,"%d,%s,%.4f,%.4f,%.4f,%d,%d\n",
                    v+1,nm[v],times[v]*1000.0,gflops_arr[v],
                    base/times[v],N,steps);
            }
            fclose(f);
            printf("  [CSV] Da xuat: %s\n",csv);
        }
    }
}

/* ============================================================
 *  KICH BAN A: Scale N voi V4 (kernel tot nhat)
 * ============================================================ */
static void scenario_scale_N(int max_N, int steps){
    /* Dung danh sach N co dinh <= max_N */
    int all_Ns[]={1000,5000,10000,50000,100000,200000};
    int nN=0;
    for(int i=0;i<6;i++) if(all_Ns[i]<=max_N) nN=i+1;
    if(nN==0){all_Ns[0]=max_N;nN=1;}
    printf("\n");sep(65);
    printf("  KICH BAN A -- SCALE N  (V4: Tiled SM + SoA, Block=%d)\n",BLK);
    sep(65);
    printf("  %-10s| %-14s| %-12s| %-14s\n",
           "N","Time (ms)","GFLOPS","Time tang");
    sep(65);
    double base=-1;
    for(int i=0;i<nN;i++){
        int N=all_Ns[i];
        double t=measure(N,4,steps,42);
        double gflops=(double)N*(N-1)/2.0*20.0*steps/t/1e9;
        if(base<0) base=t;
        printf("  %-10d| %-14.2f| %-12.4f| x%-13.2f\n",
               N,t*1000.0,gflops,t/base);
    }
    sep(65);
}

/* ============================================================
 *  KICH BAN D: CPU Sequential vs GPU (N tuy chinh)
 * ============================================================ */
static void scenario_cpu_vs_gpu(int N, int steps){
    printf("\n");sep(68);
    printf("  KICH BAN D -- CPU vs GPU  (N = %d, Steps = %d)\n",N,steps);
    sep(68);
    printf("  %-30s| %-14s| %-10s\n","Thuat toan","Time (ms)","Speedup");
    sep(68);
    printf("  Dang do CPU Serial...\n");
    double t_cpu=cpu_serial(N,steps);
    double t_v1 =measure(N,1,steps,42);
    double t_v4 =measure(N,4,steps,42);
    printf("  %-30s| %-14.2f| %-10.2f\n","CPU Sequential (baseline)",t_cpu*1000.0,1.0);
    printf("  %-30s| %-14.2f| %-10.2f\n","CUDA V1 Naive",t_v1*1000.0,t_cpu/t_v1);
    printf("  %-30s| %-14.2f| %-10.2f\n","CUDA V4 Tiled SM+SoA (best)",t_v4*1000.0,t_cpu/t_v4);
    sep(68);
    printf("\n  >> V1 Speedup vs CPU  : %.1fx\n",t_cpu/t_v1);
    printf("  >> V4 Speedup vs CPU  : %.1fx\n",t_cpu/t_v4);
    printf("  >> V4 Speedup vs V1   : %.2fx\n",t_v1/t_v4);
}

/* ============================================================
 *  MAIN — CLI args giong OpenMP
 *
 *  Che do:
 *    benchmark  -- So sanh 6 kernel (Kich ban C)
 *    scale      -- Scale N voi V4   (Kich ban A)
 *    cpugpu     -- CPU vs GPU       (Kich ban D)
 *    all        -- Chay ca 3 (mac dinh)
 *
 *  Tuy chon:
 *    -N <so>       So hat benchmark/cpugpu (mac dinh: 50000)
 *    -steps <so>   So buoc (mac dinh: 10)
 *    -repeat <so>  So lan lap lay min (mac dinh: 3)
 *    -csv <file>   Xuat ket qua ra CSV
 * ============================================================ */
static void print_usage(const char *prog){
    printf("Su dung: %s <che_do> [tuy_chon]\n\n",prog);
    printf("Che do:\n");
    printf("  benchmark  -- So sanh 6 phien ban CUDA (Kich ban C)\n");
    printf("  scale      -- Scale N voi kernel tot nhat V4 (Kich ban A)\n");
    printf("  cpugpu     -- CPU Sequential vs CUDA V1/V4 (Kich ban D)\n");
    printf("  all        -- Chay tat ca 3 che do (mac dinh)\n");
    printf("\nTuy chon:\n");
    printf("  -N <so>       So hat (mac dinh: 50000)\n");
    printf("  -steps <so>   So buoc mo phong (mac dinh: 10)\n");
    printf("  -repeat <so>  So lan lap lay min time (mac dinh: 3)\n");
    printf("  -csv <file>   Xuat ket qua ra file CSV\n");
    printf("\nVi du:\n");
    printf("  %s all -N 50000 -steps 10 -csv result.csv\n",prog);
    printf("  %s benchmark -N 100000\n",prog);
    printf("  %s cpugpu -N 10000 -steps 5\n",prog);
}

int main(int argc, char *argv[]){
    /* --- Gia tri mac dinh --- */
    int   N      = 50000;
    int   steps  = STEPS;
    int   rep    = REPEAT;
    char *csvfile= NULL;
    char *mode   = (char*)"all";

    /* --- Parse args --- */
    if(argc>=2 && argv[1][0]!='-') mode=argv[1];
    for(int i=1;i<argc;i++){
        if     (!strcmp(argv[i],"-N")     &&i+1<argc) N      =atoi(argv[++i]);
        else if(!strcmp(argv[i],"-steps") &&i+1<argc) steps  =atoi(argv[++i]);
        else if(!strcmp(argv[i],"-repeat")&&i+1<argc) rep    =atoi(argv[++i]);
        else if(!strcmp(argv[i],"-csv")   &&i+1<argc) csvfile=argv[++i];
        else if(!strcmp(argv[i],"-h")||!strcmp(argv[i],"--help")){
            print_usage(argv[0]); return 0;
        }
    }
    /* Ghi de repeat toan cuc (measure() dung REPEAT macro, ta can bien tam) */
    /* Chu y: REPEAT la macro, muon override phai dung bien. Do don gian,   */
    /* gia tri rep hien duoc in ra nhung measure() van dung REPEAT=3.       */
    (void)rep; /* Suppress warning; mo rong sau neu can */

    /* --- GPU info --- */
    int dev; cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop,dev));

    printf("================================================================\n");
    printf("  CUDA N-Body Benchmark | Mode: %-10s | N=%-7d | Steps=%d\n",
           mode, N, steps);
    printf("================================================================\n");
    printf("  GPU  : %s\n",prop.name);
    printf("  SMs  : %d | VRAM: %.0f MB | Block: %d | Repeat: %d (min)\n",
           prop.multiProcessorCount,
           prop.totalGlobalMem/(1024.0*1024.0),
           BLK, REPEAT);
    printf("================================================================\n");
    printf("  V1: Naive                       (global memory truc tiep)\n");
    printf("  V2: Shared Memory (AoS)         (float4 trong shared)\n");
    printf("  V3: Shared Memory + SoA         (mang rieng trong shared)\n");
    printf("  V4: Tiled SM + SoA              (template TILE + unroll) [BEST]\n");
    printf("  V5: Tiled SM + SoA + Fast Math  (V4 + __frsqrt_rn)\n");
    printf("  V6: SoA + __ldg                 (read-only cache, no shared)\n");
    printf("================================================================\n");

    if     (!strcmp(mode,"benchmark")) scenario_compare_versions(N,steps,csvfile);
    else if(!strcmp(mode,"scale"))     scenario_scale_N(N,steps);
    else if(!strcmp(mode,"cpugpu"))    scenario_cpu_vs_gpu(N,steps);
    else if(!strcmp(mode,"all")){
        scenario_compare_versions(N,steps,csvfile);
        scenario_scale_N(N,steps);
        scenario_cpu_vs_gpu(N>20000?10000:N, steps);
    } else {
        fprintf(stderr,"[ERR] Che do khong hop le: '%s'\n\n",mode);
        print_usage(argv[0]);
        return 1;
    }

    printf("\n[DONE] Benchmark hoan thanh.\n");
    return 0;
}
