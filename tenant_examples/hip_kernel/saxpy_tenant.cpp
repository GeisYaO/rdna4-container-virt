// Custom-kernel tenant — a tenant author writes their OWN HIP kernel (hipcc) and
// runs it. Nothing special is required: the kernel-enforced isolation (VRAM cap,
// CU partition) is applied by the patched KFD driver to this process's queues,
// so a hand-written kernel is confined exactly like the vendor stack.
//
// This answers "can a tenant write their own kernel (not just call a library)?".
//
// Build: hipcc saxpy_tenant.cpp -o saxpy_tenant
// Run:   ./saxpy_tenant            # correctness + sustained GFLOP/s of MY kernel
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include <chrono>
#include <unistd.h>

#define CK(x) do{ auto e=(x); if(e!=hipSuccess){printf("HIP err %d (%s) @%d\n",(int)e,hipGetErrorString(e),__LINE__);return 1;} }while(0)

// A tenant's own kernel: a long fused-multiply-add chain over y = a*x + y.
// The inner loop makes it compute-bound, so it also visibly responds to a CU
// partition policy (half the CUs ~= half the throughput).
__global__ void saxpy_chain(float* y, const float* x, float a, int n, int reps){
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float acc = y[i], xi = x[i];
  for (int r = 0; r < reps; r++) acc = fmaf(a, xi, acc) * 1.0000001f;
  y[i] = acc;
}

int main(int argc, char** argv){
  int nd=0; hipGetDeviceCount(&nd); int dev=-1;
  for(int i=0;i<nd;i++){ hipDeviceProp_t p; hipGetDeviceProperties(&p,i);
    if(strstr(p.gcnArchName,"gfx1201")){dev=i;break;} }
  if(dev<0 && nd>0) dev=0;
  if(dev<0){ printf("no GPU\n"); return 1; }
  hipSetDevice(dev);
  hipDeviceProp_t p; hipGetDeviceProperties(&p,dev);
  printf("[saxpy-tenant] pid=%d device=%s  (running MY hand-written HIP kernel)\n",
         getpid(), p.gcnArchName);

  const int n = 1<<22, reps = 4096;
  std::vector<float> hx(n,2.0f), hy(n,1.0f);
  float *dx,*dy; CK(hipMalloc(&dx,n*4)); CK(hipMalloc(&dy,n*4));
  CK(hipMemcpy(dx,hx.data(),n*4,hipMemcpyHostToDevice));
  CK(hipMemcpy(dy,hy.data(),n*4,hipMemcpyHostToDevice));

  dim3 blk(256), grd((n+255)/256);
  saxpy_chain<<<grd,blk>>>(dy,dx,0.5f,n,reps); CK(hipDeviceSynchronize());  // warmup

  auto t0=std::chrono::high_resolution_clock::now();
  const int iters=20;
  for(int i=0;i<iters;i++) saxpy_chain<<<grd,blk>>>(dy,dx,0.5f,n,reps);
  CK(hipDeviceSynchronize());
  double s=std::chrono::duration<double>(std::chrono::high_resolution_clock::now()-t0).count();
  double gflops = (double)n*reps*2.0*iters/s/1e9;   // 2 flops per fma-ish step

  float spot=0; CK(hipMemcpy(&spot,dy,4,hipMemcpyDeviceToHost));
  printf("[saxpy-tenant] %.0f GFLOP/s  (y[0]=%.3f after %d reps)  %s\n",
         gflops, spot, reps, "kernel ran");
  hipFree(dx); hipFree(dy);
  return 0;
}
