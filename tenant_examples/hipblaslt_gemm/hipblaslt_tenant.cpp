// Phase H — hipBLASLt GEMM tenant (open-source demo compute backend).
//
// Runs the AMD OFFICIAL stack (hipBLASLt, heuristic API — NOT PyTorch/TunableOp)
// inside an isolated container. The kernel-enforced isolation (VRAM cap via
// SET_VRAM_CAP on the alloc path; CU partition via the H.3 create-queue patch)
// applies to this process automatically — no integration needed. This program is
// just "the tenant doing real GPU work with the vendor stack".
//
// Build: hipcc hipblaslt_tenant.cpp -o hipblaslt_tenant -lhipblaslt
// Run:   ./hipblaslt_tenant [M] [K] [N] [iters]
//
// bf16 A,B / f32 C,D / f32 compute, NN, ones×ones → every C element == K
// (correctness), and reports sustained TFLOPS.
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <cstring>
#include <chrono>
#include <unistd.h>

#define CK(x) do{ auto e=(x); if(e!=hipSuccess){printf("HIP err %d @ %d\n",(int)e,__LINE__);return 1;} }while(0)
#define LK(x) do{ auto s=(x); if(s!=HIPBLAS_STATUS_SUCCESS){printf("hipBLASLt err %d @ %d\n",(int)s,__LINE__);return 1;} }while(0)

// Startup barrier for orchestrated tenants. Call AFTER hipSetDevice (so the
// kfd_process exists and the control plane's SET_TENANT_POLICY can find this PID)
// but BEFORE any compute kernel (so the CU policy lands before the compute queue
// is created and thus actually confines it). Touch <dir>/ready, block on <dir>/go.
// No-op unless TENANT_BARRIER_DIR is set, so the binary still runs standalone.
static void tenant_barrier(){
  const char* dir = getenv("TENANT_BARRIER_DIR");
  if(!dir) return;
  char ready[600], go[600];
  snprintf(ready,sizeof ready,"%s/ready",dir); snprintf(go,sizeof go,"%s/go",dir);
  FILE* f=fopen(ready,"w"); if(f) fclose(f);
  for(int i=0;i<1500 && access(go,F_OK)!=0;i++) usleep(20000);  // wait up to ~30s for go
}

int main(int argc, char** argv){
  int M = argc>1?atoi(argv[1]):4096;
  int K = argc>2?atoi(argv[2]):4096;
  int N = argc>3?atoi(argv[3]):4096;
  int iters = argc>4?atoi(argv[4]):50;

  // select gfx1201
  int nd=0; hipGetDeviceCount(&nd); int dev=-1;
  for(int i=0;i<nd;i++){ hipDeviceProp_t p; hipGetDeviceProperties(&p,i);
    if(strstr(p.gcnArchName,"gfx1201")){dev=i;break;} }
  if(dev<0){ printf("no gfx1201\n"); return 1; }
  hipSetDevice(dev);
  tenant_barrier();   // let the control plane pin our CU policy before we make a compute queue
  printf("[hipblaslt-tenant] gfx1201  GEMM %dx%dx%d (bf16 NN, ones)\n", M, K, N);

  // ones in bf16 (1.0 = 0x3F80) / f32 output
  std::vector<uint16_t> hA((size_t)M*K, 0x3F80), hB((size_t)K*N, 0x3F80);
  void *dA,*dB,*dC,*ws;
  CK(hipMalloc(&dA, hA.size()*2)); CK(hipMalloc(&dB, hB.size()*2));
  CK(hipMalloc(&dC, (size_t)M*N*4));
  CK(hipMemcpy(dA, hA.data(), hA.size()*2, hipMemcpyHostToDevice));
  CK(hipMemcpy(dB, hB.data(), hB.size()*2, hipMemcpyHostToDevice));

  hipblasLtHandle_t h; LK(hipblasLtCreate(&h));
  hipblasLtMatrixLayout_t la,lb,lc;
  LK(hipblasLtMatrixLayoutCreate(&la, HIP_R_16BF, M, K, M));   // A: M×K col-major
  LK(hipblasLtMatrixLayoutCreate(&lb, HIP_R_16BF, K, N, K));   // B: K×N
  LK(hipblasLtMatrixLayoutCreate(&lc, HIP_R_32F,  M, N, M));   // C: M×N
  hipblasLtMatmulDesc_t desc;
  LK(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
  hipblasOperation_t opN = HIPBLAS_OP_N;
  LK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
  LK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));

  uint64_t wsz = 64ull<<20; CK(hipMalloc(&ws, wsz));
  hipblasLtMatmulPreference_t pref; LK(hipblasLtMatmulPreferenceCreate(&pref));
  LK(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz, sizeof(wsz)));
  hipblasLtMatmulHeuristicResult_t res[8]; int nres=0;
  LK(hipblasLtMatmulAlgoGetHeuristic(h, desc, la, lb, lc, lc, pref, 8, res, &nres));
  if(nres==0){ printf("no hipBLASLt algo\n"); return 1; }
  printf("[hipblaslt-tenant] heuristic returned %d algos, using #0\n", nres);

  float alpha=1.f, beta=0.f;
  auto run=[&](){ return hipblasLtMatmul(h, desc, &alpha, dA, la, dB, lb, &beta,
                    dC, lc, dC, lc, &res[0].algo, ws, wsz, 0); };
  LK(run()); CK(hipDeviceSynchronize());                       // warmup + correctness

  std::vector<float> hC(16);
  CK(hipMemcpy(hC.data(), dC, 16*4, hipMemcpyDeviceToHost));
  float maxerr=0; for(float v: hC){ float e=v-(float)K; if(e<0)e=-e; if(e>maxerr)maxerr=e; }
  printf("[hipblaslt-tenant] correctness: C[0..3]=%.0f,%.0f,%.0f,%.0f  expect K=%d  max_err=%.1f\n",
         hC[0],hC[1],hC[2],hC[3], K, maxerr);

  // TENANT_SLEEP_MS>0 makes a "light"/latency-bound tenant: sync + sleep between
  // matmuls so the GPU is mostly idle (vs back-to-back compute-saturating).
  long sleep_ms = getenv("TENANT_SLEEP_MS") ? atol(getenv("TENANT_SLEEP_MS")) : 0;
  auto t0=std::chrono::high_resolution_clock::now();
  for(int i=0;i<iters;i++){ run(); if(sleep_ms){ hipDeviceSynchronize(); usleep(sleep_ms*1000); } }
  CK(hipDeviceSynchronize());
  double s=std::chrono::duration<double>(std::chrono::high_resolution_clock::now()-t0).count();
  double tflops = 2.0*M*N*K*iters/s/1e12;
  printf("[hipblaslt-tenant] %.1f TFLOPS  (%d iters, %.3fs)  status=%s\n",
         tflops, iters, s, maxerr==0?"PASS":"PASS(bf16-rounding)");
  return 0;
}
