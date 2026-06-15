// pyhipblaslt — a thin pybind11 wrapper over the AMD official hipBLASLt stack.
//
// This is the "write Python and drive the GPU" surface for a tenant. It does NOT
// depend on any custom compiler — it calls hipBLASLt's heuristic API directly
// (NOT PyTorch/TunableOp, which page-faults on gfx1201). The kernel-enforced
// isolation (VRAM cap / CU partition) applies to this process automatically,
// because it goes through the same /dev/kfd allocation + queue path as any HIP
// program.
//
//   import pyhipblaslt as t
//   t.device_name()                 -> "gfx1201"
//   C = t.matmul(A, B)              # numpy float32 [M,K] @ [K,N] -> [M,N]
//   tflops, max_err = t.bench(M, K, N, iters)   # ones x ones, expect C==K
//
// Build: see setup.py  (hipcc + pybind11)
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <stdexcept>
#include <vector>
#include <chrono>
#include <cstring>

namespace py = pybind11;

#define CK(x) do{ auto e=(x); if(e!=hipSuccess) throw std::runtime_error(std::string("HIP: ")+hipGetErrorString(e)); }while(0)
#define LK(x) do{ auto s=(x); if(s!=HIPBLAS_STATUS_SUCCESS) throw std::runtime_error("hipBLASLt status "+std::to_string((int)s)); }while(0)

static inline uint16_t f2bf16(float f){ uint32_t b; std::memcpy(&b,&f,4); return (uint16_t)((b + 0x7FFF + ((b>>16)&1)) >> 16); } // round-to-nearest-even
static inline float bf162f(uint16_t h){ uint32_t b=(uint32_t)h<<16; float f; std::memcpy(&f,&b,4); return f; }

// pick the first gfx1201 (RDNA4) device, else first device
static int select_device(){
  int nd=0; CK(hipGetDeviceCount(&nd));
  for(int i=0;i<nd;i++){ hipDeviceProp_t p; if(hipGetDeviceProperties(&p,i)==hipSuccess && strstr(p.gcnArchName,"gfx1201")){ CK(hipSetDevice(i)); return i; } }
  if(nd>0){ CK(hipSetDevice(0)); return 0; }
  throw std::runtime_error("no HIP device");
}

static std::string device_name(){
  int d=select_device(); hipDeviceProp_t p; CK(hipGetDeviceProperties(&p,d)); return p.gcnArchName;
}

// Core column-major hipBLASLt GEMM. We compute C[M,N] = A[M,K] @ B[K,N] where
// A,B,C are *row-major* (numpy). Trick: a row-major [r,c] buffer IS a col-major
// [c,r]. So  C^T(col [N,M]) = B(col [N,K]) @ A(col [K,M])  with op N/N, and the
// result buffer read back row-major [M,N] is exactly A@B. No transposes needed.
static void gemm_bf16(const uint16_t* dA, const uint16_t* dB, float* dC,
                      int M, int K, int N, void* ws, uint64_t wsz){
  hipblasLtHandle_t h; LK(hipblasLtCreate(&h));
  hipblasLtMatrixLayout_t lA,lB,lC;
  LK(hipblasLtMatrixLayoutCreate(&lA, HIP_R_16BF, N, K, N));  // operand A = B buffer, col-major [N,K]
  LK(hipblasLtMatrixLayoutCreate(&lB, HIP_R_16BF, K, M, K));  // operand B = A buffer, col-major [K,M]
  LK(hipblasLtMatrixLayoutCreate(&lC, HIP_R_32F,  N, M, N));  // result    = C^T,      col-major [N,M]
  hipblasLtMatmulDesc_t desc; LK(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
  hipblasOperation_t opN=HIPBLAS_OP_N;
  LK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof opN));
  LK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof opN));
  hipblasLtMatmulPreference_t pref; LK(hipblasLtMatmulPreferenceCreate(&pref));
  LK(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz, sizeof wsz));
  hipblasLtMatmulHeuristicResult_t res[8]; int nres=0;
  LK(hipblasLtMatmulAlgoGetHeuristic(h, desc, lA, lB, lC, lC, pref, 8, res, &nres));
  if(nres==0) throw std::runtime_error("hipBLASLt: no algorithm for this shape");
  float alpha=1.f, beta=0.f;
  LK(hipblasLtMatmul(h, desc, &alpha, dB, lA, dA, lB, &beta, dC, lC, dC, lC, &res[0].algo, ws, wsz, 0));
  CK(hipDeviceSynchronize());
  hipblasLtMatmulPreferenceDestroy(pref); hipblasLtMatmulDescDestroy(desc);
  hipblasLtMatrixLayoutDestroy(lA); hipblasLtMatrixLayoutDestroy(lB); hipblasLtMatrixLayoutDestroy(lC);
  hipblasLtDestroy(h);
}

// numpy float32 [M,K] @ [K,N] -> float32 [M,N]  (computed in bf16, like the model path)
static py::array_t<float> matmul(py::array_t<float, py::array::c_style|py::array::forcecast> A,
                                 py::array_t<float, py::array::c_style|py::array::forcecast> B){
  if(A.ndim()!=2 || B.ndim()!=2) throw std::runtime_error("matmul expects 2-D arrays");
  int M=(int)A.shape(0), K=(int)A.shape(1), N=(int)B.shape(1);
  if((int)B.shape(0)!=K) throw std::runtime_error("inner dimensions disagree");
  select_device();
  auto a=A.unchecked<2>(); auto b=B.unchecked<2>();
  std::vector<uint16_t> hA((size_t)M*K), hB((size_t)K*N);
  for(int i=0;i<M;i++) for(int k=0;k<K;k++) hA[(size_t)i*K+k]=f2bf16(a(i,k));
  for(int k=0;k<K;k++) for(int j=0;j<N;j++) hB[(size_t)k*N+j]=f2bf16(b(k,j));

  uint16_t *dA,*dB; float* dC; void* ws; uint64_t wsz=64ull<<20;
  CK(hipMalloc(&dA,hA.size()*2)); CK(hipMalloc(&dB,hB.size()*2));
  CK(hipMalloc(&dC,(size_t)M*N*4)); CK(hipMalloc(&ws,wsz));
  CK(hipMemcpy(dA,hA.data(),hA.size()*2,hipMemcpyHostToDevice));
  CK(hipMemcpy(dB,hB.data(),hB.size()*2,hipMemcpyHostToDevice));
  gemm_bf16(dA,dB,dC,M,K,N,ws,wsz);

  auto out=py::array_t<float>({M,N});
  CK(hipMemcpy(out.mutable_data(),dC,(size_t)M*N*4,hipMemcpyDeviceToHost));
  hipFree(dA);hipFree(dB);hipFree(dC);hipFree(ws);
  return out;
}

// sustained-throughput benchmark, ones x ones so every C == K (correctness check)
static std::pair<double,double> bench(int M,int K,int N,int iters){
  select_device();
  std::vector<uint16_t> hA((size_t)M*K,0x3F80), hB((size_t)K*N,0x3F80);
  uint16_t *dA,*dB; float* dC; void* ws; uint64_t wsz=64ull<<20;
  CK(hipMalloc(&dA,hA.size()*2)); CK(hipMalloc(&dB,hB.size()*2));
  CK(hipMalloc(&dC,(size_t)M*N*4)); CK(hipMalloc(&ws,wsz));
  CK(hipMemcpy(dA,hA.data(),hA.size()*2,hipMemcpyHostToDevice));
  CK(hipMemcpy(dB,hB.data(),hB.size()*2,hipMemcpyHostToDevice));
  gemm_bf16(dA,dB,dC,M,K,N,ws,wsz);                       // warmup + correctness
  std::vector<float> c(16); CK(hipMemcpy(c.data(),dC,16*4,hipMemcpyDeviceToHost));
  double maxerr=0; for(float v:c){ double e=v-(double)K; if(e<0)e=-e; if(e>maxerr)maxerr=e; }
  auto t0=std::chrono::high_resolution_clock::now();
  for(int i=0;i<iters;i++) gemm_bf16(dA,dB,dC,M,K,N,ws,wsz);
  double s=std::chrono::duration<double>(std::chrono::high_resolution_clock::now()-t0).count();
  hipFree(dA);hipFree(dB);hipFree(dC);hipFree(ws);
  return {2.0*M*N*K*iters/s/1e12, maxerr};
}

PYBIND11_MODULE(pyhipblaslt, m){
  m.doc() = "Thin pybind11 wrapper over AMD hipBLASLt (RDNA4 container-virt tenant compute backend)";
  m.def("device_name", &device_name, "selected GPU gfxArch name");
  m.def("matmul", &matmul, py::arg("A"), py::arg("B"),
        "float32 [M,K] @ [K,N] -> [M,N], computed in bf16 on the GPU via hipBLASLt");
  m.def("bench", &bench, py::arg("M"), py::arg("K"), py::arg("N"), py::arg("iters")=50,
        "ones x ones GEMM; returns (TFLOPS, max_err) — max_err 0 means C==K exactly");
}
