// Phase H — dma-buf weight sharing with HIP (open-source demo).
//
// Proves a hipBLASLt/HIP tenant can SHARE the owner's weights zero-copy via
// dma-buf: owner exports a hipMalloc buffer as a dma-buf fd
// (hipMemGetHandleForAddressRange), the tenant imports it
// (hipImportExternalMemory) and gets a HIP pointer aliasing the SAME physical
// VRAM. This is the consumer-card multi-tenancy core (per-tenant VRAM drops from
// full-model to ~KV-cache only).
//
// This validates the HIP export+import mechanism in one process (write via the
// owner ptr, read via the imported ptr → same memory). Cross-process fd passing
// in production uses SCM_RIGHTS (the existing tenant protocol) — orthogonal and
// already proven; only the HIP export/import half is new.
//
// Build: hipcc dmabuf_share_hip.cpp -o dmabuf_share_hip
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>

#define CK(x) do{ auto e=(x); if(e!=hipSuccess){printf("HIP err %d (%s) @ %d\n",(int)e,hipGetErrorString(e),__LINE__);return 1;} }while(0)

int main(){
  int nd=0; hipGetDeviceCount(&nd); int dev=-1;
  for(int i=0;i<nd;i++){ hipDeviceProp_t p; hipGetDeviceProperties(&p,i);
    if(strstr(p.gcnArchName,"gfx1201")){dev=i;break;} }
  if(dev<0){ printf("no gfx1201\n"); return 1; }
  hipSetDevice(dev);

  const size_t N = 64*1024*1024;            // 64M floats = 256 MB "weights"
  const size_t bytes = N*sizeof(float);

  // ── OWNER: alloc + fill weights, export dma-buf fd ──
  void* owner_ptr=nullptr; CK(hipMalloc(&owner_ptr, bytes));
  { std::vector<float> h(1024); for(int i=0;i<1024;i++) h[i]=i*1.5f;
    CK(hipMemcpy(owner_ptr, h.data(), 1024*4, hipMemcpyHostToDevice)); }
  int fd=-1;
  CK(hipMemGetHandleForAddressRange(&fd, owner_ptr, bytes, hipMemRangeHandleTypeDmaBufFd, 0));
  printf("[owner ] alloc 256MB weights, exported dma-buf fd=%d\n", fd);

  // ── TENANT: import the dma-buf fd → HIP ptr to the SAME VRAM ──
  hipExternalMemory_t ext{};
  hipExternalMemoryHandleDesc hd{}; hd.type=hipExternalMemoryHandleTypeOpaqueFd;
  hd.handle.fd=fd; hd.size=bytes;
  CK(hipImportExternalMemory(&ext, &hd));
  void* tenant_ptr=nullptr;
  hipExternalMemoryBufferDesc bd{}; bd.offset=0; bd.size=bytes; bd.flags=0;
  CK(hipExternalMemoryGetMappedBuffer(&tenant_ptr, ext, &bd));
  printf("[tenant] imported dma-buf → HIP ptr %p (owner ptr %p)\n", tenant_ptr, owner_ptr);

  // verify tenant reads the owner's weights (zero-copy share)
  std::vector<float> r(4); CK(hipMemcpy(r.data(), tenant_ptr, 16, hipMemcpyDeviceToHost));
  bool read_ok = (r[0]==0.f && r[1]==1.5f && r[2]==3.f && r[3]==4.5f);
  printf("[tenant] reads owner weights[0..3]=%.1f,%.1f,%.1f,%.1f  → %s\n",
         r[0],r[1],r[2],r[3], read_ok?"✅ shared":"❌ NOT shared");

  // verify bidirectional aliasing: tenant writes, owner sees
  float sentinel=777.0f; CK(hipMemcpy(tenant_ptr, &sentinel, 4, hipMemcpyHostToDevice));
  float back=0; CK(hipMemcpy(&back, owner_ptr, 4, hipMemcpyDeviceToHost));
  bool alias_ok = (back==777.0f);
  printf("[owner ] sees tenant's write (777) via owner ptr: %.0f → %s\n",
         back, alias_ok?"✅ same physical VRAM":"❌ separate");

  printf("%s\n", (read_ok&&alias_ok) ? "PASS — HIP tenant shares owner weights zero-copy via dma-buf"
                                     : "FAIL");
  CK(hipDestroyExternalMemory(ext));
  return (read_ok&&alias_ok)?0:1;
}
