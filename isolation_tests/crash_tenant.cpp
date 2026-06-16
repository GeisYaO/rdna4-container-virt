// "Bad citizen" tenant — deliberately faults the GPU (out-of-bounds shader write),
// like a buggy kernel a learner would write. Used to measure blast radius: when
// this tenant faults, what happens to the OTHER tenants on the card?
//
// Build: hipcc crash_tenant.cpp -o crash_tenant
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

static void tenant_barrier(){            // same barrier as the good tenants
  const char* dir=getenv("TENANT_BARRIER_DIR"); if(!dir) return;
  char r[600],g[600]; snprintf(r,sizeof r,"%s/ready",dir); snprintf(g,sizeof g,"%s/go",dir);
  FILE* f=fopen(r,"w"); if(f) fclose(f);
  for(int i=0;i<1500 && access(g,F_OK)!=0;i++) usleep(20000);
}
__global__ void oob_write(float* p, long off){ p[off] = 42.0f; }   // wild out-of-bounds store

int main(){
  int nd=0; hipGetDeviceCount(&nd); int dev=-1;
  for(int i=0;i<nd;i++){ hipDeviceProp_t pr; hipGetDeviceProperties(&pr,i);
    if(strstr(pr.gcnArchName,"gfx1201")){dev=i;break;} }
  if(dev<0&&nd>0)dev=0; hipSetDevice(dev);
  tenant_barrier();
  printf("[crash-tenant] pid=%d about to issue an out-of-bounds GPU write (deliberate fault)\n", getpid());
  fflush(stdout);
  float* p; hipMalloc(&p, 4096);
  oob_write<<<1,1>>>(p, 100000000000L);   // ~400 GB past the 4 KB buffer -> page fault
  hipError_t e = hipDeviceSynchronize();
  printf("[crash-tenant] hipDeviceSynchronize -> %d (%s)\n", (int)e, hipGetErrorString(e));
  return 0;
}
