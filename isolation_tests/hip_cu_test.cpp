#include <hip/hip_runtime.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <cerrno>
#define AMDKFD_IOC_SET_TENANT_POLICY 0xC0204B29ull
struct tpol { uint64_t cu_ptr; uint64_t vram_cap; uint32_t pid; uint32_t gpu_id;
              uint32_t num_cu; uint8_t prio_max; uint8_t lock; uint16_t pad; };
__global__ void busy(float* out, int iters){
  float x=threadIdx.x*1e-3f,y=1.0001f; for(int i=0;i<iters;i++) x=x*y+0.5f;
  if(x==-1.0f) out[blockIdx.x]=x; }
int main(int argc,char**argv){
  bool half=(argc>1&&!strcmp(argv[1],"half"));
  int nd=0;hipGetDeviceCount(&nd);int dev=-1;
  for(int i=0;i<nd;i++){hipDeviceProp_t p;hipGetDeviceProperties(&p,i);
    if(strstr(p.gcnArchName,"gfx1201")){dev=i;break;}} hipSetDevice(dev);
  float*out;hipMalloc(&out,4096*4);
  if(half){ uint32_t cu[2]={0xFFFFFFFFu,0u}; int kfd=open("/dev/kfd",O_RDWR|O_CLOEXEC);
    tpol a;memset(&a,0,sizeof a);a.cu_ptr=(uint64_t)cu;a.pid=getpid();a.gpu_id=3197;a.num_cu=64;a.prio_max=0xFF;
    int r=ioctl(kfd,AMDKFD_IOC_SET_TENANT_POLICY,&a);
    printf("SET_TENANT_POLICY(CU0-31) ret=%d\n",r);}
  busy<<<dim3(64*40),dim3(256)>>>(out,50000);hipDeviceSynchronize();
  int M=20,it=200000;dim3 g(64*40),b(256);
  auto t0=std::chrono::high_resolution_clock::now();
  for(int i=0;i<M;i++)busy<<<g,b>>>(out,it); hipDeviceSynchronize();
  double s=std::chrono::duration<double>(std::chrono::high_resolution_clock::now()-t0).count();
  double gf=(double)g.x*b.x*it*M*2/1e9;
  printf("%s: %.3fs  %.1f GFLOP/s\n",half?"HALF(CU0-31)":"FULL(64CU)",s,gf/s); return 0;}
