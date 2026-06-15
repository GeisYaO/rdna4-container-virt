#include <hip/hip_runtime.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#define AMDKFD_IOC_SET_VRAM_CAP 0xC0104B27ull
struct vca{uint64_t cap;uint32_t gid;uint32_t pad;};
int main(){int nd=0;hipGetDeviceCount(&nd);int dev=-1;
  for(int i=0;i<nd;i++){hipDeviceProp_t p;hipGetDeviceProperties(&p,i);
    if(strstr(p.gcnArchName,"gfx1201")){dev=i;break;}}hipSetDevice(dev);
  void*w;hipMalloc(&w,1u<<20);
  int kfd=open("/dev/kfd",O_RDWR|O_CLOEXEC);vca a;a.cap=512ull<<20;a.gid=3197;a.pad=0;
  int r=ioctl(kfd,AMDKFD_IOC_SET_VRAM_CAP,&a);printf("SET_VRAM_CAP(512MB) ret=%d\n",r);
  size_t tot=0;for(int i=0;i<12;i++){void*p;hipError_t e=hipMalloc(&p,256ull<<20);
    if(e!=hipSuccess){printf("hipMalloc#%d cum=%zuMB → %s\n",i,tot>>20,hipGetErrorString(e));break;}
    tot+=256ull<<20;}
  printf(tot<=(768ull<<20)?"✅ cap 仍卡 HIP (停 %zuMB)\n":"❌ cap 失效 (%zuMB)\n",tot>>20);return 0;}
