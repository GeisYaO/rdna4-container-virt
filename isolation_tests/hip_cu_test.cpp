// CU-partition acceptance test. Sets a per-tenant CU policy on THIS process, then
// runs a compute-bound kernel and reports throughput. With the create-queue patch
// the policy confines the kernel's queue (created at first launch, after the
// policy is set), so a stock HIP process is throttled without ever calling
// set_cu_mask itself.
//
//   ./hip_cu_test               # FULL (all CUs)
//   ./hip_cu_test half          # CU 0-31 (half a 64-CU card)
//   ./hip_cu_test 0-15          # arbitrary CU range  (for the concurrent demo)
//   GPU_ID=3197 ./hip_cu_test 16-31
#include <hip/hip_runtime.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <dirent.h>
#include <cstdio>
#include <cstdlib>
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

// auto-detect the first GPU KFD node's gpu_id (override with GPU_ID env)
static uint32_t detect_gpu_id(){
  if(const char*e=getenv("GPU_ID")) return strtoul(e,0,0);
  DIR*d=opendir("/sys/class/kfd/kfd/topology/nodes"); if(!d) return 0;
  uint32_t best=0; for(dirent*e;(e=readdir(d));){ if(e->d_name[0]<'0'||e->d_name[0]>'9')continue;
    char p[512]; snprintf(p,sizeof p,"/sys/class/kfd/kfd/topology/nodes/%s/gpu_id",e->d_name);
    FILE*f=fopen(p,"r"); if(!f)continue; uint32_t id=0; if(fscanf(f,"%u",&id)==1&&id&&!best)best=id; fclose(f);}
  closedir(d); return best; }

int main(int argc,char**argv){
  int cu_first=-1,cu_last=-1; const char* label="FULL(all CU)";
  if(argc>1){
    if(!strcmp(argv[1],"half")){ cu_first=0; cu_last=31; label="HALF(CU0-31)"; }
    else if(sscanf(argv[1],"%d-%d",&cu_first,&cu_last)==2) label=argv[1];
  }
  int nd=0;hipGetDeviceCount(&nd);int dev=-1;
  for(int i=0;i<nd;i++){hipDeviceProp_t p;hipGetDeviceProperties(&p,i);
    if(strstr(p.gcnArchName,"gfx1201")){dev=i;break;}} if(dev<0&&nd>0)dev=0; hipSetDevice(dev);
  float*out;hipMalloc(&out,4096*4);                       // init context (before policy)
  if(cu_first>=0){
    uint32_t cu[8]={0}; for(int c=cu_first;c<=cu_last;c++) cu[c>>5]|=(1u<<(c&31));
    uint32_t words=(cu_last>>5)+1;
    int kfd=open("/dev/kfd",O_RDWR|O_CLOEXEC);
    tpol a;memset(&a,0,sizeof a);a.cu_ptr=(uint64_t)cu;a.pid=getpid();a.gpu_id=detect_gpu_id();
    a.num_cu=words*32;a.prio_max=0xFF;a.lock=1;
    int r=ioctl(kfd,AMDKFD_IOC_SET_TENANT_POLICY,&a);
    printf("[pid %d] SET_TENANT_POLICY(CU %d-%d, gpu_id=%u) ret=%d\n",getpid(),cu_first,cu_last,a.gpu_id,r);
  }
  busy<<<dim3(64*40),dim3(256)>>>(out,50000);hipDeviceSynchronize();   // warmup (creates confined queue)
  int M=20,it=200000;dim3 g(64*40),b(256);
  auto t0=std::chrono::high_resolution_clock::now();
  for(int i=0;i<M;i++)busy<<<g,b>>>(out,it); hipDeviceSynchronize();
  double s=std::chrono::duration<double>(std::chrono::high_resolution_clock::now()-t0).count();
  double gf=(double)g.x*b.x*it*M*2/1e9;
  printf("[pid %d] %s: %.3fs  %.1f GFLOP/s\n",getpid(),label,s,gf/s); return 0;}
