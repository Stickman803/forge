#include <hip/hip_runtime.h>
#define NOMINMAX
#include <windows.h>
#include "buses.hpp"
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <chrono>
__device__ inline uint32_t ld(volatile uint32_t* p,int m){ uint32_t v; if(m==0){ v=*p; asm volatile("s_waitcnt vmcnt(0)\n buffer_gl1_inv\n buffer_gl0_inv":::"memory"); } else if(m==1) asm volatile("global_load_dword %0, %1, off glc dlc\n s_waitcnt vmcnt(0)":"=v"(v):"v"(p):"memory"); else if(m==2) asm volatile("global_load_dword %0, %1, off glc slc dlc\n s_waitcnt vmcnt(0)":"=v"(v):"v"(p):"memory"); else v=atomicAdd((uint32_t*)p,0u); return v; }
__device__ inline void stv(volatile uint32_t* p,uint32_t v){ asm volatile("s_waitcnt_vscnt null, 0\n global_store_dword %0, %1, off glc slc dlc\n s_waitcnt_vscnt null, 0"::"v"(p),"v"(v):"memory"); }
__global__ void pp(volatile uint32_t* mine,volatile uint32_t* theirs,int n,int first,int m,int words,uint32_t* out,uint32_t cap){ if(threadIdx.x) return; uint32_t spins=0; for(int i=1;i<=n;i++){ if(first) { for(int w=1;w<words;w++) theirs[w]=i; stv(theirs,i);} while(ld(mine,m)!=(uint32_t)i){ if(++spins>cap){ out[0]=i; out[1]=spins; return; } } if(!first){ for(int w=1;w<words;w++) theirs[w]=i; stv(theirs,i);} } out[0]=n+1; out[1]=spins; }
static double now(){ return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(){ setvbuf(stdout,nullptr,_IONBF,0); int nd=0; (void)hipGetDeviceCount(&nd); int d[2]={-1,-1}; for(int i=0;i<nd;i++){ char b[64]; (void)hipDeviceGetPCIBusId(b,64,i); int bus=strtol(b+5,0,16); if(bus==hub_bus())d[0]=i; if(bus==twin_bus())d[1]=i; }
  hipStream_t s[2]; uint32_t* box[2]; uint32_t* hbox[2]; uint32_t* o[2]; for(int k=0;k<2;k++){ (void)hipSetDevice(d[k]); (void)hipStreamCreate(&s[k]); (void)hipDeviceEnablePeerAccess(d[1-k],0); } for(int k=0;k<2;k++){ (void)hipSetDevice(d[k]); (void)hipMalloc(&box[k],1<<20); (void)hipHostMalloc(&hbox[k],1<<20,hipHostMallocCoherent|hipHostMallocMapped|hipHostMallocPortable); (void)hipHostMalloc(&o[k],64,hipHostMallocCoherent|hipHostMallocMapped|hipHostMallocPortable); }
  for(int where=0;where<2;where++) for(int m=0;m<4;m++) for(int n:{100,1100}){ uint32_t** b=where?box:hbox; for(int k=0;k<2;k++){ (void)hipSetDevice(d[k]); if(where) (void)hipMemset(b[k],0,1<<20); else memset(b[k],0,1<<20); o[k][0]=o[k][1]=0; (void)hipDeviceSynchronize(); }
    double t=now(); (void)hipSetDevice(d[1]); pp<<<1,32,0,s[1]>>>(b[1],b[0],n,0,m,1,o[1],1500000u); (void)hipStreamQuery(s[1]); (void)hipSetDevice(d[0]); pp<<<1,32,0,s[0]>>>(b[0],b[1],n,1,m,1,o[0],1500000u);
    for(int k=0;k<2;k++){ hipError_t e; while((e=hipStreamQuery(s[k]))==hipErrorNotReady) if(now()-t>8){printf("TIMEOUT\n"); ExitProcess(3);} if(e){printf("%s\n",hipGetErrorName(e)); ExitProcess(4);} } double x=now()-t;
    printf("%s, load %d, n %d: %.1f us, hub got to %u (spins %u), twin got to %u (spins %u)\n",where?"card memory":"system RAM",m,n,x*1e6,o[0][0]-1,o[0][1],o[1][0]-1,o[1][1]); }
  printf("done\n"); ExitProcess(0); }
