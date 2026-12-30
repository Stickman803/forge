#include <hip/hip_runtime.h>
#define NOMINMAX
#include <windows.h>
#include "buses.hpp"
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <chrono>
__global__ void fill(uint32_t* p,uint32_t v,int n){ for(int i=blockIdx.x*256+threadIdx.x;i<n;i+=gridDim.x*256) p[i]=v+i; }
__global__ void check(const uint32_t* p,uint32_t v,int n,uint32_t* bad){ uint32_t b=0; for(int i=blockIdx.x*256+threadIdx.x;i<n;i+=gridDim.x*256) b+=p[i]!=v+i; if(b) atomicAdd(bad,b); }
static double now(){ return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void wait(hipStream_t s,const char* w){ double t=now(); hipError_t e; while((e=hipStreamQuery(s))==hipErrorNotReady) if(now()-t>6){printf("%s TIMEOUT\n",w); ExitProcess(3);} if(e){printf("%s: %s\n",w,hipGetErrorName(e)); ExitProcess(4);} }
static hipStream_t st[8];
static uint32_t bad(int d,uint32_t* p,uint32_t v,int n){ (void)hipSetDevice(d); uint32_t* b; uint32_t z=0; (void)hipMalloc(&b,4); (void)hipMemcpy(b,&z,4,hipMemcpyHostToDevice); check<<<256,256,0,st[d]>>>(p,v,n,b); wait(st[d],"check"); (void)hipMemcpy(&z,b,4,hipMemcpyDeviceToHost); (void)hipFree(b); return z; }
static void put(int d,uint32_t* p,uint32_t v,int n){ (void)hipSetDevice(d); fill<<<256,256,0,st[d]>>>(p,v,n); wait(st[d],"fill"); }
int main(){ setvbuf(stdout,nullptr,_IONBF,0); int nd=0; (void)hipGetDeviceCount(&nd); int bus[8]; for(int i=0;i<nd;i++){ char b[64]; (void)hipDeviceGetPCIBusId(b,64,i); bus[i]=strtol(b+5,0,16); (void)hipSetDevice(i); (void)hipStreamCreate(&st[i]); }
  const int W=16<<20, C=256<<20; int hub=-1,twin=-1; for(int a=0;a<nd;a++){ if(bus[a]==hub_bus())hub=a; if(bus[a]==twin_bus())twin=a; for(int b=0;b<nd;b++) if(a!=b){ int c=-1; (void)hipDeviceCanAccessPeer(&c,a,b); printf("bus %d to bus %d: can %d\n",bus[a],bus[b],c); } }
  int c1=0,c2=0; (void)hipDeviceCanAccessPeer(&c1,hub,twin); (void)hipDeviceCanAccessPeer(&c2,twin,hub); if(!c1||!c2){printf("no peers\n"); ExitProcess(0);}
  uint32_t* can[8]; for(int d:{hub,twin}){ (void)hipSetDevice(d); (void)hipMalloc(&can[d],(size_t)C*4); put(d,can[d],0xC0000000u,C); printf("canary bus %d wrong %u\n",bus[d],bad(d,can[d],0xC0000000u,C)); }
  for(int k=0;k<2;k++){ int s=k?twin:hub,d=k?hub:twin; (void)hipSetDevice(s); printf("== bus %d writes into bus %d: enable %s\n",bus[s],bus[d],hipGetErrorName(hipDeviceEnablePeerAccess(d,0)));
    uint32_t* p; (void)hipSetDevice(d); printf("alloc %s\n",hipGetErrorName(hipMalloc(&p,(size_t)W*4))); put(d,p,7,W); printf("owner's own pattern wrong %u\n",bad(d,p,7,W));
    put(s,p,0x5A000000u,W); printf("after peer write: owner sees wrong %u of %d, still old %u\n",bad(d,p,0x5A000000u,W),W,W-bad(d,p,7,W)); uint32_t* h=(uint32_t*)malloc((size_t)W*4); (void)hipSetDevice(d); (void)hipMemcpy(h,p,(size_t)W*4,hipMemcpyDeviceToHost); long long w=0; for(int i=0;i<W;i++) w+=h[i]!=0x5A000000u+i; printf("read out through the CPU: wrong %lld\n",w);
    (void)hipSetDevice(s); double best=1e9; for(int r=0;r<5;r++){ double t=now(); fill<<<256,256,0,st[s]>>>(p,r,W); wait(st[s],"rate"); double x=now()-t; if(x<best)best=x; } printf("peer kernel writes %.2f GB/s\n",W*4.0/best*1e-9);
    for(int e:{hub,twin}) printf("canary bus %d wrong %u\n",bus[e],bad(e,can[e],0xC0000000u,C)); }
  printf("done\n"); ExitProcess(0); }
