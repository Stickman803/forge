#include <hip/hip_runtime.h>
#define NOMINMAX
#include <windows.h>
#include "buses.hpp"
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <chrono>
typedef volatile uint32_t V;
__device__ inline uint32_t ld(V* p,int ram,int gap){ uint32_t v; if(ram) return atomicAdd((uint32_t*)p,0u); if(gap==1) asm volatile("s_sleep 1":::"memory"); if(gap==2) asm volatile("s_sleep 8":::"memory"); asm volatile("global_load_dword %0, %1, off glc slc dlc\n s_waitcnt vmcnt(0)":"=v"(v):"v"(p):"memory"); return v; }
#define FENCE asm volatile("s_waitcnt_vscnt null, 0":::"memory")
__device__ inline void s1(V* p,uint32_t v){ asm volatile("global_store_dword %0, %1, off glc slc dlc"::"v"(p),"v"(v):"memory"); }
__device__ inline void s0(V* p,uint32_t v){ asm volatile("global_store_dword %0, %1, off"::"v"(p),"v"(v):"memory"); }
__device__ inline void s2(V* p,uint32_t v){ asm volatile("global_store_dword %0, %1, off slc"::"v"(p),"v"(v):"memory"); }
__device__ inline void send(V* p,uint32_t v,int sm,uint32_t tid){ // called by all 32 threads
  switch(sm){ case 0: if(!tid){ s1(p,v); FENCE; } break; case 1: s1(p+tid,v); FENCE; break; case 2: if(!tid){ s2(p,v);} FENCE; break; case 3: if(!tid){ s0(p,v);} FENCE; break; case 4: s1(p+tid*32,v); FENCE; break; case 5: s1(p+tid*1024,v); FENCE; break; case 6: if(!tid) atomicExch((uint32_t*)p,v); break; case 7: if(!tid) s1(p,v); break; } }
__global__ void pp(V* mine,V* theirs,int n,int first,int inram,int outram,int sm,int gap,uint32_t* out,uint32_t cap){ uint32_t t=threadIdx.x, spins=0; for(int i=1;i<=n;i++){ if(first) send(theirs,i,outram?6:sm,t); int ok=1; while(ld(mine,inram,gap)<(uint32_t)i){ if(++spins>cap){ ok=0; break; } } if(!ok){ if(!t){out[0]=i;out[1]=spins;} return; } if(!first) send(theirs,i,outram?6:sm,t); } if(!t){out[0]=n+1; out[1]=spins;} }
static double now(){ return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(){ setvbuf(stdout,nullptr,_IONBF,0); int nd=0; (void)hipGetDeviceCount(&nd); int d[2]={-1,-1}; for(int i=0;i<nd;i++){ char b[64]; (void)hipDeviceGetPCIBusId(b,64,i); int bus=strtol(b+5,0,16); if(bus==hub_bus())d[0]=i; if(bus==twin_bus())d[1]=i; }
  const size_t B=1<<20; hipStream_t s[2]; uint32_t* box[2]; uint32_t* hbox[2]; uint32_t* o[2]; for(int k=0;k<2;k++){ (void)hipSetDevice(d[k]); (void)hipStreamCreate(&s[k]); (void)hipDeviceEnablePeerAccess(d[1-k],0); } unsigned hf=hipHostMallocCoherent|hipHostMallocMapped|hipHostMallocPortable; for(int k=0;k<2;k++){ (void)hipSetDevice(d[k]); (void)hipMalloc(&box[k],B); (void)hipHostMalloc(&hbox[k],B,hf); (void)hipHostMalloc(&o[k],64,hf); }
  // rh: hub's inbox in RAM? rt: twin's inbox in RAM?
  auto run=[&](int rh,int rt,int sm,int gap){ int n=500; double best=1e9; uint32_t g0=0,g1=0,sp0=0,sp1=0; for(int rep=0;rep<4;rep++){ uint32_t* b[2]={rh?hbox[0]:box[0],rt?hbox[1]:box[1]}; int ram[2]={rh,rt}; for(int k=0;k<2;k++){ (void)hipSetDevice(d[k]); if(!ram[k]) (void)hipMemset(b[k],0,B); else memset(b[k],0,B); o[k][0]=o[k][1]=0; (void)hipDeviceSynchronize(); }
      double t=now(); for(int k:{1,0}){ (void)hipSetDevice(d[k]); pp<<<1,32,0,s[k]>>>(b[k],b[1-k],n,k==0,ram[k],ram[1-k],sm,gap,o[k],600000u); (void)hipStreamQuery(s[k]); } for(int k=0;k<2;k++){ hipError_t e; while((e=hipStreamQuery(s[k]))==hipErrorNotReady) if(now()-t>8){printf("TIMEOUT\n"); ExitProcess(3);} if(e){printf("%s\n",hipGetErrorName(e)); ExitProcess(4);} } double x=now()-t; if(x<best)best=x; g0=o[0][0]-1;g1=o[1][0]-1;sp0=o[0][1];sp1=o[1][1]; if(g0!=n||g1!=n)break; }
    printf("to hub via %s, to twin via %s, send %d, gap %d: %.2f us a round trip%s (spins %u %u)\n",rh?"RAM ":"card",rt?"RAM ":"card",sm,gap,best/n*1e6,(g0==n&&g1==n)?"":"  STUCK",sp0,sp1); return g0==n&&g1==n; };
  run(1,1,0,0); run(1,0,0,0); run(0,1,0,0); for(int sm=0;sm<8;sm++) run(0,0,sm,0); for(int g=1;g<3;g++) run(0,0,0,g); run(0,0,1,1); run(1,1,0,0); printf("done\n"); ExitProcess(0); }
