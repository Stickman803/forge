#include <hip/hip_runtime.h>
#define NOMINMAX
#include <windows.h>
#include "buses.hpp"
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <chrono>
typedef volatile uint32_t V; typedef uint32_t v4 __attribute__((ext_vector_type(4)));
#define FENCE asm volatile("s_waitcnt_vscnt null, 0":::"memory")
__device__ inline uint32_t ldv(V* p){ uint32_t v; asm volatile("global_load_dword %0, %1, off glc slc dlc\n s_waitcnt vmcnt(0)":"=v"(v):"v"(p):"memory"); return v; }
__device__ inline void stv(V* p,uint32_t v){ asm volatile("global_store_dword %0, %1, off glc slc dlc"::"v"(p),"v"(v):"memory"); }
__device__ inline void st4(V* p,uint32_t v){ v4 x={v,v,v,v}; asm volatile("global_store_dwordx4 %0, %1, off glc slc dlc"::"v"(p),"v"(x):"memory"); }
__device__ inline uint32_t ld4(V* p,uint32_t v){ v4 x; asm volatile("global_load_dwordx4 %0, %1, off glc slc dlc\n s_waitcnt vmcnt(0)":"=v"(x):"v"(p):"memory"); return (x.x!=v)+(x.y!=v)+(x.z!=v)+(x.w!=v); }
// every group: 256 threads x 16 bytes = 4 KB and its own flag, 128 bytes apart
__global__ void ex(V* din,V* dout,V* fin,V* fout,int fram,int n,uint32_t* out,uint32_t cap){ uint32_t t=threadIdx.x,g=blockIdx.x,bad=0; __shared__ uint32_t stop; if(!t) stop=0; __syncthreads(); uint32_t spins=0; int i=1; for(;i<=n;i++){ st4(dout+(i&1)*262144+(g*256+t)*4,i); FENCE; __syncthreads(); if(!t){ if(fram) atomicExch((uint32_t*)fout+g*32,(uint32_t)i); else { stv(fout+g*32,i); FENCE; } while((fram?atomicAdd((uint32_t*)fin+g*32,0u):ldv(fin+g*32))<(uint32_t)i) if(++spins>cap){ stop=1; break; } } __syncthreads(); if(stop) break; uint32_t b=ld4(din+(i&1)*262144+(g*256+t)*4,i); bad+=b; __syncthreads(); }
  if(bad) atomicAdd(out,bad); if(!t&&stop) atomicAdd(out+1,1u); }
static double now(){ return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(){ setvbuf(stdout,nullptr,_IONBF,0); int nd=0; (void)hipGetDeviceCount(&nd); int d[2]={-1,-1}; for(int i=0;i<nd;i++){ char b[64]; (void)hipDeviceGetPCIBusId(b,64,i); int bus=strtol(b+5,0,16); if(bus==hub_bus())d[0]=i; if(bus==twin_bus())d[1]=i; }
  const size_t B=4<<20; hipStream_t s[2]; uint32_t *box[2],*hb[2],*o[2]; unsigned hf=hipHostMallocCoherent|hipHostMallocMapped|hipHostMallocPortable; for(int k=0;k<2;k++){ (void)hipSetDevice(d[k]); (void)hipStreamCreate(&s[k]); (void)hipDeviceEnablePeerAccess(d[1-k],0); } for(int k=0;k<2;k++){ (void)hipSetDevice(d[k]); (void)hipMalloc(&box[k],B); (void)hipHostMalloc(&hb[k],B,hf); (void)hipHostMalloc(&o[k],64,hf); }
  const size_t FO=(2<<20)/4; const char* nm[3]={"all through RAM","all direct","data direct, flag through RAM"};
  for(int groups:{1,4,16,64,256}) for(int m=0;m<3;m++){ double best=1e9; uint32_t bad=0,stuck=0; int n=groups>64?100:300; for(int rep=0;rep<5;rep++){ for(int k=0;k<2;k++){ (void)hipSetDevice(d[k]); (void)hipMemset(box[k],0,B); memset(hb[k],0,B); memset(o[k],0,64); (void)hipDeviceSynchronize(); } double t=now(); for(int k:{1,0}){ int j=1-k; uint32_t *di=m?box[k]:hb[k],*dou=m?box[j]:hb[j],*fi=(m==1?box[k]:hb[k])+FO,*fo=(m==1?box[j]:hb[j])+FO; (void)hipSetDevice(d[k]); ex<<<groups,256,0,s[k]>>>(di,dou,fi,fo,m!=1,n,o[k],400000u); (void)hipStreamQuery(s[k]); }
      for(int k=0;k<2;k++){ hipError_t e; while((e=hipStreamQuery(s[k]))==hipErrorNotReady) if(now()-t>8){printf("TIMEOUT\n"); ExitProcess(3);} if(e){printf("%s\n",hipGetErrorName(e)); ExitProcess(4);} } double x=now()-t; if(x<best)best=x; bad+=o[0][0]+o[1][0]; stuck+=o[0][1]+o[1][1]; if(stuck)break; }
    printf("%5d KB each way, %-30s %8.2f us an exchange, wrong words %u, stuck groups %u\n",groups*4,nm[m],best/n*1e6,bad,stuck); }
  printf("done\n"); ExitProcess(0); }
