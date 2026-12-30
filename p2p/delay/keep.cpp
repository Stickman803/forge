#include <hip/hip_runtime.h>
#define NOMINMAX
#include <windows.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <chrono>
typedef volatile uint32_t V;
__device__ inline uint64_t rtc(){ uint64_t v; asm volatile("s_memrealtime %0\n s_waitcnt lgkmcnt(0)":"=s"(v)::"memory"); return v; }
__device__ inline uint32_t ldv(V* p){ uint32_t v; asm volatile("global_load_dword %0, %1, off glc slc dlc\n s_waitcnt vmcnt(0)":"=v"(v):"v"(p):"memory"); return v; }
// one thread reads one word of RAM every "gap" ticks of 10 ns, for "len" ticks or until the word is not zero
__global__ void keep(V* stop,uint32_t* out,uint32_t gap,uint32_t len){ if(threadIdx.x) return; uint64_t t0=rtc(),n=t0; uint32_t c=0,s=0; while(1){ s=ldv(stop); c++; if(s) break; uint64_t t=rtc(); if(t-t0>len) break; n+=gap; while((int64_t)(rtc()-n)<0) asm volatile("s_sleep 1":::"memory"); } atomicAdd(out,c); }
static double now(){ return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int ac,char** av){ setvbuf(stdout,nullptr,_IONBF,0); const uint32_t gap=ac>1?atoi(av[1]):200; const double secs=ac>2?atof(av[2]):10; int nd=0; (void)hipGetDeviceCount(&nd); hipStream_t s[8]; uint32_t *st[8],*o[8]; for(int i=0;i<nd;i++){ (void)hipSetDevice(i); (void)hipStreamCreate(&s[i]); (void)hipHostMalloc((void**)&st[i],4096,hipHostMallocCoherent|hipHostMallocMapped); (void)hipHostMalloc((void**)&o[i],4096,hipHostMallocCoherent|hipHostMallocMapped); st[i][0]=0; o[i][0]=0; }
  double t0=now(); int k[8]={0}; const double slice=0.4; while(now()-t0<secs){ for(int i=0;i<nd;i++){ if(k[i]*slice<now()-t0+slice){ (void)hipSetDevice(i); keep<<<1,32,0,s[i]>>>(st[i],o[i],gap,(uint32_t)(slice*1e8)); (void)hipStreamQuery(s[i]); k[i]++; } } Sleep(20); }
  for(int i=0;i<nd;i++) st[i][0]=1; for(int i=0;i<nd;i++){ (void)hipSetDevice(i); (void)hipStreamSynchronize(s[i]); printf("card %d: %u reads in %d kernels, %.2f us apart\n",i,o[i][0],k[i],k[i]*slice*1e6/(o[i][0]?o[i][0]:1)); } printf("done\n"); ExitProcess(0); }
