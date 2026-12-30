#include <hip/hip_runtime.h>
#define NOMINMAX
#include <windows.h>
#include "../buses.hpp"
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <chrono>
typedef volatile uint32_t V; typedef uint32_t v4 __attribute__((ext_vector_type(4)));
#define FENCE asm volatile("s_waitcnt_vscnt null, 0":::"memory")
__device__ inline uint64_t rtc(){ uint64_t v; asm volatile("s_memrealtime %0\n s_waitcnt lgkmcnt(0)":"=s"(v)::"memory"); return v; }
__device__ inline uint32_t ldv(V* p){ uint32_t v; asm volatile("global_load_dword %0, %1, off glc slc dlc\n s_waitcnt vmcnt(0)":"=v"(v):"v"(p):"memory"); return v; }
__device__ inline uint32_t ldl2(V* p){ uint32_t v; asm volatile("global_load_dword %0, %1, off glc dlc\n s_waitcnt vmcnt(0)":"=v"(v):"v"(p):"memory"); return v; }
__device__ inline void stv(V* p,uint32_t v){ asm volatile("global_store_dword %0, %1, off glc slc dlc"::"v"(p),"v"(v):"memory"); }
__device__ inline void st4(V* p,v4 x){ asm volatile("global_store_dwordx4 %0, %1, off glc slc dlc"::"v"(p),"v"(x):"memory"); }
__device__ inline v4 ld4(V* p){ v4 x; asm volatile("global_load_dwordx4 %0, %1, off glc slc dlc\n s_waitcnt vmcnt(0)":"=v"(x):"v"(p):"memory"); return x; }
__device__ inline void ld43(V* p,V* q,V* r,v4& a,v4& b,v4& c){ asm volatile("global_load_dwordx4 %0, %3, off glc slc dlc\n global_load_dwordx4 %1, %4, off glc slc dlc\n global_load_dwordx4 %2, %5, off glc slc dlc\n s_waitcnt vmcnt(0)":"=&v"(a),"=&v"(b),"=&v"(c):"v"(p),"v"(q),"v"(r):"memory"); }
__device__ inline uint32_t val(uint32_t i,uint32_t s){ return i*2654435761u^(s*40503u+77u); }
// how 0: every group sends its part, then waits for and reads its part. 1: the first S groups only send, the others only receive, at the same time.
// tag 0: a flag per group. 1: the word i in every 16 bytes, one thread asks for the last line first
template<int BS> __global__ __launch_bounds__(BS) void sw(V* in,V* out,V* fin,V* fout,uint32_t* join,int how,int tag,int S,int ps,int pr,int n,uint32_t* res,uint32_t cap){
  const uint32_t t=threadIdx.x,g=blockIdx.x,G=gridDim.x; __shared__ uint32_t stop; if(!t) stop=0; __syncthreads(); uint32_t bad=0,jn=0; uint64_t t0=0; const uint32_t SL=1u<<18;
  auto meet=[&](){ __syncthreads(); if(G>1&&!t){ jn+=G; atomicAdd(join,1u); uint32_t c=0; while((int)(ldl2(join)-jn)<0) if(++c>cap){ stop=1; break; } } __syncthreads(); };
  auto send=[&](uint32_t i,uint32_t gg,uint32_t W,int per){ V* o=out+(size_t)(i&1)*SL; for(int k=0;k<per;k++){ uint32_t s=k*W+gg*BS+t,x=val(i,s); v4 v={x,x+1,x+2,tag?i:x+3}; st4(o+(size_t)s*4,v); } if(tag) return; FENCE; __syncthreads(); if(!t) stv(fout+gg*32,i); };
  auto recv=[&](uint32_t i,uint32_t gg,uint32_t W,int per){ V* q0=in+(size_t)(i&1)*SL; uint32_t sg=gg;
    if(!tag){ if(!t){ for(uint32_t f=how?(gg*S/(G-S)):gg, e=how?((gg+1)*S+(G-S)-1)/(G-S):gg+1;f<e;f++){ uint32_t c=0; while((int)(ldv(fin+f*32)-i)<0) if(++c>cap){ stop=1; break; } } } __syncthreads(); if(stop) return; }
    else { if(!t){ uint32_t c=0; while(ld4(q0+(size_t)((per-1)*W+sg*BS+BS-1)*4).w!=i) if(++c>cap){ stop=1; break; } } __syncthreads(); if(stop) return; }
    int k=0; if(!tag) for(;k+3<=per;k+=3){ v4 q[3]; uint32_t s=k*W+sg*BS+t; ld43(q0+(size_t)s*4,q0+(size_t)(s+W)*4,q0+(size_t)(s+2*W)*4,q[0],q[1],q[2]); for(int z=0;z<3;z++){ uint32_t x=val(i,s+z*W); bad+=(q[z].x!=x)+(q[z].y!=x+1)+(q[z].z!=x+2)+(q[z].w!=x+3); } }
    for(;k<per;k++){ uint32_t s=k*W+sg*BS+t,x=val(i,s),c=0; v4 q; if(tag){ do{ q=ld4(q0+(size_t)s*4); }while(q.w!=i&&++c<=cap); if(c>cap) atomicOr(&stop,1u); bad+=(q.x!=x)+(q.y!=x+1)+(q.z!=x+2)+(q.w!=i); } else { q=ld4(q0+(size_t)s*4); bad+=(q.x!=x)+(q.y!=x+1)+(q.z!=x+2)+(q.w!=x+3); } } };
  int i=1; for(;i<=n;i++){ if(i==20&&!t&&!g) t0=rtc(); if(!how){ send(i,g,G*BS,ps); recv(i,g,G*BS,ps); } else if((int)g<S) send(i,g,S*BS,ps); else recv(i,g-S,(G-S)*BS,pr); meet(); if(stop) break; }
  if(!t&&!g){ uint64_t d=rtc()-t0; res[2]=(uint32_t)d; res[3]=i; } if(bad) atomicAdd(res,bad); if(!t&&stop) atomicAdd(res+1,1u); }
static double now(){ return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct T{ int bs,G,how,tag,S,ps,pr; double kb; const char* name; };
int main(int ac,char** av){ setvbuf(stdout,nullptr,_IONBF,0); int nd=0; (void)hipGetDeviceCount(&nd); int hub=-1,tw=-1,sm=-1; for(int i=0;i<nd;i++){ char b[64]; (void)hipDeviceGetPCIBusId(b,64,i); int bus=strtol(b+5,0,16); if(bus==hub_bus())hub=i; if(bus==twin_bus())tw=i; if(bus==helper_bus())sm=i; }
  const size_t B=8<<20; const T tests[]={
   {256,1,0,0,0,1,0,4,"send then read"},{256,1,0,1,0,1,0,4,"send then read, tags"},{256,2,1,0,1,1,1,4,"both at once, 1+1"},{256,2,1,1,1,1,1,4,"both at once, 1+1, tags"},
   {256,1,0,0,0,3,0,12,"send then read"},{256,1,0,1,0,3,0,12,"send then read, tags"},{256,2,1,0,1,3,3,12,"both at once, 1+1"},{256,2,1,1,1,3,3,12,"both at once, 1+1, tags"},{256,6,1,0,3,1,1,12,"both at once, 3+3"},{256,6,1,1,3,1,1,12,"both at once, 3+3, tags"},{768,2,1,0,1,1,1,12,"both at once, 1+1 big"},{768,2,1,1,1,1,1,12,"both at once, 1+1 big, tags"},
   {256,3,0,0,0,3,0,36,"send then read, 3"},{256,6,1,0,3,3,3,36,"both at once, 3+3"},{256,6,1,1,3,3,3,36,"both at once, 3+3, tags"},
   {256,8,0,0,0,3,0,96,"send then read, 8"},{256,8,1,0,4,6,6,96,"both at once, 4+4"},{256,16,1,0,8,3,3,96,"both at once, 8+8"},{256,16,1,1,8,3,3,96,"both at once, 8+8, tags"},{256,32,1,0,16,2,1,64,"skip"} };
  for(int other:{tw,sm}){ int d[2]={hub,other}; unsigned hf=hipHostMallocCoherent|hipHostMallocMapped|hipHostMallocPortable; hipStream_t s[2]; uint32_t *box[2],*fl[2],*res[2],*jo[2]; for(int k=0;k<2;k++){ (void)hipSetDevice(d[k]); if(hipStreamCreate(&s[k])||hipHostMalloc((void**)&box[k],B,hf)||hipHostMalloc((void**)&fl[k],1<<16,hf)||hipHostMalloc((void**)&res[k],64,hf)||hipMalloc((void**)&jo[k],64)){ printf("alloc failed\n"); ExitProcess(2);} }
    printf("== hub with the %s: a swap, both ways at once\n",other==tw?"twin":"small card");
    for(const T& q:tests){ if(q.name[0]=='s'&&q.name[1]=='k') continue; double best=1e9; uint32_t bad=0,stuck=0; for(int rep=0;rep<5&&!stuck;rep++){ const int n=q.kb>50?200:600; for(int k=0;k<2;k++){ memset(box[k],0,B); memset(fl[k],0,1<<16); memset(res[k],0,64); (void)hipSetDevice(d[k]); (void)hipMemset(jo[k],0,64); (void)hipDeviceSynchronize(); }
        for(int k:{1,0}){ (void)hipSetDevice(d[k]); uint32_t *in=box[k],*out=box[1-k],*fi=fl[k],*fo=fl[1-k]; const uint32_t cap=300000;
          if(q.bs==256) sw<256><<<q.G,256,0,s[k]>>>(in,out,fi,fo,jo[k],q.how,q.tag,q.S,q.ps,q.pr,n,res[k],cap); else sw<768><<<q.G,768,0,s[k]>>>(in,out,fi,fo,jo[k],q.how,q.tag,q.S,q.ps,q.pr,n,res[k],cap); (void)hipStreamQuery(s[k]); }
        double t=now(); for(int k=0;k<2;k++){ hipError_t e; while((e=hipStreamQuery(s[k]))==hipErrorNotReady) if(now()-t>8){ printf("TIMEOUT\n"); ExitProcess(3);} if(e){ printf("%s\n",hipGetErrorName(e)); ExitProcess(4);} }
        double us=res[0][2]/100.0/(res[0][3]-20); if(us<best)best=us; bad+=res[0][0]+res[1][0]; stuck+=res[0][1]+res[1][1]; }
      printf("%5.0f KB  %-32s %7.2f us   wrong %u stuck %u\n",q.kb,q.name,best,bad,stuck); }
    for(int k=0;k<2;k++){ (void)hipSetDevice(d[k]); (void)hipHostFree(box[k]); (void)hipHostFree(fl[k]); (void)hipHostFree(res[k]); (void)hipFree(jo[k]); } }
  printf("done\n"); ExitProcess(0); }
