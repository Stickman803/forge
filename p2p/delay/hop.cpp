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
// mode 0: one flag for the message. 1: a flag per group. 2: a tag in every 16 bytes, all poll. 3: a tag in every 16 bytes, one thread a group polls first
template<int BS> __global__ void __launch_bounds__(BS) pp(V* in,V* out,V* fin,V* fout,uint32_t* join,int me,int mode,int swap,int per,int n,uint32_t* res,uint32_t cap){
  const uint32_t t=threadIdx.x,g=blockIdx.x,G=gridDim.x,W=G*BS; __shared__ uint32_t stop; if(!t) stop=0; __syncthreads(); uint32_t bad=0,jn=0; uint64_t t0=0;
  auto meet=[&](){ __syncthreads(); if(G>1&&!t){ jn+=G; atomicAdd(join,1u); uint32_t c=0; while((int)(ldl2(join)-jn)<0) if(++c>cap){ stop=1; break; } } __syncthreads(); };
  auto send=[&](uint32_t i){ for(int k=0;k<per;k++){ uint32_t s=k*W+g*BS+t,x=val(i,s); v4 v={x,x+1,x+2,mode>=2?i:x+3}; st4(out+(size_t)s*4,v); } if(mode>=2) return; FENCE; if(mode==0){ meet(); if(!t&&!g) stv(fout,i); } else { __syncthreads(); if(!t) stv(fout+g*32,i); } };
  auto recv=[&](uint32_t i){ if(mode<2){ if(!t&&(mode==1||!g)){ uint32_t c=0; while((int)(ldv(fin+(mode?g*32:0))-i)<0) if(++c>cap){ stop=1; break; } } if(mode==0) meet(); else __syncthreads(); if(stop) return;
      int k=0; for(;k+3<=per;k+=3){ v4 q[3]; uint32_t s=k*W+g*BS+t; ld43(in+(size_t)s*4,in+(size_t)(s+W)*4,in+(size_t)(s+2*W)*4,q[0],q[1],q[2]); for(int z=0;z<3;z++){ uint32_t x=val(i,s+z*W); bad+=(q[z].x!=x)+(q[z].y!=x+1)+(q[z].z!=x+2)+(q[z].w!=x+3); } }
      for(;k<per;k++){ uint32_t s=k*W+g*BS+t,x=val(i,s); v4 q=ld4(in+(size_t)s*4); bad+=(q.x!=x)+(q.y!=x+1)+(q.z!=x+2)+(q.w!=x+3); } }
    else { if(mode==3){ if(!t){ uint32_t c=0; while(ld4(in+(size_t)(g*BS)*4).w!=i) if(++c>cap){ stop=1; break; } } __syncthreads(); if(stop) return; }
      for(int k=0;k<per;k++){ uint32_t s=k*W+g*BS+t,x=val(i,s),c=0; v4 q; do{ q=ld4(in+(size_t)s*4); }while(q.w!=i&&++c<=cap); if(c>cap) atomicOr(&stop,1u); bad+=(q.x!=x)+(q.y!=x+1)+(q.z!=x+2)+(q.w!=i); } }
    meet(); };
  int i=1; for(;i<=n;i++){ if(i==20&&!t&&!g) t0=rtc(); if(swap||me==0){ send(i); recv(i); } else { recv(i); if(!stop) send(i); } if(stop) break; }
  if(!t&&!g){ uint64_t d=rtc()-t0; res[2]=(uint32_t)d; res[3]=i; } if(bad) atomicAdd(res,bad); if(!t&&stop) atomicAdd(res+1,1u); }
static double now(){ return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct T{ const char* name; int bs,G,per,mode; double kb; };
int main(int ac,char** av){ setvbuf(stdout,nullptr,_IONBF,0); int nd=0; (void)hipGetDeviceCount(&nd); int hub=-1,tw=-1,sm=-1; for(int i=0;i<nd;i++){ char b[64]; (void)hipDeviceGetPCIBusId(b,64,i); int bus=strtol(b+5,0,16); if(bus==hub_bus())hub=i; if(bus==twin_bus())tw=i; if(bus==helper_bus())sm=i; } printf("hub %d twin %d small %d\n",hub,tw,sm);
  const size_t B=4<<20; const T tests[]={ {"flag only",256,1,0,0,0},
   {"one group, one flag",256,1,1,0,4},{"tag in the data, one asks",384,1,1,3,4.5},
   {"one group, one flag (the engine)",256,1,3,0,12},{"one bigger group, one flag",768,1,1,0,12},{"three groups, a flag each",256,3,1,1,12},{"tag in the data, all ask",1024,1,1,2,12},{"tag in the data, one asks",1024,1,1,3,12},{"tag, four groups",256,4,1,3,12},
   {"one group, one flag (the engine)",256,1,24,0,96},{"24 groups, a flag each",256,24,1,1,96},{"8 big groups, a flag each",768,8,1,1,96},{"tag, 8 big groups",1024,8,1,3,96},{"tag, 32 groups",256,32,1,3,96} };
  for(int other:{tw,sm}) for(int wc=0;wc<2;wc++){ int d[2]={hub,other}; unsigned hf=hipHostMallocCoherent|hipHostMallocMapped|hipHostMallocPortable|(wc?hipHostMallocWriteCombined:0); hipStream_t s[2]; uint32_t *box[2],*fl[2],*res[2],*jo[2]; for(int k=0;k<2;k++){ (void)hipSetDevice(d[k]); if(hipStreamCreate(&s[k])||hipHostMalloc((void**)&box[k],B,hf)||hipHostMalloc((void**)&fl[k],1<<16,hf)||hipHostMalloc((void**)&res[k],64,hipHostMallocCoherent|hipHostMallocMapped|hipHostMallocPortable)||hipMalloc((void**)&jo[k],64)){ printf("alloc failed\n"); ExitProcess(2);} }
    printf("== hub with the %s, RAM %s\n",other==tw?"twin":"small card",wc?"write-combined":"ordinary");
    for(const T& q:tests) for(int swap=0;swap<2;swap++){ double best=1e9; uint32_t bad=0,stuck=0; for(int rep=0;rep<4&&!stuck;rep++){ const int n=q.kb>50?150:400; for(int k=0;k<2;k++){ memset(box[k],0,B); memset(fl[k],0,1<<16); memset(res[k],0,64); (void)hipSetDevice(d[k]); (void)hipMemset(jo[k],0,64); (void)hipDeviceSynchronize(); }
        for(int k:{1,0}){ (void)hipSetDevice(d[k]); uint32_t *in=box[k],*out=box[1-k],*fi=fl[k],*fo=fl[1-k]; const uint32_t cap=300000;
          if(q.bs==256) pp<256><<<q.G,256,0,s[k]>>>(in,out,fi,fo,jo[k],k,q.mode,swap,q.per,n,res[k],cap); else if(q.bs==384) pp<384><<<q.G,384,0,s[k]>>>(in,out,fi,fo,jo[k],k,q.mode,swap,q.per,n,res[k],cap); else if(q.bs==768) pp<768><<<q.G,768,0,s[k]>>>(in,out,fi,fo,jo[k],k,q.mode,swap,q.per,n,res[k],cap); else pp<1024><<<q.G,1024,0,s[k]>>>(in,out,fi,fo,jo[k],k,q.mode,swap,q.per,n,res[k],cap); (void)hipStreamQuery(s[k]); }
        double t=now(); for(int k=0;k<2;k++){ hipError_t e; while((e=hipStreamQuery(s[k]))==hipErrorNotReady) if(now()-t>8){ printf("TIMEOUT\n"); ExitProcess(3);} if(e){ printf("%s\n",hipGetErrorName(e)); ExitProcess(4);} }
        double us=res[0][2]/100.0/(res[0][3]-20); if(us<best)best=us; bad+=res[0][0]+res[1][0]; stuck+=res[0][1]+res[1][1]; }
      printf("%5.1f KB  %-34s %-10s %7.2f us   wrong %u stuck %u\n",q.kb,q.name,swap?"swap":"round trip",best,bad,stuck); }
    for(int k=0;k<2;k++){ (void)hipSetDevice(d[k]); (void)hipHostFree(box[k]); (void)hipHostFree(fl[k]); (void)hipHostFree(res[k]); (void)hipFree(jo[k]); } }
  printf("done\n"); ExitProcess(0); }
