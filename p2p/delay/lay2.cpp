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
// a layer: every group reads the card's memory for W ticks of 10 ns, all meet, the two cards swap per*S*4 KB, all meet
// how 0: no swap. 1: S groups send, then wait and read. 2: S groups send while S others wait and read. tag 1: the round number sits in every 16 bytes and no flag is used
__global__ __launch_bounds__(256) void lay(const v4* bulk,uint32_t mask,V* in,V* out,V* fin,V* fout,V* pout,uint32_t* join,int W,int how,int tag,int S,int per,int push,int n,uint32_t* res,uint32_t cap,V* ram,int keep,int work,int lead){
  const uint32_t t=threadIdx.x,g=blockIdx.x,G=gridDim.x; __shared__ uint32_t stop; if(!t) stop=0; __syncthreads(); uint32_t bad=0,jn=0,at=g*256+t; v4 sum={0,0,0,0}; uint64_t t0=0,a=0,acc=0; const uint32_t SL=1u<<18,D=S*256;
  auto meet=[&](){ __syncthreads(); if(!t){ jn+=G; atomicAdd(join,1u); uint32_t c=0; while((int)(ldl2(join)-jn)<0) if(++c>cap){ stop=1; break; } } __syncthreads(); };
  auto send=[&](uint32_t i,uint32_t gg){ V* o=out+(size_t)(i&1)*SL; for(int k=0;k<per;k++){ uint32_t s=k*D+gg*256+t,x=val(i,s); v4 v={x,x+1,x+2,tag?i:x+3}; st4(o+(size_t)s*4,v); } if(!tag){ FENCE; __syncthreads(); if(!t) stv(fout+gg*32,i); } if(push){ FENCE; __syncthreads(); if((int)t<push) stv(pout+(gg*256+t)*16,i); } };
  auto recv=[&](uint32_t i,uint32_t gg){ V* q0=in+(size_t)(i&1)*SL; if(!t){ uint32_t c=0; if(tag){ while(ld4(q0+(size_t)((per-1)*D+gg*256+255)*4).w!=i) if(++c>cap){ stop=1; break; } } else while((int)(ldv(fin+gg*32)-i)<0) if(++c>cap){ stop=1; break; } } __syncthreads(); if(stop) return;
    int k=0; if(!tag) for(;k+3<=per;k+=3){ v4 q[3]; uint32_t s=k*D+gg*256+t; ld43(q0+(size_t)s*4,q0+(size_t)(s+D)*4,q0+(size_t)(s+2*D)*4,q[0],q[1],q[2]); for(int z=0;z<3;z++){ uint32_t x=val(i,s+z*D); bad+=(q[z].x!=x)+(q[z].y!=x+1)+(q[z].z!=x+2)+(q[z].w!=x+3); } }
    for(;k<per;k++){ uint32_t s=k*D+gg*256+t,x=val(i,s),c=0; v4 q; if(tag){ do{ q=ld4(q0+(size_t)s*4); }while(q.w!=i&&++c<=cap); if(c>cap) atomicOr(&stop,1u); bad+=(q.x!=x)+(q.y!=x+1)+(q.z!=x+2)+(q.w!=i); } else { q=ld4(q0+(size_t)s*4); bad+=(q.x!=x)+(q.y!=x+1)+(q.z!=x+2)+(q.w!=x+3); } } };
  int i=1; for(;i<=n;i++){ if(i==20&&!t&&!g){ t0=rtc(); acc=0; } uint64_t b=rtc(); if((keep==6||keep==7)&&g==G-1){ while((int64_t)(rtc()-b)<W-lead) asm volatile("s_sleep 1":::"memory"); if(!t){ if(keep==6) stv(ram+t,i); else sum.x+=ldv(ram); } while((int64_t)(rtc()-b)<W) asm volatile("s_sleep 1":::"memory"); } else if(keep&&g==G-1){ do{ if(!t){ if(keep==5) stv(ram+t,i); else sum.x+=ldv(ram); } if(keep>7) for(int z=0;z<keep;z++) asm volatile("s_nop 15":::"memory"); }while((int64_t)(rtc()-b)<W); } else if(work==1) do{ for(int z=0;z<64;z++) at=at*1664525u+1013904223u+(at>>7); sum.x^=at; }while((int64_t)(rtc()-b)<W); else if(work==2) do{ asm volatile("s_sleep 4":::"memory"); }while((int64_t)(rtc()-b)<W); else do{ sum^=bulk[at&mask]; at+=G*256; }while((int64_t)(rtc()-b)<W); meet(); if(!t&&!g) a=rtc();
    if(how==1&&(int)g<S){ send(i,g); recv(i,g); } else if(how==2){ if((int)g<S) send(i,g); else if((int)g<2*S) recv(i,g-S); } meet(); if(!t&&!g) acc+=rtc()-a; if(stop) break; }
  if(!t&&!g){ uint64_t d=rtc()-t0; res[2]=(uint32_t)d; res[3]=i; res[4]=(uint32_t)acc; } if(bad) atomicAdd(res,bad); if(!t&&stop) atomicAdd(res+1,1u); if(sum.x+sum.y+sum.z+sum.w==1234567u) atomicAdd(res+5,1u); }
static double now(){ return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct T{ double kb; int S,per,how,tag,push; const char* name; };
int main(int ac,char** av){ setvbuf(stdout,nullptr,_IONBF,0); const int W=ac>1?atoi(av[1]):3000,direct=ac>2?atoi(av[2]):0,G=40; int nd=0; const int keep=ac>3?atoi(av[3]):0,work=ac>4?atoi(av[4]):0,few=ac>5?atoi(av[5]):0,lead=ac>6?atoi(av[6]):0; (void)hipGetDeviceCount(&nd); int hub=-1,tw=-1,sm=-1; for(int i=0;i<nd;i++){ char b[64]; (void)hipDeviceGetPCIBusId(b,64,i); int bus=strtol(b+5,0,16); if(bus==hub_bus())hub=i; if(bus==twin_bus())tw=i; if(bus==helper_bus())sm=i; }
  int can=0; (void)hipDeviceCanAccessPeer(&can,hub,tw); printf("compute phase %.1f us, peer access %d, keep %d, lead %.1f us, work %d\n",W/100.0,can,keep,lead/100.0,work); const size_t B=8<<20,M=1ull<<30;
  const T tests[]={ {0,0,0,0,0,0,"no swap"},{4,1,1,1,0,0,"send then read"},{4,1,1,1,1,0,"send then read, tags"},{4,1,1,2,0,0,"both at once"},{12,1,3,1,0,0,"send then read, one group"},{12,3,1,1,0,0,"send then read"},{12,3,1,1,1,0,"send then read, tags"},{12,3,1,2,0,0,"both at once"},{12,3,1,2,1,0,"both at once, tags"},{24,3,2,2,0,0,"both at once"},{24,3,2,2,1,0,"both at once, tags"},{48,4,3,2,0,0,"both at once"},{48,4,3,2,1,0,"both at once, tags"},{96,1,24,1,0,0,"send then read, one group"},{96,8,3,1,0,0,"send then read"},{96,8,3,2,0,0,"both at once"},{96,8,3,2,1,0,"both at once, tags"},{192,16,3,2,0,0,"both at once"},{192,16,3,2,1,0,"both at once, tags"},
    {4,1,1,1,0,64,"send then read, 64 behind"},{12,3,1,2,0,64,"both at once, 64 behind"},{96,8,3,2,0,64,"both at once, 64 behind"} };
  for(int other:{tw,sm}) for(int path=0;path<(direct&&can&&other==tw?2:1);path++){ int d[2]={hub,other}; unsigned hf=hipHostMallocCoherent|hipHostMallocMapped|hipHostMallocPortable; hipStream_t s[2]; uint32_t *hb[2],*vb[2],*res[2],*jo[2],*ob[2]; v4* bulk[2]; for(int k=0;k<2;k++){ (void)hipSetDevice(d[k]); if(path) (void)hipDeviceEnablePeerAccess(d[1-k],0); if(hipHostMalloc((void**)&ob[k],64<<20,hf)||hipStreamCreate(&s[k])||hipHostMalloc((void**)&hb[k],B,hf)||hipMalloc((void**)&vb[k],B)||hipHostMalloc((void**)&res[k],64,hf)||hipMalloc((void**)&jo[k],64)||hipMalloc((void**)&bulk[k],M)){ printf("alloc failed\n"); ExitProcess(2);} }
    printf("== hub with the %s, %s\n",other==tw?"twin":"small card",path?"straight into the other card":"through RAM"); double base=0;
    for(const T& q:tests){ if(q.push&&!path) continue; if(few&&q.how&&!(q.kb==4&&q.how==1&&!q.push)&&!(q.kb==12&&q.tag)) continue; double best=1e9,own=0; uint32_t bad=0,stuck=0; for(int rep=0;rep<5&&!stuck;rep++){ const int n=300; for(int k=0;k<2;k++){ memset(hb[k],0,B); memset(res[k],0,64); (void)hipSetDevice(d[k]); (void)hipMemset(vb[k],0,B); (void)hipMemset(jo[k],0,64); (void)hipDeviceSynchronize(); }
        for(int k:{1,0}){ (void)hipSetDevice(d[k]); uint32_t *in=path?vb[k]:hb[k],*out=path?vb[1-k]:hb[1-k]; const size_t F=(4<<20)/4,P=(6<<20)/4; lay<<<G,256,0,s[k]>>>(bulk[k],(uint32_t)(M/16-1),in,out,in+F,out+F,out+P,jo[k],W,q.how,q.tag,q.S,q.per,q.push,n,res[k],300000u,keep==2?ob[k]:hb[k]+(7<<20)/4,(keep==3&&k==1)||(keep==4&&k==0)?0:keep,work,lead); (void)hipStreamQuery(s[k]); }
        double t=now(); for(int k=0;k<2;k++){ hipError_t e; while((e=hipStreamQuery(s[k]))==hipErrorNotReady) if(now()-t>8){ printf("TIMEOUT\n"); ExitProcess(3);} if(e){ printf("%s\n",hipGetErrorName(e)); ExitProcess(4);} }
        double us=res[0][2]/100.0/(res[0][3]-20); if(us<best){ best=us; own=res[0][4]/100.0/(res[0][3]-20); } bad+=res[0][0]+res[1][0]; stuck+=res[0][1]+res[1][1]; }
      if(!q.how) base=best; printf("%5.0f KB  %-28s layer %7.2f us   the swap costs %6.2f us   wrong %u stuck %u\n",q.kb,q.name,best,best-base,bad,stuck); }
    for(int k=0;k<2;k++){ (void)hipSetDevice(d[k]); (void)hipHostFree(ob[k]); (void)hipHostFree(hb[k]); (void)hipFree(vb[k]); (void)hipHostFree(res[k]); (void)hipFree(jo[k]); (void)hipFree(bulk[k]); } }
  printf("done\n"); ExitProcess(0); }
