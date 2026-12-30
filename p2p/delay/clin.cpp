#define CL_TARGET_OPENCL_VERSION 200
#include <CL/cl.h>
#define NOMINMAX
#include <windows.h>
#include <immintrin.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <chrono>
typedef volatile uint32_t V;
static double now(){ return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#define F(n) auto n##_=(decltype(&n))GetProcAddress(L,#n);
static const char* SRC=R"CL(
uint ldv(volatile __global uint* p){ uint v; __asm__ volatile("global_load_dword %0, %1, off glc slc dlc\n s_waitcnt vmcnt(0)":"=v"(v):"v"(p):"memory"); return v; }
__kernel void echo(volatile __global uint* in,volatile __global uint* out,int n,uint cap){ if(get_local_id(0)) return; uint sp=0; for(uint i=1;i<=(uint)n;i++){ while(ldv(in)<i) if(++sp>cap) return; __asm__ volatile("global_store_dword %0, %1, off glc slc dlc\n s_waitcnt_vscnt null, 0"::"v"(out),"v"(i):"memory"); } }
)CL";
int main(){ setvbuf(stdout,nullptr,_IONBF,0); HMODULE L=LoadLibraryA("OpenCL.dll"); F(clGetPlatformIDs) F(clGetPlatformInfo) F(clGetDeviceIDs) F(clGetDeviceInfo) F(clCreateContext) F(clCreateCommandQueue) F(clCreateProgramWithSource) F(clBuildProgram) F(clGetProgramBuildInfo) F(clCreateKernel) F(clCreateBuffer) F(clEnqueueMapBuffer) F(clSetKernelArg) F(clEnqueueNDRangeKernel) F(clFlush) F(clGetEventInfo)
  cl_platform_id pl[4]; cl_uint np=0; clGetPlatformIDs_(4,pl,&np); for(cl_uint a=0;a<np;a++){ char nm[128]; clGetPlatformInfo_(pl[a],CL_PLATFORM_NAME,128,nm,nullptr); if(!strstr(nm,"AMD")) continue; cl_device_id dv[4]; cl_uint nd=0; clGetDeviceIDs_(pl[a],CL_DEVICE_TYPE_GPU,4,dv,&nd);
   for(cl_uint k=0;k<nd;k++){ cl_int e; cl_uint topo[6]={0}; clGetDeviceInfo_(dv[k],0x4037,24,topo,nullptr); int bus=((unsigned char*)topo)[21]; char bn[64]; clGetDeviceInfo_(dv[k],0x4038,64,bn,nullptr); printf("== %s bus %d\n",bn,bus);
    cl_context c=clCreateContext_(nullptr,1,&dv[k],nullptr,nullptr,&e); cl_command_queue q=clCreateCommandQueue_(c,dv[k],0,&e); cl_program p=clCreateProgramWithSource_(c,1,&SRC,nullptr,&e); if(clBuildProgram_(p,1,&dv[k],"-cl-std=CL2.0",nullptr,nullptr)){ char lg[3000]; clGetProgramBuildInfo_(p,dv[k],CL_PROGRAM_BUILD_LOG,3000,lg,nullptr); printf("%s\n",lg); continue; } cl_kernel kr=clCreateKernel_(p,"echo",&e);
    const size_t N=65536; auto mk=[&](cl_mem_flags fl,V** h){ cl_map_flags mf=fl==(1<<6)?CL_MAP_WRITE:(CL_MAP_READ|CL_MAP_WRITE); cl_mem m=clCreateBuffer_(c,CL_MEM_READ_WRITE|fl,N,nullptr,&e); if(e){printf("buffer %d\n",e);return m;} *h=(V*)clEnqueueMapBuffer_(q,m,CL_TRUE,mf,0,N,0,nullptr,nullptr,&e); return m; };
    V *hr,*hb,*hv; cl_mem mr=mk(CL_MEM_ALLOC_HOST_PTR,&hr), mb=mk(CL_MEM_ALLOC_HOST_PTR,&hb), mv=mk(1<<6,&hv); double t0=now(); for(int i=0;i<256;i++)(void)hv[i]; double rd=(now()-t0)/256*1e9; bool direct=rd>50; printf("CPU reads the card buffer at %.0f ns a word (slow means it really is card memory)\n",rd);
    const char* nm2[6]={"flag in RAM","flag in card memory","card memory, whole line","card memory, then CPU reads it back","card memory, then 4 KB behind it","card memory, 32 KB behind it"};
    for(int mode=0;mode<6&&(mode==0||direct);mode++){ V* f=mode?hv:hr; cl_mem mf=mode?mv:mr; const int n=2000; cl_uint cap=2000000; double best=1e9; bool ok=true; for(int rep=0;rep<4&&ok;rep++){ f[0]=0; hb[0]=0; _mm_sfence(); (void)f[0]; Sleep(2); clSetKernelArg_(kr,0,sizeof mf,&mf); clSetKernelArg_(kr,1,sizeof mb,&mb); clSetKernelArg_(kr,2,4,&n); clSetKernelArg_(kr,3,4,&cap); size_t g=64; cl_event ev; e=clEnqueueNDRangeKernel_(q,kr,1,nullptr,&g,&g,0,nullptr,&ev); clFlush_(q); if(e){printf("launch %d\n",e);ok=false;break;} double t=0; for(int i=1;i<=n;i++){ if(i==2)t=now(); f[0]=i; if(mode==2) for(int z=1;z<16;z++) f[z]=i; _mm_sfence(); if(mode>=4){ int w=mode==4?1024:8192; for(int z=0;z<w;z++) f[1024+z]=i; _mm_sfence(); } if(mode==3)(void)f[0]; double w=now(); while(hb[0]<(uint32_t)i) if(now()-w>3){ok=false;break;} if(!ok)break; } double x=(now()-t)/(n-1); if(x<best)best=x; double w=now(); cl_int st=1; do{ clGetEventInfo_(ev,CL_EVENT_COMMAND_EXECUTION_STATUS,4,&st,nullptr); if(now()-w>7){printf("TIMEOUT\n");ExitProcess(3);} }while(st>0); }
     if(ok) printf("  %-38s %.2f us there and back\n",nm2[mode],best*1e6); else printf("  %-38s STUCK at %u\n",nm2[mode],hb[0]); } } }
  printf("done\n"); ExitProcess(0); }
