#include <hip/hip_runtime.h>
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <immintrin.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <chrono>
typedef volatile uint32_t V; struct O16{BOOL a,GPUUploadHeapSupported;};
__device__ inline uint32_t ldv(V* p){ uint32_t v; asm volatile("global_load_dword %0, %1, off glc slc dlc\n s_waitcnt vmcnt(0)":"=v"(v):"v"(p):"memory"); return v; }
__global__ void echo(V* in,V* out,int n,int ram,uint32_t cap,uint32_t* st){ if(threadIdx.x) return; uint32_t sp=0; for(int i=1;i<=n;i++){ while((ram?atomicAdd((uint32_t*)in,0u):ldv(in))<(uint32_t)i) if(++sp>cap){ st[0]=i; return; } atomicExch((uint32_t*)out,(uint32_t)i); } st[0]=n+1; st[1]=sp; }
static double now(){ return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(){ setvbuf(stdout,nullptr,_IONBF,0); int nd=0; (void)hipGetDeviceCount(&nd); IDXGIFactory6* f; CreateDXGIFactory1(IID_PPV_ARGS(&f)); IDXGIAdapter1* ad;
  for(UINT ai=0;f->EnumAdapters1(ai,&ad)==S_OK;ai++){ DXGI_ADAPTER_DESC1 ds; ad->GetDesc1(&ds); if(ds.VendorId!=0x1002) continue; int h=-1; for(int i=0;i<nd;i++){ hipDeviceProp_t p; (void)hipGetDeviceProperties(&p,i); if(!memcmp(p.luid,&ds.AdapterLuid,8)) h=i; } char b[64]="?"; if(h>=0)(void)hipDeviceGetPCIBusId(b,64,h); printf("== %ls HIP %d %s\n",ds.Description,h,b); if(h<0) continue;
    ID3D12Device* dev=nullptr; HRESULT hr=D3D12CreateDevice(ad,D3D_FEATURE_LEVEL_12_0,IID_PPV_ARGS(&dev)); if(FAILED(hr)){printf("device %08lx\n",(unsigned long)hr);continue;} O16 o16{}; hr=dev->CheckFeatureSupport((D3D12_FEATURE)45,&o16,sizeof o16); printf("CPU-writable card memory supported: %d (%08lx)\n",o16.GPUUploadHeapSupported,(unsigned long)hr);
    (void)hipSetDevice(h); hipStream_t s; (void)hipStreamCreate(&s); unsigned hf=hipHostMallocCoherent|hipHostMallocMapped; uint32_t *ram,*back,*st; (void)hipHostMalloc(&ram,4096,hf); (void)hipHostMalloc(&back,4096,hf); (void)hipHostMalloc(&st,64,hf);
    uint32_t *cpu=nullptr,*gpu=nullptr; if(o16.GPUUploadHeapSupported){ const UINT64 N=1<<20; D3D12_HEAP_PROPERTIES hp{}; hp.Type=(D3D12_HEAP_TYPE)5; D3D12_RESOURCE_DESC d{}; d.Dimension=D3D12_RESOURCE_DIMENSION_BUFFER; d.Width=N; d.Height=1; d.DepthOrArraySize=1; d.MipLevels=1; d.SampleDesc.Count=1; d.Layout=D3D12_TEXTURE_LAYOUT_ROW_MAJOR; ID3D12Resource* r=nullptr; hr=dev->CreateCommittedResource(&hp,D3D12_HEAP_FLAG_SHARED,&d,D3D12_RESOURCE_STATE_COMMON,nullptr,IID_PPV_ARGS(&r)); printf("create shared %08lx\n",(unsigned long)hr); HANDLE sh=nullptr; if(r){ hr=dev->CreateSharedHandle(r,nullptr,GENERIC_ALL,nullptr,&sh); printf("handle %08lx\n",(unsigned long)hr); } if(sh){ (void)r->Map(0,nullptr,(void**)&cpu); auto rd=r->GetDesc(); hipExternalMemoryHandleDesc m{}; m.type=hipExternalMemoryHandleTypeD3D12Resource; m.handle.win32.handle=sh; m.size=dev->GetResourceAllocationInfo(0,1,&rd).SizeInBytes; m.flags=hipExternalMemoryDedicated; hipExternalMemory_t em; hipError_t e=hipImportExternalMemory(&em,&m); hipExternalMemoryBufferDesc bd{}; bd.size=N; if(!e) e=hipExternalMemoryGetMappedBuffer((void**)&gpu,em,&bd); printf("import %s, CPU pointer %p\n",hipGetErrorName(e),(void*)cpu); } }
    for(int mode=0;mode<4;mode++){ int isram=mode==0; if(!isram&&(!cpu||!gpu)) break; V* c=isram?ram:cpu; uint32_t* g=isram?ram:gpu; double best=1e9; bool ok=true; const int n=2000; for(int rep=0;rep<4&&ok;rep++){ c[0]=0; back[0]=0; memset(st,0,64); _mm_sfence(); Sleep(2); echo<<<1,32,0,s>>>(g,back,n,isram,800000u,st); (void)hipStreamQuery(s); c[0]=1; _mm_sfence(); double t0=now(); while(((V*)back)[0]<1) if(now()-t0>2){ok=false;break;} if(!ok)break; double t=now(); for(int i=2;i<=n;i++){ if(mode==3){ __m512i* q=nullptr; (void)q; } c[0]=i; if(mode==2){ for(int k=1;k<16;k++) c[k]=i; } _mm_sfence(); if(mode==3) (void)c[0]; double w=now(); while(((V*)back)[0]<(uint32_t)i) if(now()-w>1){ok=false;break;} if(!ok)break; } double x=(now()-t)/(n-1); if(x<best)best=x; double w=now(); while(hipStreamQuery(s)==hipErrorNotReady) if(now()-w>6){printf("TIMEOUT\n");ExitProcess(3);} }
      const char* nm[4]={"flag in RAM","flag in card memory","flag in card memory, whole line written","flag in card memory, then CPU reads it back"}; printf("  %-46s %s %.2f us there and back\n",nm[mode],ok?"":"STUCK",best*1e6); while(hipStreamQuery(s)==hipErrorNotReady) Sleep(1); }
  } printf("done\n"); ExitProcess(0); }
