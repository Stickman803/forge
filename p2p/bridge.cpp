#include <hip/hip_runtime.h>
#define NOMINMAX
#include <windows.h>
#include "buses.hpp"
#include <d3d12.h>
#include <dxgi1_6.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <chrono>
static ID3D12Device* dev=nullptr;
#define CK(x) do{HRESULT h_=(x); if(FAILED(h_)){printf("FAIL line %d hr %08lx removed %08lx\n",__LINE__,(unsigned long)h_,dev?(unsigned long)dev->GetDeviceRemovedReason():0ul);ExitProcess(1);}}while(0)
__global__ void fill(uint32_t* p,uint32_t v,int n){ for(int i=blockIdx.x*256+threadIdx.x;i<n;i+=gridDim.x*256) p[i]=v+i; }
__global__ void check(const uint32_t* p,uint32_t v,int n,uint32_t* bad){ uint32_t b=0; for(int i=blockIdx.x*256+threadIdx.x;i<n;i+=gridDim.x*256) b+=p[i]!=v+i; if(b) atomicAdd(bad,b); }
static double now(){ return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static ID3D12Resource* mk(UINT64 n,D3D12_HEAP_TYPE t,UINT node,UINT vis,D3D12_HEAP_FLAGS fl){ D3D12_HEAP_PROPERTIES h{}; h.Type=t; h.CreationNodeMask=node; h.VisibleNodeMask=vis; D3D12_RESOURCE_DESC d{}; d.Dimension=D3D12_RESOURCE_DIMENSION_BUFFER; d.Width=n; d.Height=1; d.DepthOrArraySize=1; d.MipLevels=1; d.SampleDesc.Count=1; d.Layout=D3D12_TEXTURE_LAYOUT_ROW_MAJOR; if(t==D3D12_HEAP_TYPE_DEFAULT) d.Flags=D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  ID3D12Resource* r=nullptr; HRESULT hr=dev->CreateCommittedResource(&h,fl,&d,t==D3D12_HEAP_TYPE_READBACK?D3D12_RESOURCE_STATE_COPY_DEST:D3D12_RESOURCE_STATE_COMMON,nullptr,IID_PPV_ARGS(&r)); if(FAILED(hr)) printf("create node %u visible %u flags %x: %08lx\n",node,vis,(unsigned)fl,(unsigned long)hr); return r; }
static bool wait(hipStream_t s,const char* w){ double t=now(); hipError_t e; while((e=hipStreamQuery(s))==hipErrorNotReady){ if(now()-t>6){printf("%s TIMEOUT\n",w); ExitProcess(3);} } if(e) printf("%s: %s\n",w,hipGetErrorName(e)); return e==hipSuccess; }
int main(){ setvbuf(stdout,nullptr,_IONBF,0); IDXGIFactory6* f; CreateDXGIFactory1(IID_PPV_ARGS(&f)); IDXGIAdapter1* ad; for(UINT i=0;f->EnumAdapters1(i,&ad)==S_OK;i++){ ID3D12Device* d=nullptr; if(SUCCEEDED(D3D12CreateDevice(ad,D3D_FEATURE_LEVEL_11_0,IID_PPV_ARGS(&d)))&&d->GetNodeCount()==2){dev=d;break;} } if(!dev){printf("no link\n");return 1;}
  int hd[2]={-1,-1}, nd=0; (void)hipGetDeviceCount(&nd); for(int i=0;i<nd;i++){ char b[64]; (void)hipDeviceGetPCIBusId(b,64,i); int bus=strtol(b+5,0,16); if(bus==hub_bus())hd[0]=i; if(bus==twin_bus())hd[1]=i; } printf("hub is HIP %d, twin is HIP %d\n",hd[0],hd[1]);
  const UINT64 N=64ull<<20; const int W=(int)(N/4);
  for(int own=0;own<2;own++) for(UINT vis: {3u,(1u<<own)}){ ID3D12Resource* r=mk(N,D3D12_HEAP_TYPE_DEFAULT,1u<<own,vis,D3D12_HEAP_FLAG_SHARED); if(!r) continue; HANDLE h=nullptr; HRESULT hr=dev->CreateSharedHandle(r,nullptr,GENERIC_ALL,nullptr,&h); if(FAILED(hr)){printf("share handle %08lx\n",(unsigned long)hr);continue;}
    auto rd=r->GetDesc(); auto ai=dev->GetResourceAllocationInfo(1u<<own,1,&rd);
    D3D12_COMMAND_QUEUE_DESC qd{}; qd.Type=D3D12_COMMAND_LIST_TYPE_COMPUTE; qd.NodeMask=1u<<own; ID3D12CommandQueue* q; CK(dev->CreateCommandQueue(&qd,IID_PPV_ARGS(&q))); ID3D12CommandAllocator* a; CK(dev->CreateCommandAllocator(qd.Type,IID_PPV_ARGS(&a))); ID3D12GraphicsCommandList* l; CK(dev->CreateCommandList(1u<<own,qd.Type,a,nullptr,IID_PPV_ARGS(&l))); l->Close(); ID3D12Fence* fe; CK(dev->CreateFence(0,D3D12_FENCE_FLAG_NONE,IID_PPV_ARGS(&fe))); UINT64 fv=0; ID3D12Resource* rb=mk(N,D3D12_HEAP_TYPE_READBACK,1u<<own,1u<<own,D3D12_HEAP_FLAG_NONE);
    auto verify=[&](uint32_t v){ CK(a->Reset()); CK(l->Reset(a,nullptr)); l->CopyBufferRegion(rb,0,r,0,N); CK(l->Close()); ID3D12CommandList* c=l; q->ExecuteCommandLists(1,&c); CK(q->Signal(fe,++fv)); double t=now(); while(fe->GetCompletedValue()<fv) if(now()-t>6){printf("dx TIMEOUT\n");ExitProcess(3);} CK(dev->GetDeviceRemovedReason()); uint32_t* p; CK(rb->Map(0,nullptr,(void**)&p)); long long bad=0; for(int i=0;i<W;i++) bad+=p[i]!=v+i; rb->Unmap(0,nullptr); return bad; };
    for(int who=0;who<2;who++){ (void)hipSetDevice(hd[who]); hipExternalMemoryHandleDesc m{}; m.type=hipExternalMemoryHandleTypeD3D12Resource; m.handle.win32.handle=h; m.size=ai.SizeInBytes; m.flags=hipExternalMemoryDedicated; hipExternalMemory_t em=nullptr; hipError_t e=hipImportExternalMemory(&em,&m); printf("memory on %s (visible %u), used by %s: import %s",own?"twin":"hub",vis,who?"twin":"hub",hipGetErrorName(e)); if(e){printf("\n");continue;}
      hipExternalMemoryBufferDesc bd{}; bd.size=N; void* p=nullptr; e=hipExternalMemoryGetMappedBuffer(&p,em,&bd); printf(", map %s %p\n",hipGetErrorName(e),p); if(e){continue;}
      hipStream_t s; (void)hipStreamCreate(&s); uint32_t v=0x51000000u+own*0x100000u*16+who*0x7777u+vis; fill<<<256,256,0,s>>>((uint32_t*)p,v,W); if(!wait(s,"fill")) continue; printf("   owner's DirectX sees wrong words: %lld of %d\n",verify(v),W);
      double best=1e9; for(int k=0;k<4;k++){ double t=now(); for(int j=0;j<10;j++) fill<<<256,256,0,s>>>((uint32_t*)p,v,W); wait(s,"rate"); double x=(now()-t)/10; if(x<best)best=x; } printf("   kernel writes %.2f GB/s",N/best*1e-9);
      uint32_t* bad; (void)hipMalloc(&bad,4); uint32_t z=0; (void)hipMemcpy(bad,&z,4,hipMemcpyHostToDevice); double t=now(); check<<<256,256,0,s>>>((uint32_t*)p,v,W,bad); wait(s,"check"); double x=now()-t; (void)hipMemcpy(&z,bad,4,hipMemcpyDeviceToHost); printf(", kernel reads %.2f GB/s wrong %u\n",N/x*1e-9,z); (void)hipFree(bad);
      (void)hipDestroyExternalMemory(em); }
  } printf("done\n"); ExitProcess(0); }
