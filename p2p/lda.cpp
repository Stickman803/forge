#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <algorithm>
using Microsoft::WRL::ComPtr;
#define CK(x) do{HRESULT h_=(x); if(FAILED(h_)){printf("FAIL line %d hr %08lx removed %08lx\n",__LINE__,(unsigned long)h_,dev?(unsigned long)dev->GetDeviceRemovedReason():0ul);fflush(stdout);exit(1);}}while(0)
ComPtr<ID3D12Device> dev;
ComPtr<ID3D12Resource> buf(UINT64 n,D3D12_HEAP_TYPE t,UINT node,UINT vis){
  D3D12_HEAP_PROPERTIES h{}; h.Type=t; h.CreationNodeMask=node; h.VisibleNodeMask=vis;
  D3D12_RESOURCE_DESC d{}; d.Dimension=D3D12_RESOURCE_DIMENSION_BUFFER; d.Width=n; d.Height=1; d.DepthOrArraySize=1; d.MipLevels=1; d.SampleDesc.Count=1; d.Layout=D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  auto st=t==D3D12_HEAP_TYPE_UPLOAD?D3D12_RESOURCE_STATE_GENERIC_READ:t==D3D12_HEAP_TYPE_READBACK?D3D12_RESOURCE_STATE_COPY_DEST:D3D12_RESOURCE_STATE_COMMON;
  ComPtr<ID3D12Resource> r; CK(dev->CreateCommittedResource(&h,D3D12_HEAP_FLAG_NONE,&d,st,nullptr,IID_PPV_ARGS(&r))); return r; }
struct Q{ ComPtr<ID3D12CommandQueue> q; ComPtr<ID3D12CommandAllocator> a; ComPtr<ID3D12GraphicsCommandList> l; ComPtr<ID3D12Fence> f; UINT64 v=0; ComPtr<ID3D12QueryHeap> qh; ComPtr<ID3D12Resource> rb; double hz; HANDLE e;
  Q(UINT node,D3D12_COMMAND_LIST_TYPE t){ D3D12_COMMAND_QUEUE_DESC d{}; d.Type=t; d.NodeMask=node; CK(dev->CreateCommandQueue(&d,IID_PPV_ARGS(&q))); CK(dev->CreateCommandAllocator(t,IID_PPV_ARGS(&a))); CK(dev->CreateCommandList(node,t,a.Get(),nullptr,IID_PPV_ARGS(&l))); l->Close(); CK(dev->CreateFence(0,D3D12_FENCE_FLAG_NONE,IID_PPV_ARGS(&f)));
    D3D12_QUERY_HEAP_DESC h{}; h.Type=t==D3D12_COMMAND_LIST_TYPE_COPY?D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP:D3D12_QUERY_HEAP_TYPE_TIMESTAMP; h.Count=2; h.NodeMask=node; CK(dev->CreateQueryHeap(&h,IID_PPV_ARGS(&qh))); rb=buf(16,D3D12_HEAP_TYPE_READBACK,node,node); UINT64 z; CK(q->GetTimestampFrequency(&z)); hz=(double)z; e=CreateEventA(0,0,0,0); }
  double copy(ID3D12Resource*dst,ID3D12Resource*src,UINT64 n,double*wall=nullptr){ CK(a->Reset()); CK(l->Reset(a.Get(),nullptr)); l->EndQuery(qh.Get(),D3D12_QUERY_TYPE_TIMESTAMP,0); l->CopyBufferRegion(dst,0,src,0,n); l->EndQuery(qh.Get(),D3D12_QUERY_TYPE_TIMESTAMP,1); l->ResolveQueryData(qh.Get(),D3D12_QUERY_TYPE_TIMESTAMP,0,2,rb.Get(),0); CK(l->Close());
    LARGE_INTEGER t0,t1,fr; QueryPerformanceFrequency(&fr); QueryPerformanceCounter(&t0); ID3D12CommandList*c=l.Get(); q->ExecuteCommandLists(1,&c); CK(q->Signal(f.Get(),++v)); while(f->GetCompletedValue()<v){ QueryPerformanceCounter(&t1); if(double(t1.QuadPart-t0.QuadPart)/fr.QuadPart>8){printf("TIMEOUT\n");fflush(stdout);exit(2);} YieldProcessor(); } CK(dev->GetDeviceRemovedReason()); QueryPerformanceCounter(&t1); if(wall)*wall=double(t1.QuadPart-t0.QuadPart)/fr.QuadPart;
    UINT64*p; CK(rb->Map(0,nullptr,(void**)&p)); double r=double(p[1]-p[0])/hz; rb->Unmap(0,nullptr); return r; } };
int main(){ setvbuf(stdout,nullptr,_IONBF,0); ComPtr<IDXGIFactory6> f; CreateDXGIFactory1(IID_PPV_ARGS(&f)); ComPtr<IDXGIAdapter1> ad; 
  for(UINT i=0;f->EnumAdapters1(i,&ad)==S_OK;i++){ ComPtr<ID3D12Device> d; if(SUCCEEDED(D3D12CreateDevice(ad.Get(),D3D_FEATURE_LEVEL_11_0,IID_PPV_ARGS(&d)))&&d->GetNodeCount()==2){dev=d;break;} }
  if(!dev){printf("no linked adapter\n");return 1;}
  const UINT64 N=256ull<<20; ComPtr<ID3D12Resource> dflt[2],in[2],up[2],back[2];
  for(int i=0;i<2;i++){ UINT m=1u<<i; dflt[i]=buf(N,D3D12_HEAP_TYPE_DEFAULT,m,3); in[i]=buf(N,D3D12_HEAP_TYPE_DEFAULT,m,3); up[i]=buf(N,D3D12_HEAP_TYPE_UPLOAD,m,m); back[i]=buf(N,D3D12_HEAP_TYPE_READBACK,m,m); }
  for(int ty=0;ty<2;ty++){ auto T=ty?D3D12_COMMAND_LIST_TYPE_COPY:D3D12_COMMAND_LIST_TYPE_COMPUTE; Q q[2]={Q(1,T),Q(2,T)}; printf("== %s queues\n",ty?"copy":"compute");
    for(int i=0;i<2;i++){ uint32_t*p; CK(up[i]->Map(0,nullptr,(void**)&p)); for(UINT64 k=0;k<N/4;k++)p[k]=(uint32_t)(k*2654435761u)^(0x1111u*(i+1+2*ty)); up[i]->Unmap(0,nullptr); double g=0; for(int r=0;r<3;r++)g=std::max(g,N/q[i].copy(in[i].Get(),up[i].Get(),N)*1e-9); double b=0; for(int r=0;r<3;r++)b=std::max(b,N/q[i].copy(back[i].Get(),in[i].Get(),N)*1e-9); double lo=0; for(int r=0;r<3;r++)lo=std::max(lo,N/q[i].copy(dflt[i].Get(),in[i].Get(),N)*1e-9); printf("node %d: RAM to card %.2f, card to RAM %.2f, own memory %.1f GB/s\n",i,g,b,lo); }
    for(int s=0;s<2;s++) for(int push=0;push<2;push++){ int d=1-s, run=push?s:d; printf("node %d -> node %d, %s:",s,d,push?"sender writes":"receiver reads");
      for(UINT64 n:{UINT64(256),UINT64(4096),UINT64(65536),UINT64(1<<20),UINT64(16<<20),N}){ std::vector<double> g,w; for(int r=0;r<(n>(1<<20)?5:200);r++){double wl; g.push_back(q[run].copy(dflt[d].Get(),in[s].Get(),n,&wl)); w.push_back(wl);} std::sort(g.begin(),g.end()); std::sort(w.begin(),w.end()); double m=g[g.size()/2]; printf("  %lluB %.1fus(%.2fGB/s, wall %.0fus)",(unsigned long long)n,m*1e6,n/m*1e-9,w[w.size()/2]*1e6); }
      q[d].copy(back[d].Get(),dflt[d].Get(),N); uint32_t*p; CK(back[d]->Map(0,nullptr,(void**)&p)); UINT64 bad=0; for(UINT64 k=0;k<N/4;k++) bad+=p[k]!=((uint32_t)(k*2654435761u)^(0x1111u*(s+1+2*ty))); back[d]->Unmap(0,nullptr); printf("  wrong words %llu\n",(unsigned long long)bad); 
      q[d].copy(dflt[d].Get(),in[d].Get(),N); } }
}
