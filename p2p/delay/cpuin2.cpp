#include <hip/hip_runtime.h>
#define NOMINMAX
#include <windows.h>
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_win32.h>
#include <vector>
#include <immintrin.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <chrono>
typedef volatile uint32_t V; struct O16{BOOL a,GPUUploadHeapSupported;};
__device__ inline uint32_t ldv(V* p){ uint32_t v; asm volatile("global_load_dword %0, %1, off glc slc dlc\n s_waitcnt vmcnt(0)":"=v"(v):"v"(p):"memory"); return v; }
__global__ void echo(V* in,V* out,int n,int ram,uint32_t cap,uint32_t* st){ if(threadIdx.x) return; uint32_t sp=0; for(int i=1;i<=n;i++){ while(ldv(in)<(uint32_t)i) if(++sp>cap){ st[0]=i; return; } { asm volatile("global_store_dword %0, %1, off glc slc dlc\n s_waitcnt_vscnt null, 0"::"v"(out),"v"((uint32_t)i):"memory"); } } st[0]=n+1; st[1]=sp; }
static double now(){ return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(){ setvbuf(stdout,nullptr,_IONBF,0); HMODULE L=LoadLibraryA("vulkan-1.dll"); auto gi=(PFN_vkGetInstanceProcAddr)GetProcAddress(L,"vkGetInstanceProcAddr"); VkInstance in=nullptr;
#define I(n) auto n=(PFN_##n)gi(in,#n);
  I(vkCreateInstance) VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO}; ai.apiVersion=VK_API_VERSION_1_3; VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ci.pApplicationInfo=&ai; if(vkCreateInstance(&ci,nullptr,&in)) return 1;
  I(vkEnumeratePhysicalDevices) I(vkGetPhysicalDeviceProperties2) I(vkGetPhysicalDeviceMemoryProperties) I(vkCreateDevice) I(vkGetDeviceProcAddr)
  int nd=0; (void)hipGetDeviceCount(&nd); uint32_t n0=8; VkPhysicalDevice pd[8]; vkEnumeratePhysicalDevices(in,&n0,pd);
  for(int h=0;h<nd;h++){ char b[64]; (void)hipDeviceGetPCIBusId(b,64,h); int bus=strtol(b+5,0,16); VkPhysicalDevice p=nullptr; for(uint32_t i=0;i<n0;i++){ VkPhysicalDevicePCIBusInfoPropertiesEXT bi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT}; VkPhysicalDeviceProperties2 q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2}; q.pNext=&bi; vkGetPhysicalDeviceProperties2(pd[i],&q); if(q.properties.vendorID==0x1002&&(int)bi.pciBus==bus) p=pd[i]; } printf("== bus %d HIP %d\n",bus,h); if(!p){printf("no vulkan twin\n");continue;}
    float pr=1; VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qi.queueCount=1; qi.pQueuePriorities=&pr; const char* ex[]={"VK_KHR_external_memory_win32"}; VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; di.queueCreateInfoCount=1; di.pQueueCreateInfos=&qi; di.enabledExtensionCount=1; di.ppEnabledExtensionNames=ex; VkDevice dv; VkResult r=vkCreateDevice(p,&di,nullptr,&dv); if(r){printf("vk device %d\n",r);continue;}
#define D(n) auto n=(PFN_##n)vkGetDeviceProcAddr(dv,#n);
    D(vkAllocateMemory) D(vkMapMemory) D(vkGetMemoryWin32HandleKHR) VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(p,&mp); int ty=-1; for(uint32_t i=0;i<mp.memoryTypeCount;i++) if((mp.memoryTypes[i].propertyFlags&15)==7&&ty<0) ty=i; const size_t N=1<<20; VkExportMemoryAllocateInfo xi{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO}; xi.handleTypes=VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT; VkMemoryAllocateInfo mi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; mi.pNext=&xi; mi.allocationSize=N; mi.memoryTypeIndex=ty; VkDeviceMemory m=nullptr; r=vkAllocateMemory(dv,&mi,nullptr,&m); uint32_t *cpu=nullptr,*gpu=nullptr; printf("type %d alloc %d",ty,r); if(!r) r=vkMapMemory(dv,m,0,N,0,(void**)&cpu); HANDLE sh=nullptr; VkMemoryGetWin32HandleInfoKHR gh{VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR}; gh.memory=m; gh.handleType=VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT; if(!r) r=vkGetMemoryWin32HandleKHR(dv,&gh,&sh); printf(" export %d",r);
    (void)hipSetDevice(h); if(!r){ hipExternalMemoryHandleDesc x{}; x.type=hipExternalMemoryHandleTypeOpaqueWin32; x.handle.win32.handle=sh; x.size=N; hipExternalMemory_t em; hipError_t e=hipImportExternalMemory(&em,&x); hipExternalMemoryBufferDesc bd{}; bd.size=N; if(!e) e=hipExternalMemoryGetMappedBuffer((void**)&gpu,em,&bd); printf(" import %s",hipGetErrorName(e)); } printf("\n");
    hipStream_t s; (void)hipStreamCreate(&s); unsigned hf=hipHostMallocCoherent|hipHostMallocMapped; uint32_t *ram,*back,*st; (void)hipHostMalloc(&ram,4096,hf); (void)hipHostMalloc(&back,4096,hf); (void)hipHostMalloc(&st,64,hf);
    const char* nm[6]={"flag in RAM","flag in card memory","card memory, whole 64-byte line","card memory, then CPU reads it back","card memory, then 4 KB more behind it","card memory, streaming store"};
    for(int mode=0;mode<6;mode++){ bool isram=mode==0; if(!isram&&(!cpu||!gpu)) break; V* c=isram?ram:cpu; uint32_t* g=isram?ram:gpu; const int n=2000; double best=1e9; bool ok=true; for(int rep=0;rep<4&&ok;rep++){ c[0]=0; back[0]=0; memset(st,0,64); _mm_sfence(); Sleep(2); echo<<<1,32,0,s>>>(g,back,n,isram,2000000u,st); (void)hipStreamQuery(s); double t=0; for(int i=1;i<=n;i++){ if(i==2) t=now(); 
          if(mode==5) _mm_stream_si32((int*)c,i); else c[0]=i; if(mode==2) for(int q=1;q<16;q++) c[q]=i; if(mode==4){ _mm_sfence(); for(int q=1024;q<2048;q++) c[q]=i; } _mm_sfence(); if(mode==3) (void)c[0]; double w=now(); while(((V*)back)[0]<(uint32_t)i) if(now()-w>3){ok=false;break;} if(!ok)break; } double x=(now()-t)/(n-1); if(x<best)best=x; double w=now(); while(hipStreamQuery(s)==hipErrorNotReady) if(now()-w>7){printf("TIMEOUT\n");ExitProcess(3);} }
      if(ok) printf("  %-40s %.2f us there and back\n",nm[mode],best*1e6); else printf("  %-40s STUCK at %u\n",nm[mode],back[0]); } }
  printf("done\n"); ExitProcess(0); }
