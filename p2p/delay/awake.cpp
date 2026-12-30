#define NOMINMAX
#include <windows.h>
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <immintrin.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>
typedef volatile uint32_t V;
static double now(){ return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#define OK(x) do{VkResult r_=(x); if(r_){printf("line %d: %d\n",__LINE__,r_);ExitProcess(1);}}while(0)
int main(int ac,char** av){ setvbuf(stdout,nullptr,_IONBF,0); HMODULE L=LoadLibraryA("vulkan-1.dll"); auto gi=(PFN_vkGetInstanceProcAddr)GetProcAddress(L,"vkGetInstanceProcAddr"); VkInstance in=nullptr;
#define I(n) auto n=(PFN_##n)gi(in,#n);
#define D(n) auto n=(PFN_##n)vkGetDeviceProcAddr(dv,#n);
 I(vkCreateInstance) VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO}; ai.apiVersion=VK_API_VERSION_1_3; VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ci.pApplicationInfo=&ai; OK(vkCreateInstance(&ci,nullptr,&in));
 I(vkEnumeratePhysicalDevices) I(vkGetPhysicalDeviceProperties2) I(vkGetPhysicalDeviceMemoryProperties) I(vkCreateDevice) I(vkGetDeviceProcAddr) I(vkGetPhysicalDeviceQueueFamilyProperties)
 const double period=ac>1?atof(av[1])*1e-6:4e-6, secs=ac>2?atof(av[2]):60; const int wr=ac>3?atoi(av[3]):0; V* card[8]; int bus[8],nc=0;
 uint32_t np=8; VkPhysicalDevice pd[8]; vkEnumeratePhysicalDevices(in,&np,pd); for(uint32_t a=0;a<np;a++){ VkPhysicalDevicePCIBusInfoPropertiesEXT bi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT}; VkPhysicalDeviceProperties2 q2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2}; q2.pNext=&bi; vkGetPhysicalDeviceProperties2(pd[a],&q2); if(q2.properties.vendorID!=0x1002) continue;
  uint32_t nq=8; VkQueueFamilyProperties qp[8]; vkGetPhysicalDeviceQueueFamilyProperties(pd[a],&nq,qp); uint32_t qf=0; for(uint32_t i=0;i<nq;i++) if((qp[i].queueFlags&VK_QUEUE_COMPUTE_BIT)&&!(qp[i].queueFlags&VK_QUEUE_GRAPHICS_BIT)) qf=i;
  float pr=1; VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qi.queueFamilyIndex=qf; qi.queueCount=1; qi.pQueuePriorities=&pr; VkPhysicalDeviceCoherentMemoryFeaturesAMD cf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COHERENT_MEMORY_FEATURES_AMD}; cf.deviceCoherentMemory=1; const char* ex[]={"VK_AMD_device_coherent_memory"}; VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; VkPhysicalDeviceVulkanMemoryModelFeatures mm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES}; mm.vulkanMemoryModel=1; cf.pNext=&mm; di.pNext=&cf; di.queueCreateInfoCount=1; di.pQueueCreateInfos=&qi; di.enabledExtensionCount=1; di.ppEnabledExtensionNames=ex; VkDevice dv; OK(vkCreateDevice(pd[a],&di,nullptr,&dv));
  D(vkAllocateMemory) D(vkMapMemory) D(vkCreateBuffer) D(vkBindBufferMemory) D(vkGetBufferMemoryRequirements)
  VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd[a],&mp); int tu=-1; for(int i=0;i<(int)mp.memoryTypeCount;i++){ uint32_t g=mp.memoryTypes[i].propertyFlags; if((g&7)==7&&(g&0xC0)==0xC0&&tu<0) tu=i; }
  VkBufferCreateInfo bc{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bc.size=65536; bc.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; VkBuffer b; OK(vkCreateBuffer(dv,&bc,nullptr,&b)); VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dv,b,&mr); VkMemoryAllocateInfo mi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; mi.allocationSize=mr.size; mi.memoryTypeIndex=tu; VkDeviceMemory m; OK(vkAllocateMemory(dv,&mi,nullptr,&m)); OK(vkBindBufferMemory(dv,b,m,0)); void* p; OK(vkMapMemory(dv,m,0,65536,0,&p)); card[nc]=(V*)p; bus[nc++]=bi.pciBus; }
 SetThreadPriority(GetCurrentThread(),THREAD_PRIORITY_HIGHEST); double t0=now(),next=t0; uint64_t n=0,late=0; double worst=0,sum=0; uint32_t s=0; while(1){ double t=now(); if(t-t0>secs) break; if(t<next){ _mm_pause(); continue; } if(t-next>8e-6) late++; next=t+period; for(int i=0;i<nc;i++){ if(wr){ card[i][n&1023]=(uint32_t)n; } else s+=card[i][0]; } if(wr) _mm_sfence(); double d=now()-t; sum+=d; if(d>worst)worst=d; n++; }
 printf("cards"); for(int i=0;i<nc;i++) printf(" bus %d",bus[i]); printf(": %llu rounds, %.2f us a round, worst %.1f us, late %llu, %u\n",(unsigned long long)n,sum/n*1e6,worst*1e6,(unsigned long long)late,s); ExitProcess(0); }
