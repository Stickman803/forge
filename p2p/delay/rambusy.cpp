#include <windows.h>
#include <emmintrin.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
int main(int ac,char** av){ size_t N=(size_t)1<<30; volatile uint64_t* p=(uint64_t*)VirtualAlloc(nullptr,N,MEM_COMMIT|MEM_RESERVE,PAGE_READWRITE); for(size_t i=0;i<N/8;i+=512)p[i]=i; double s=atof(av[1]); ULONGLONG t=GetTickCount64(); uint64_t x=1,sum=0,n=0; while(GetTickCount64()-t<s*1000) for(int k=0;k<1000;k++){ x=x*6364136223846793005ull+1442695040888963407ull; sum+=p[(x>>20)&(N/8-1)]; n++; } printf("%.1f M random reads a second %llu\n",n/s/1e6,(unsigned long long)(sum&1)); }
