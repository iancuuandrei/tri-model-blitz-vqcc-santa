#pragma once
#define RTLD_NOW 1
#define RTLD_LOCAL 0
extern "C" __declspec(dllimport) void * __stdcall LoadLibraryA(const char*);
extern "C" __declspec(dllimport) void * __stdcall GetProcAddress(void*, const char*);
static void* dlopen(const char* name,int){return LoadLibraryA(!strcmp(name,"libcuda.so.1")?"nvcuda.dll":name);}
static void* dlsym(void *p,const char* name){return GetProcAddress(p,name);}
static const char* dlerror(){return "Cannot load CUDA library or cached kernel";}
