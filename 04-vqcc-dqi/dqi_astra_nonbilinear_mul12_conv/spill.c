// SPDX-License-Identifier: Apache-2.0
// Local allocator policy for a memory-capped Linux process. No circuit or verifier APIs.
// jemalloc 5 public extent_hooks ABI, using the system allocator for small objects.
// Large extents live in zero-filled O_TMPFILE pages in the D:-resident WSL disk.
#define _GNU_SOURCE
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdatomic.h>
#include <sys/mman.h>
#include <unistd.h>
#include <errno.h>
#include <fcntl.h>
typedef struct hooks_s hooks_t;
struct hooks_s {
    void *(*alloc)(hooks_t*,void*,size_t,size_t,bool*,bool*,unsigned);
    bool (*dalloc)(hooks_t*,void*,size_t,bool,unsigned);
    void (*destroy)(hooks_t*,void*,size_t,bool,unsigned);
    bool (*commit)(hooks_t*,void*,size_t,size_t,size_t,unsigned);
    bool (*decommit)(hooks_t*,void*,size_t,size_t,size_t,unsigned);
    bool (*purge_lazy)(hooks_t*,void*,size_t,size_t,size_t,unsigned);
    bool (*purge_forced)(hooks_t*,void*,size_t,size_t,size_t,unsigned);
    bool (*split)(hooks_t*,void*,size_t,size_t,size_t,bool,unsigned);
    bool (*merge)(hooks_t*,void*,size_t,void*,size_t,bool,unsigned);
};
extern int mallctl(const char*,void*,size_t*,void*,size_t);
static hooks_t *original, policy;
static char path[2048];
static _Atomic size_t total_filed;
static _Atomic size_t total_heap;
static void *back(hooks_t *self,void *want,size_t n,size_t align,bool *zero,bool *commit,unsigned arena){
    (void)self;
    // Leave early data and all small-object traffic in the ordinary heap.
    if(n<(32ULL<<20) || atomic_fetch_add(&total_heap,n)<(600ULL<<20)){
        return original->alloc(original,want,n,align,zero,commit,arena);
    }
    if(want || n > (8ULL<<30) || align > (1ULL<<30))return NULL;
    if(align<4096)align=4096;
    size_t sz=n+align;
    int fd=open(path,O_TMPFILE|O_RDWR|O_CLOEXEC,0600);
    if(fd<0)return NULL;
    // Reserve an aligned region, then replace only our own reserved pages.
    void *base=mmap(NULL,sz,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    if(base==MAP_FAILED || ftruncate(fd,n)!=0){
        if(base!=MAP_FAILED)munmap(base,sz);
        close(fd);return NULL;
    }
    uintptr_t x=(uintptr_t)base,p=(x+align-1)&~(align-1);
    void *r=mmap((void*)p,n,PROT_READ|PROT_WRITE,MAP_SHARED|MAP_FIXED,fd,0);
    close(fd);
    if(r==MAP_FAILED){munmap(base,sz);return NULL;}
    if(p>x)munmap((void*)x,p-x);
    if(x+sz>p+n)munmap((void*)(p+n),x+sz-p-n);
    *commit=true;*zero=true;
    atomic_fetch_add(&total_filed,n);
    return r;
}
static bool release(hooks_t *h,void *a,size_t n,bool c,unsigned i){
    (void)h;(void)c;(void)i;
    return munmap(a,n)!=0;
}
static void destroy(hooks_t *h,void *a,size_t n,bool c,unsigned i){ (void)release(h,a,n,c,i); }
__attribute__((constructor)) static void start(void){
    if(!getenv("DQI_EXTENTS"))return;
    if(snprintf(path,sizeof path,"%s",getenv("DQI_EXTENTS"))>=(int)sizeof path)abort();
    size_t n=sizeof original;
    if(mallctl("arena.0.extent_hooks",&original,&n,NULL,0))abort();
    policy=*original;policy.alloc=back;policy.dalloc=release;policy.destroy=destroy;
    // Never purge by MADV_DONTNEED on shared files. Explicitly unmap freed space.
    policy.decommit=NULL;policy.purge_lazy=NULL;policy.purge_forced=NULL;
    policy.split=NULL;policy.merge=NULL;
    hooks_t *p=&policy;
    if(mallctl("arena.0.extent_hooks",NULL,NULL,&p,sizeof p))abort();
    fprintf(stderr,"jemalloc extent policy active\n");
}
__attribute__((destructor)) static void finish(void){
    if(original)fprintf(stderr,"jemalloc file-backed allocation bytes (cumulative) %zu\n",atomic_load(&total_filed));
}
