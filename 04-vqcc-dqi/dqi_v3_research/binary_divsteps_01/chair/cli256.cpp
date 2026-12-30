// R36b/c. Limit paging to large buffers for the official CLI, with small per-batch arrays resident.
// SPDX-License-Identifier: Apache-2.0
// WSL/glibc only. Back large aligned buffers with unnamed, automatically
// discarded files. CLI76 leaves aligned allocations in the platform allocator.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <malloc.h>
#include <pthread.h>
extern "C" void* __libc_memalign(std::size_t,std::size_t);
extern "C" void* __libc_malloc(std::size_t);
extern "C" void __libc_free(void*);
extern "C" void* __libc_realloc(void*,std::size_t);
namespace {
struct Rec { void *p; size_t n; };
Rec entries[256]{};
pthread_mutex_t guard=PTHREAD_MUTEX_INITIALIZER;
size_t lookup(void* p,bool release) {
    if (!p || (reinterpret_cast<uintptr_t>(p)&4095)) return 0;
    pthread_mutex_lock(&guard);
    size_t n=0;
    for (auto& r:entries) if (r.p==p) { n=r.n; if (release) r={}; break; }
    pthread_mutex_unlock(&guard);
    return n;
}
void* file_block(size_t n) {
    // R36. Only use the designated TMPDIR inside the research subtree.
    const char* dir=std::getenv("TMPDIR");
    if (!dir || !*dir) std::abort();
    char file[4096]={};
    int fd=open(dir,O_TMPFILE|O_RDWR|O_CLOEXEC,0600);
    if(fd<0) {
        int k=std::snprintf(file,sizeof file,"%s/region36.XXXXXX",dir);
        if(k<=0 || k>=int(sizeof file)) std::abort();
        fd=mkostemp(file,O_CLOEXEC);
    }
    if(fd<0) return nullptr;
    if(ftruncate(fd,n)) { close(fd); if(file[0]) unlink(file); return nullptr; }
    void* p=mmap(nullptr,n,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
    close(fd);
    if(file[0] && unlink(file))std::abort();
    if(p==MAP_FAILED) return nullptr;
    madvise(p,n,MADV_SEQUENTIAL);
    pthread_mutex_lock(&guard);
    for(auto& r:entries) if(!r.p) {
        r={p,n};
        pthread_mutex_unlock(&guard);
        return p;
    }
    pthread_mutex_unlock(&guard);
    munmap(p,n); errno=ENOMEM;return nullptr;
}
}
#ifndef CLI76
extern "C" void* aligned_alloc(size_t a,size_t n) noexcept {
    return n>=(4ULL<<20) && a && a<=4096 && (a&(a-1))==0 ? file_block(n) : __libc_memalign(a,n);
}
#endif
extern "C" void free(void* p) noexcept {
    if(auto n=lookup(p,true)) { int save=errno; munmap(p,n); errno=save; }
    else __libc_free(p);
}
#ifdef MAP_HEAP76
extern "C" void* malloc(size_t n) noexcept {
    return n>=(256ULL<<20) ? file_block(n) : __libc_malloc(n);
}
#endif
extern "C" void* realloc(void* p,size_t n) noexcept {
    auto was=lookup(p,false);
#ifdef MAP_HEAP76
    bool grows=n>=(256ULL<<20);
#else
    bool grows=false;
#endif
    if(!was && !grows)return __libc_realloc(p,n);
    if(!n){free(p);return nullptr;}
    void* q=malloc(n);
    if(!q)return nullptr;
    if(p){if(!was)was=malloc_usable_size(p);memcpy(q,p,was<n?was:n);free(p);}
    return q;
}
