// SPDX-License-Identifier: Apache-2.0
// Process-local backing store for oversized C++ arrays in a memory-limited job.
// Only the standard replaceable C++ allocation functions are provided.
// No dependency on Python, the application or its file formats.
#include <cstddef>
#include <cstdlib>
#include <cstdio>
#include <new>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <pthread.h>
#include <atomic>
namespace {
constexpr std::size_t cutoff = 512ULL << 20;
struct Region { void* start; std::size_t bytes; };
Region blocks[128]{};
pthread_mutex_t guard = PTHREAD_MUTEX_INITIALIZER;
std::atomic<int> live{0};

void* allocate(std::size_t n) {
    if (n < cutoff) {
        if (void *p=std::malloc(n ? n : 1)) return p;
        throw std::bad_alloc();
    }
    // A private, unnamed regular file is discarded at the last unmap.
    const char *base=std::getenv("TMPDIR");
    if(!base) throw std::bad_alloc();
    char path[4096];
    int len=std::snprintf(path,sizeof(path),"%s/kfpages.XXXXXX",base);
    if(len<0 || size_t(len)>=sizeof(path)) throw std::bad_alloc();
    int fd=mkstemp(path);
    if (fd<0) { std::perror("creating temporary backing file"); throw std::bad_alloc(); }
    if (ftruncate(fd,static_cast<off_t>(n))) {
        std::perror("sizing temporary backing file"); close(fd); unlink(path); throw std::bad_alloc();
    }
    void* p=mmap(nullptr,n,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
    close(fd);
    if(unlink(path)!=0){
        if(p!=MAP_FAILED)munmap(p,n);
        std::perror("unlinking temporary backing file");throw std::bad_alloc();
    }
    if(p==MAP_FAILED)throw std::bad_alloc();
    madvise(p,n,MADV_SEQUENTIAL);
    pthread_mutex_lock(&guard);
    for(auto& rec:blocks)if(!rec.start){
        rec={p,n};++live;pthread_mutex_unlock(&guard);
        dprintf(2,"[file-backed new] %zu bytes\n",n);
        return p;
    }
    pthread_mutex_unlock(&guard);
    munmap(p,n);throw std::bad_alloc();
}

void release(void* p) noexcept {
    if (!p) return;
    if (live.load()) {
        pthread_mutex_lock(&guard);
        for(auto& rec:blocks)if(rec.start==p){
            std::size_t n=rec.bytes; rec={}; --live;
            pthread_mutex_unlock(&guard); munmap(p,n);
            return;
        }
        pthread_mutex_unlock(&guard);
    }
    std::free(p);
}
}
void* operator new(std::size_t n){ return allocate(n); }
void* operator new[](std::size_t n){ return allocate(n); }
void operator delete(void* p) noexcept {release(p);}
void operator delete[](void* p) noexcept {release(p);}
void operator delete(void* p,std::size_t) noexcept {release(p);}
void operator delete[](void* p,std::size_t) noexcept {release(p);}
