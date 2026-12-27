// SPDX-License-Identifier: Apache-2.0
// Process-local C++ storage policy for the WSL verification host.
// Large C++ allocations use temporary files in TMPDIR instead of anonymous swap.
// Only standard replaceable C++ allocation/deallocation functions are defined.
// No dependency on Python, Kickmix, circuit contents, input data or scoring.
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits.h>
#include <new>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <fcntl.h>
#include <pthread.h>
namespace {
constexpr std::size_t cutoff = 3072ULL*1024*1024;
struct Region { void* data; std::size_t size; char name[PATH_MAX]; };
Region regions[16]{};
pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
std::atomic<unsigned> count{0};
void before_fork(){
    // A mapped allocation needs private state. Refuse an unsupported
    // fork while one is live instead of silently sharing mutable memory.
    if(count.load())std::abort();
}
__attribute__((constructor)) void init(){ if(pthread_atfork(before_fork,nullptr,nullptr))std::abort(); }
void* file_pages(std::size_t n) {
    char name[PATH_MAX];
    const char* dir=std::getenv("TMPDIR");
    if(!dir||*dir!='/'||std::snprintf(name,sizeof(name),"%s/buffer-XXXXXX",dir)>=(int)sizeof(name))throw std::bad_alloc();
    int fd=mkstemp(name);
    if(fd<0){std::perror("mkstemp");throw std::bad_alloc();}
    if(ftruncate(fd,static_cast<off_t>(n))){std::perror("ftruncate");close(fd);unlink(name);throw std::bad_alloc();}
    void* v=mmap(nullptr,n,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
    close(fd);
    if(v==MAP_FAILED){std::perror("mmap");unlink(name);throw std::bad_alloc();}
    madvise(v,n,MADV_SEQUENTIAL);
    pthread_mutex_lock(&lock);
    for(auto& region:regions)if(!region.data){
        region.data=v;region.size=n;std::strcpy(region.name,name);++count;
        pthread_mutex_unlock(&lock);
        std::fprintf(stderr,"mapped %zu bytes for C++ storage\n",n);
        return v;
    }
    pthread_mutex_unlock(&lock);
    munmap(v,n);unlink(name);
    throw std::bad_alloc();
}
}
void* operator new(std::size_t n) {
    if(n>=cutoff)return file_pages(n);
    if(void *p=std::malloc(n?n:1))return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept {
    if(count.load()){
        pthread_mutex_lock(&lock);
        for(auto& region:regions)if(region.data==p && p){
            auto n=region.size;char name[PATH_MAX];std::strcpy(name,region.name);
            region={};--count;
            pthread_mutex_unlock(&lock);
            if(munmap(p,n))std::abort();
            if(unlink(name))std::perror("remove temporary allocation");
            std::fprintf(stderr,"released %zu mapped bytes\n",n);
            return;
        }
        pthread_mutex_unlock(&lock);
    }
    std::free(p);
}
void operator delete(void* p,std::size_t) noexcept {::operator delete(p);}
