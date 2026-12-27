// SPDX-License-Identifier: Apache-2.0
// Storage policy for a private verification process. No verifier symbols,
// conditional logic about circuit values or persistent data are used.
// C++ allocations >= 3 GiB use a file with link count zero on local ext4.
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <linux/magic.h>
#include <fcntl.h>
#include <pthread.h>
namespace {
constexpr std::size_t cutoff = 3ULL<<30;
struct Region { void* data; std::size_t bytes; };
Region regions[8]{};
pthread_mutex_t guard=PTHREAD_MUTEX_INITIALIZER;
std::atomic<unsigned> live{0};
void before_fork(){
    // An opened shared buffer must never cross a process boundary.
    if(live.load())std::abort();
}
__attribute__((constructor)) void init(){ if(pthread_atfork(before_fork,nullptr,nullptr))std::abort(); }
void* allocate(std::size_t n) {
    // O_EXCL with O_TMPFILE prevents even a subsequent linkat.
    int fd=open("/var/tmp",O_TMPFILE|O_EXCL|O_RDWR|O_CLOEXEC,0600);
    if(fd<0){std::perror("O_TMPFILE");throw std::bad_alloc();}
    struct stat s{};
    struct statfs fs{};
    if(fstat(fd,&s)||s.st_nlink!=0||fstatfs(fd,&fs)||fs.f_type!=EXT4_SUPER_MAGIC||
       ftruncate(fd,static_cast<off_t>(n))){
        std::fprintf(stderr,"need a zero-link temporary object on local ext4\n");
        close(fd);throw std::bad_alloc();
    }
    void* v=mmap(nullptr,n,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
    close(fd);
    if(v==MAP_FAILED){std::perror("mmap");throw std::bad_alloc();}
    madvise(v,n,MADV_SEQUENTIAL);
    pthread_mutex_lock(&guard);
    for(auto& region:regions)if(!region.data){
        region={v,n};++live;pthread_mutex_unlock(&guard);
        std::fprintf(stderr,"anonymous ext4 buffer %zu bytes, nlink=%lu, fd closed\n",n,(unsigned long)s.st_nlink);
        return v;
    }
    pthread_mutex_unlock(&guard);
    munmap(v,n);
    throw std::bad_alloc();
}
}
void* operator new(std::size_t n) {
    if(n>=cutoff)return allocate(n);
    if(void *p=std::malloc(n?n:1))return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept {
    if(live.load()&&p){
        pthread_mutex_lock(&guard);
        for(auto& region:regions)if(region.data==p){
            auto n=region.bytes;region={};--live;pthread_mutex_unlock(&guard);
            if(munmap(p,n))std::abort();
            std::fprintf(stderr,"released anonymous ext4 buffer %zu bytes\n",n);
            return;
        }
        pthread_mutex_unlock(&guard);
    }
    std::free(p);
}
void operator delete(void* p,std::size_t) noexcept {::operator delete(p);}
