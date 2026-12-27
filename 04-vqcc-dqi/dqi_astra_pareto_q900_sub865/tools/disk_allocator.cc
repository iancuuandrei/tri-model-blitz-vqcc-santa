// SPDX-License-Identifier: Apache-2.0
// Local temporary storage for ordinary large C++ objects under a hard Linux
// cgroup limit. Adapted from the Arena storage helper. No circuit operations,
// input parsing, score or sampler logic. Compile with Zig cc on Windows.
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <pthread.h>
#include <errno.h>
#include <string.h>
namespace {
constexpr size_t threshold=384ULL<<20;
struct Mapping {void *start; size_t length; char name[96];};
Mapping files[24]{};
pthread_mutex_t guard=PTHREAD_MUTEX_INITIALIZER;
unsigned mapped=0;
void before_fork(){
    // A child must not share a writable object made before fork.
    if (__atomic_load_n(&mapped,__ATOMIC_ACQUIRE)) {
        fprintf(stderr,"Unexpected live temporary mapping at fork\n");
        abort();
    }
}
__attribute__((constructor)) void start() {
    if(pthread_atfork(before_fork,nullptr,nullptr))abort();
    fprintf(stderr,"D-drive backing enabled for C++ requests >= %zu bytes\n",threshold);
}
void *large(size_t n) {
    char name[]="tmp/pareto-private-XXXXXX";
    int fd=mkstemp(name);
    if(fd<0) {perror("mkstemp");abort();}
    if(ftruncate(fd,(off_t)n)) {perror("ftruncate");close(fd);unlink(name);abort();}
    struct stat s{};
    if(fstat(fd,&s)||!S_ISREG(s.st_mode)||(size_t)s.st_size!=n) {
        close(fd);unlink(name);fprintf(stderr,"Backing object size mismatch\n");abort();
    }
    void *p=mmap(nullptr,n,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
    if(p==MAP_FAILED) {perror("mmap");close(fd);unlink(name);abort();}
    close(fd);
    madvise(p,n,MADV_SEQUENTIAL);
    pthread_mutex_lock(&guard);
    for(auto &m:files)if(!m.start) {
        m.start=p;m.length=n;strcpy(m.name,name);
        __atomic_add_fetch(&mapped,1,__ATOMIC_RELEASE);
        pthread_mutex_unlock(&guard);
        fprintf(stderr,"Backed %zu bytes at %s\n",n,name);
        return p;
    }
    abort();
}
void *allocate(size_t n) {
    if(n>=threshold)return large(n);
    if(void *p=malloc(n?n:1))return p;
    abort();
}
void release(void *p) {
    if(!p)return;
    if(__atomic_load_n(&mapped,__ATOMIC_ACQUIRE)){
        pthread_mutex_lock(&guard);
        for(auto &m:files)if(m.start==p){
            Mapping old=m;
            m={};
            __atomic_sub_fetch(&mapped,1,__ATOMIC_RELEASE);
            pthread_mutex_unlock(&guard);
            if(munmap(old.start,old.length))abort();
            if(unlink(old.name))perror("unlink");
            fprintf(stderr,"Released %zu bytes from %s\n",old.length,old.name);
            return;
        }
        pthread_mutex_unlock(&guard);
    }
    free(p);
}
}
void *operator new(size_t n){return allocate(n);}
void *operator new[](size_t n){return allocate(n);}
void operator delete(void *p)noexcept{release(p);}
void operator delete[](void *p)noexcept{release(p);}
void operator delete(void *p,size_t)noexcept{release(p);}
void operator delete[](void *p,size_t)noexcept{release(p);}

