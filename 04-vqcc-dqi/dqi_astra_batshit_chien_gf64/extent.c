// SPDX-License-Identifier: Apache-2.0
// File-backed virtual memory for large allocations on a memory-limited system.
// Uses jemalloc's public arena.0.extent_hooks interface. No circuit, Python,
// Kickmix or verifier symbols, data, or functions are accessed by this code.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <stdio.h>
#include <limits.h>
#include <sys/statvfs.h>
// jemalloc 5.3 public declarations; no internal ABI.
typedef struct extent_hooks_s extent_hooks_t;
struct extent_hooks_s {
    void *(*alloc)(extent_hooks_t*,void*,size_t,size_t,bool*,bool*,unsigned);
    bool (*dalloc)(extent_hooks_t*,void*,size_t,bool,unsigned);
    void (*destroy)(extent_hooks_t*,void*,size_t,bool,unsigned);
    bool (*commit)(extent_hooks_t*,void*,size_t,size_t,size_t,unsigned);
    bool (*decommit)(extent_hooks_t*,void*,size_t,size_t,size_t,unsigned);
    bool (*purge_lazy)(extent_hooks_t*,void*,size_t,size_t,size_t,unsigned);
    bool (*purge_forced)(extent_hooks_t*,void*,size_t,size_t,size_t,unsigned);
    bool (*split)(extent_hooks_t*,void*,size_t,size_t,size_t,bool,unsigned);
    bool (*merge)(extent_hooks_t*,void*,size_t,void*,size_t,bool,unsigned);
};
extern int mallctl(const char*,void*,size_t*,void*,size_t);
static extent_hooks_t *original, hooks;
static char stem[PATH_MAX];
static size_t limit = 1024UL*1024*1024;
static void log_message(const char *text){
    ssize_t n=write(2,text,strlen(text));
    (void)n;
}
static void *file_alloc(extent_hooks_t *h,void *requested,size_t size,size_t align,
                       bool *zero,bool *commit,unsigned arena) {
    (void)h;
    if(size<limit) return original->alloc(original,requested,size,align,zero,commit,arena);
    if(requested || !align || size>SIZE_MAX-align){log_message("cannot place requested extent\n");return NULL;}
    char name[PATH_MAX];
    strcpy(name,stem);
    int fd=mkostemp(name,O_CLOEXEC);
    if(fd<0){log_message("mkostemp failed\n");return NULL;}
    size_t slack=align>4096?align:0;
    struct statvfs space;
    if(fstatvfs(fd,&space)!=0 || space.f_bavail*space.f_frsize<size+slack){
        log_message("temporary volume capacity check failed\n");close(fd);unlink(name);return NULL;}
    if(ftruncate(fd,size+slack)!=0){log_message("ftruncate failed\n");close(fd);unlink(name);return NULL;}
    void *base=mmap(NULL,size+slack,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
    if(unlink(name)!=0){log_message("unlink failed\n");if(base!=MAP_FAILED)munmap(base,size+slack);close(fd);return NULL;}
    close(fd);
    if(base==MAP_FAILED){log_message("mmap failed\n");return NULL;}
    uintptr_t raw=(uintptr_t)base,wanted=(raw+align-1)&~(align-1);
    size_t head=wanted-raw;
    if(head>slack){munmap(base,size+slack);return NULL;}
    if(head)munmap(base,head);
    if(head<slack)munmap((void*)(wanted+size),slack-head);
    madvise((void*)wanted,size,MADV_SEQUENTIAL);
    *zero=true;*commit=true;
    const char msg[]="jemalloc allocated a large file-backed extent\n";
    log_message(msg);
    return (void*)wanted;
}
__attribute__((constructor))
static void setup_allocator(void){
    const char *path=getenv("WORKSPACE_PAGING_DIRECTORY");
    if(!path || path[0]!='/' || strlen(path)+32>=sizeof(stem))_exit(91);
    strcpy(stem,path);strcat(stem,"/anonymous-extent-XXXXXX");
    const char *s=getenv("EXTENT_MIN_BYTES");
    if(s)limit=strtoull(s,NULL,10);
    if(limit<16777216)_exit(92);
    size_t n=sizeof(original);
    if(mallctl("arena.0.extent_hooks",&original,&n,NULL,0)!=0)_exit(93);
    hooks=*original;
    hooks.alloc=file_alloc;
    extent_hooks_t *p=&hooks;
    if(mallctl("arena.0.extent_hooks",NULL,NULL,&p,sizeof(p))!=0)_exit(94);
}
