// SPDX-License-Identifier: Apache-2.0
// Lossless, process-local compressed storage for large anonymous jemalloc extents.
// This optional backend uses the Linux user-mode paging API on its own newly
// allocated regions. It does not inspect application addresses outside them.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/userfaultfd.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
typedef struct extent_hooks_s H;
struct extent_hooks_s {
 void*(*alloc)(H*,void*,size_t,size_t,bool*,bool*,unsigned);
 bool(*dalloc)(H*,void*,size_t,bool,unsigned);
 void(*destroy)(H*,void*,size_t,bool,unsigned);
 bool(*commit)(H*,void*,size_t,size_t,size_t,unsigned);
 bool(*decommit)(H*,void*,size_t,size_t,size_t,unsigned);
 bool(*purge_lazy)(H*,void*,size_t,size_t,size_t,unsigned);
 bool(*purge_forced)(H*,void*,size_t,size_t,size_t,unsigned);
 bool(*split)(H*,void*,size_t,size_t,size_t,bool,unsigned);
 bool(*merge)(H*,void*,size_t,void*,size_t,bool,unsigned);
};
extern int mallctl(const char*,void*,size_t*,void*,size_t);
extern size_t ZSTD_compress(void*,size_t,const void*,size_t,int);
extern size_t ZSTD_decompress(void*,size_t,const void*,size_t);
extern unsigned ZSTD_isError(size_t);
#define BLOCK (256UL*1024)
#define LIVE 384
#define MAX_ARENAS 32
static H *orig,hooks;
static pid_t creator;
static int fd;
static size_t limit=1024UL*1024*1024;
static uint64_t stored,peak,evicts,fills;
typedef struct {unsigned char *where; size_t len; void *compressed; size_t bytes; uint64_t crc; bool active;} Page;
typedef struct {unsigned char *base; size_t size,count; Page *table;} Region;
static Region reg[MAX_ARENAS];
static Page *ring[LIVE];
static unsigned first;
static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
static _Alignas(4096) unsigned char staging[BLOCK],packing[BLOCK+4096];
#define REQUIRE(cond) do{if(!(cond)){const char msg[]="paging check failed at " #cond "\n";ssize_t n=write(2,msg,sizeof(msg)-1);(void)n;_exit(102);}}while(0)
static void *storage(size_t n){
 void *p=mmap(NULL,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
 REQUIRE(p!=MAP_FAILED);return p;
}
// A data integrity check for each store/load transition. This is not a security primitive.
static uint64_t checksum(const void *p,size_t n){
 uint64_t x=0;
 const uint64_t *a=p;
 for(size_t j=0;j<n/8;j++)x=__builtin_ia32_crc32di(x,a[j]);
 return x;
}
static void protect(Page *p,bool on){
 struct uffdio_writeprotect wp={.range={(uintptr_t)p->where,p->len},.mode=on?UFFDIO_WRITEPROTECT_MODE_WP:0};
 REQUIRE(ioctl(fd,UFFDIO_WRITEPROTECT,&wp)==0);
}
static void cool(Page *p){
 REQUIRE(p->active&&!p->compressed);
 protect(p,true);
 size_t n=ZSTD_compress(packing,sizeof(packing),p->where,p->len,1);
 REQUIRE(n&&!ZSTD_isError(n));
 p->crc=checksum(p->where,p->len);
 p->bytes=n;p->compressed=storage(n);memcpy(p->compressed,packing,n);
 stored+=n;if(stored>peak)peak=stored;
 REQUIRE(madvise(p->where,p->len,MADV_DONTNEED)==0);
 protect(p,false);
 p->active=false;++evicts;
}
static void fault(Page *p){
 if(p->active){protect(p,false);return;}
 if(ring[first])cool(ring[first]);
 ring[first]=p;first=(first+1)%LIVE;
 if(p->compressed){
    size_t n=ZSTD_decompress(staging,BLOCK,p->compressed,p->bytes);
    REQUIRE(n==p->len&&checksum(staging,n)==p->crc);
    REQUIRE(munmap(p->compressed,p->bytes)==0);
    stored-=p->bytes;p->compressed=NULL;p->bytes=0;
 }else memset(staging,0,p->len);
 struct uffdio_copy op={.src=(uintptr_t)staging,.dst=(uintptr_t)p->where,.len=p->len};
 REQUIRE(ioctl(fd,UFFDIO_COPY,&op)==0&&op.copy==(long)p->len);
 p->active=true;++fills;
}
static void *service(void *unused){
 (void)unused;
 for(;;){
    struct uffd_msg msg;
    ssize_t n=read(fd,&msg,sizeof(msg));
    if(n<0&&errno==EINTR)continue;
    REQUIRE(n==sizeof(msg)&&msg.event==UFFD_EVENT_PAGEFAULT);
    uintptr_t addr=msg.arg.pagefault.address;
    pthread_mutex_lock(&lock);
    for(int i=0;i<MAX_ARENAS;i++){
        Region *r=&reg[i];
        if(!r->base||addr-(uintptr_t)r->base>=r->size)continue;
        size_t k=(addr-(uintptr_t)r->base)/BLOCK;
        REQUIRE(k<r->count);
        fault(&r->table[k]);
        break;
    }
    pthread_mutex_unlock(&lock);
 }
 return NULL;
}
static void* allocate(H *h,void *requested,size_t n,size_t align,bool *zero,bool *commit,unsigned a){
 (void)h;
 if(n<limit||getpid()!=creator)return orig->alloc(orig,requested,n,align,zero,commit,a);
 if(requested||!align||n>SIZE_MAX-align)return NULL;
 void *b=storage(n+align);
 uintptr_t base=(uintptr_t)b,aligned=(base+align-1)&~(align-1);
 if(base<aligned)REQUIRE(munmap(b,aligned-base)==0);
 if(aligned<base+align)REQUIRE(munmap((void*)(aligned+n),base+align-aligned)==0);
 REQUIRE(madvise((void*)aligned,n,MADV_NOHUGEPAGE)==0);
 pthread_mutex_lock(&lock);
 int i=0;while(i<MAX_ARENAS&&reg[i].base)i++;
 REQUIRE(i<MAX_ARENAS);
 Region *r=&reg[i];r->base=(unsigned char*)aligned;r->size=n;
 r->count=(n+BLOCK-1)/BLOCK;r->table=storage(r->count*sizeof(Page));
 for(size_t j=0;j<r->count;j++){
    r->table[j].where=r->base+j*BLOCK;
    r->table[j].len=(n-j*BLOCK>BLOCK?BLOCK:n-j*BLOCK);
 }
 struct uffdio_register u={.range={aligned,n},.mode=UFFDIO_REGISTER_MODE_MISSING|UFFDIO_REGISTER_MODE_WP};
 REQUIRE(ioctl(fd,UFFDIO_REGISTER,&u)==0);
 pthread_mutex_unlock(&lock);
 *commit=true;*zero=true;
 return (void*)aligned;
}
static bool retire(void *address,size_t n){
 if(n<limit||getpid()!=creator)return false;
 pthread_mutex_lock(&lock);
 for(int i=0;i<MAX_ARENAS;i++){
    Region *r=&reg[i];
    if(r->base!=address)continue;
    REQUIRE(n==r->size);
    struct uffdio_range range={(uintptr_t)address,n};
    REQUIRE(ioctl(fd,UFFDIO_UNREGISTER,&range)==0);
    for(int k=0;k<LIVE;k++){
        if(ring[k]&&(uintptr_t)ring[k]->where-(uintptr_t)address<n)ring[k]=NULL;
    }
    for(size_t j=0;j<r->count;j++)if(r->table[j].compressed){
        Page *p=&r->table[j];stored-=p->bytes;
        REQUIRE(munmap(p->compressed,p->bytes)==0);
    }
    REQUIRE(munmap(r->table,r->count*sizeof(Page))==0);
    REQUIRE(munmap(r->base,n)==0);
    memset(r,0,sizeof(*r));
    pthread_mutex_unlock(&lock);
    return true;
 }
 pthread_mutex_unlock(&lock);return false;
}
static bool release(H*h,void *address,size_t n,bool c,unsigned a){
 (void)h;if(retire(address,n))return false;
 return orig->dalloc(orig,address,n,c,a);
}
static void destroy(H*h,void *address,size_t n,bool c,unsigned a){
 (void)h;if(!retire(address,n))orig->destroy(orig,address,n,c,a);
}
static bool split(H*h,void *p,size_t n,size_t left,size_t right,bool c,unsigned a){
 (void)h;return n>=limit||!orig->split||orig->split(orig,p,n,left,right,c,a);
}
static bool merge(H*h,void *p,size_t n,void *q,size_t m,bool c,unsigned a){
 (void)h;return n+m>=limit||!orig->merge||orig->merge(orig,p,n,q,m,c,a);
}
__attribute__((constructor))
static void start(void){
 creator=getpid();
 const char *s=getenv("EXTENT_MIN_BYTES");
 if(s)limit=strtoull(s,NULL,10);
 REQUIRE(limit>=16777216);
 fd=syscall(SYS_userfaultfd,UFFD_USER_MODE_ONLY|O_CLOEXEC);
 REQUIRE(fd>=0);
 struct uffdio_api api={.api=UFFD_API,.features=UFFD_FEATURE_PAGEFAULT_FLAG_WP};
 REQUIRE(ioctl(fd,UFFDIO_API,&api)==0);
 pthread_t helper;
 REQUIRE(pthread_create(&helper,NULL,service,NULL)==0);
 pthread_detach(helper);
 size_t size=sizeof(orig);
 REQUIRE(mallctl("arena.0.extent_hooks",&orig,&size,NULL,0)==0);
 hooks=*orig;hooks.alloc=allocate;hooks.dalloc=release;hooks.destroy=destroy;
 hooks.split=split;hooks.merge=merge;
 H *p=&hooks;
 REQUIRE(mallctl("arena.0.extent_hooks",NULL,NULL,&p,sizeof(p))==0);
}
__attribute__((destructor))
static void stop_report(void){
 if(getpid()==creator)fprintf(stderr,"memory-only compressed extents: %llu fills, %llu evictions, %llu bytes compressed peak\n",
      (unsigned long long)fills,(unsigned long long)evicts,(unsigned long long)peak);
}
