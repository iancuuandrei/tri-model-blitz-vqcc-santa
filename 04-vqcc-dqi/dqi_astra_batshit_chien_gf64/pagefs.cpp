// SPDX-License-Identifier: Apache-2.0
// A single-thread, disposable, lossless compressed memory backing store.
// Every allocation owns a fresh file. There is no input specific to any application.
#define FUSE_USE_VERSION 35
#include <fuse.h>
#include <algorithm>
#include <cassert>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <unordered_map>
#include <string>
#include <vector>
#include <unistd.h>
#include <malloc.h>
extern "C" size_t ZSTD_compress(void*,size_t,const void*,size_t,int);
extern "C" size_t ZSTD_decompress(void*,size_t,const void*,size_t);
extern "C" unsigned ZSTD_isError(size_t);
using namespace std;
constexpr size_t CHUNK=65536;
constexpr uint64_t CAP=24ull<<30;
uint64_t resident=0,peak=0,written=0,readbytes=0;
struct Store {
    uint64_t length=0;
    unordered_map<uint64_t,vector<char>> pages;
    ~Store(){for(const auto &pair:pages)resident-=pair.second.size();}
};
static unordered_map<string,Store*> names;
static void *begin_fs(fuse_conn_info *connection,fuse_config *cfg){
    cfg->hard_remove=1;cfg->nullpath_ok=1;
    cfg->negative_timeout=0;cfg->entry_timeout=0;cfg->attr_timeout=0;
    fprintf(stderr,"compressed memory provider ready\n");
    return nullptr;
}
Store* lookup(const char* path,fuse_file_info* fi){
    if(fi&&fi->fh)return reinterpret_cast<Store*>(fi->fh);
    if(!path)return nullptr;
    auto it=names.find(path);return it==names.end()?nullptr:it->second;
}
static int attr(const char *p,struct stat *st,fuse_file_info* f){
    memset(st,0,sizeof(*st));st->st_uid=getuid();st->st_gid=getgid();st->st_blksize=CHUNK;
    if(p&&!strcmp(p,"/")){st->st_mode=S_IFDIR|0700;st->st_nlink=2;return 0;}
    Store* s=lookup(p,f);if(!s)return -ENOENT;
    st->st_mode=S_IFREG|0600;st->st_nlink=1;st->st_size=s->length;return 0;
}
static int stats(const char*,struct statvfs* st){
    memset(st,0,sizeof(*st));st->f_bsize=st->f_frsize=4096;
    st->f_blocks=st->f_bfree=st->f_bavail=CAP/4096;st->f_namemax=255;
    return 0;
}
static int fresh(const char *p,mode_t mode,fuse_file_info*fi){
    if(!p||strchr(p+1,'/'))return -EINVAL;
    if(names.count(p))return -EEXIST;
    auto *s=new Store; names[p]=s;
    fi->fh=reinterpret_cast<uintptr_t>(s);
    return 0;
}
static int forget(const char*p){return names.erase(p)?0:-ENOENT;}
static int release_file(const char *p,fuse_file_info*fi){
    auto *s=lookup(p,fi);
    if(!s)return -ENOENT;
    if(p)names.erase(p);
    fprintf(stderr,"released %llu bytes, %zu blocks, compressed peak %llu\n",
            (unsigned long long)s->length,s->pages.size(),(unsigned long long)peak);
    delete s;fi->fh=0;malloc_trim(0);
    return 0;
}
static int extend(const char *p,off_t n,fuse_file_info*fi){
    Store* s=lookup(p,fi);if(!s)return -ENOENT;
    if(n<0||uint64_t(n)>CAP||uint64_t(n)<s->length)return -EINVAL;
    s->length=n;return 0;
}
static bool unpack(Store* s,uint64_t idx,char *data){
    auto it=s->pages.find(idx);
    if(it==s->pages.end()){memset(data,0,CHUNK);return true;}
    const auto& buf=it->second;
    return ZSTD_decompress(data,CHUNK,buf.data(),buf.size())==CHUNK;
}
static int rd(const char *p,char *data,size_t size,off_t off,fuse_file_info*fi){
    Store* s=lookup(p,fi);if(!s)return -ENOENT;
    if(off<0)return -EINVAL;
    if(uint64_t(off)>=s->length)return 0;
    size=min<uint64_t>(size,s->length-off);
    char raw[CHUNK];size_t done=0;
    while(done<size){
        uint64_t pos=off+done,i=pos/CHUNK,b=pos%CHUNK,n=min(CHUNK-b,size-done);
        if(!unpack(s,i,raw))return -EIO;
        memcpy(data+done,raw+b,n);done+=n;
    }
    readbytes+=done;return done;
}
static int wr(const char *p,const char* data,size_t size,off_t off,fuse_file_info*fi){
    Store* s=lookup(p,fi);if(!s)return -ENOENT;
    if(off<0||uint64_t(off)>s->length||size>s->length-uint64_t(off))return -EINVAL;
    char raw[CHUNK],compressed[CHUNK+4096];size_t done=0;
    while(done<size){
        uint64_t pos=off+done,i=pos/CHUNK,b=pos%CHUNK,n=min(CHUNK-b,size-done);
        if(n!=CHUNK&&!unpack(s,i,raw))return -EIO;
        memcpy(raw+b,data+done,n);
        size_t z=ZSTD_compress(compressed,sizeof(compressed),raw,CHUNK,1);
        if(ZSTD_isError(z))return -EIO;
        auto& dst=s->pages[i];resident-=dst.size();
        vector<char>(compressed,compressed+z).swap(dst);
        resident+=z;peak=max(peak,resident);done+=n;
    }
    written+=done;
    return done;
}
int main(int argc,char **argv){
    fuse_operations ops{};
    ops.init=begin_fs;ops.getattr=attr;ops.statfs=stats;ops.create=fresh;ops.unlink=forget;
    ops.release=release_file;ops.truncate=extend;ops.read=rd;ops.write=wr;
    umask(0077);
    int rc=fuse_main(argc,argv,&ops,nullptr);
    fprintf(stderr,"store exit %d, reads %llu writes %llu peak compressed %llu\n",rc,
            (unsigned long long)readbytes,(unsigned long long)written,(unsigned long long)peak);
    return rc;
}
