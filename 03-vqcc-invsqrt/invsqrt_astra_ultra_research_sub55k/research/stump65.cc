// SPDX-License-Identifier: Apache-2.0
// Recover the affine leaf, then a quadratic on the other cofactor.
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <cstdlib>
#include <algorithm>
#include <random>
#include <cassert>
#include <windows.h>
#include <psapi.h>
using U=uint64_t;
struct C{
 U x,y,z;
 C operator&(C q)const{return {x&q.x,y&q.y,z&q.z};}
 C operator^(C q)const{return {x^q.x,y^q.y,z^q.z};}
 C& operator^=(C q){return *this=*this^q;}
 int n()const{return __builtin_popcountll(x)+__builtin_popcountll(y)+__builtin_popcountll(z);}
 int low()const{return x?__builtin_ctzll(x):y?64+__builtin_ctzll(y):z?128+__builtin_ctzll(z):192;}
};
using uint=unsigned;
C X[31];const C T={(1ull<<63)-1,0,0};
C at(uint w){C t={};for(;w;w&=w-1)t^=X[__builtin_ctz(w)];return t;}
struct Basis{
 C coef[192];U tag[192];uint epoch[192]={},gen=1;
 bool add(C c,U k,U&r,bool extend=true){
    for(int p=c.low();p<192;p=c.low()){
       if(epoch[p]!=gen){
          if(extend){epoch[p]=gen;coef[p]=c;tag[p]=k;}
          return false;
       }
       c^=coef[p];k^=tag[p];
    }
    r=k;return true;
 }
};
std::mt19937 rng;
long long splits=0,steps=0,tries=0;
int best=999;
bool rankone(C w,C D,uint z,uint f){
    int h=w.n();
    if(h>best+3||h>83)return false;
    Basis L;
    C A[31];
    U target=0;
    for(int i=0;i<31;i++)A[i]=X[i]&w;
    int count=1<<std::clamp(h-56,7,18);
    for(int j=0;j<count;j++){
        L.gen++;steps++;
        uint a=rng()&0x7ffffffe;
        C y=at(a);
        for(int i=0;i<31;i++)L.add(A[i],1ull<<i,target);
        for(int i=1;i<31;i++)L.add(A[i]&y,1ull<<(i+31),target);
        if(L.add(D,0,target,false)){
            uint u=target&0x7fffffff,v=target>>31;
            uint h1=a>>1,h2=v>>1,h3=f>>1;
            if(!h1||!h2||!h3||!(h1^h2)||!(h2^h3)||!(h1^h3)||!(h1^h2^h3))continue;
            assert(!(T^at(z)^(at(f)&(at(u)^(at(a)&at(v))))).n());
            printf("answer %u %u %u %u %u\n",z,f,u,a,v);fflush(stdout);return true;
        }
    }
    return false;
}
bool score(C error,uint offset){
    ++tries;
    Basis B;int d=0;uint ker[31];
    U m;
    for(int i=0;i<31;i++)if(B.add(X[i]&error,1ull<<i,m))ker[d++]=m;
    if(!d)return false;
    int n=1<<std::min(d,13);
    uint param=1;C U0=X[0];
    for(int j=1;j<n;j++){
        uint k=ker[__builtin_ctz(j)];param^=k;U0^=at(k);
        splits++;
        int w=U0.n();
        if(w<best)best=w;
        if(w<=76&&rankone(U0,error,offset,param))return true;
    }
    return false;
}
bool scan(int n,int width){
    C cur=T;
    for(uint i=1;i<(1u<<width);i++){
        cur^=X[__builtin_ctz(i)+1];
        int w=cur.n();
        if(w<=31||n-w<=31){
            uint z=(i^(i>>1))<<1;
            if(w>31)z^=1;
            if(score(w<=31?cur:cur^X[0],z))return true;
        }
    }
    return false;
}
int main(int argc,char**argv){
   assert(argc==4);
   auto f=fopen(argv[1],"rb");assert(f);rng.seed(715422);
   int limit=atoi(argv[2]);int m=0,cap=atoi(argv[3]);long long s=0;
   while(m<limit && fread(X,sizeof(X),1,f)==1){
      int n=X[0].n();best=999;
      if(scan(n,cap)){printf("row %d\n",m);break;}
      printf("tried %d n %d best %d gap trials %lld support trials %lld rank steps %lld seconds %.3f\n",m,n,best,tries,splits,steps,clock()/double(CLOCKS_PER_SEC));fflush(stdout);
      m++;
   }
   fclose(f);PROCESS_MEMORY_COUNTERS pp{};GetProcessMemoryInfo(GetCurrentProcess(),&pp,sizeof(pp));
   printf("peak %llu seconds %.4f\n",(unsigned long long)pp.PeakWorkingSetSize,clock()/double(CLOCKS_PER_SEC));
}
