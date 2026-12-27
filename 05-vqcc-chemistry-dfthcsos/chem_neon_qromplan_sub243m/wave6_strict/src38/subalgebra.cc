// SPDX-License-Identifier: Apache-2.0
// Vectorize 32 independent groups of bank addresses. Choose the top
// component of each factor. The remaining AND term lives in the algebra
// of functions of those 32 labels, hence is free modulo the cache.
#include "inherited/cuts.cc"
#include <numeric>
#include <cassert>
#include <cstring>
struct Elt {
    Vec base[153]{};
    u64 tags[153]{};
    bool push(Vec a,u64 &v) {
        while(a.a|a.b|a.c){
            int k=a.low();
            if(base[k].low()<0){base[k]=a;tags[k]=v;return true;}
            a=a^base[k];v^=tags[k];
        }
        return false;
    }
    void add(Vec x){u64 v=0;push(x,v);}
    bool contains(Vec x)const{
        for(int p;(p=x.low())>=0;){
            if(base[p].low()<0)return false;
            x=x^base[p];
        }
        return true;
    }
};
static Vec mult(u64 x,Vec *v){
    Vec r{};for(;x;x&=x-1)r=r^v[__builtin_ctzll(x)];
    return r;
}
static Vec lo(u64 x){return {x^(x<<32),x^(x<<32),x&((1u<<25)-1)};}
static bool cutStep(const Elt&whole,const Elt&done,Vec *out,int n,std::mt19937_64 &rng,int budget,Vec&x,Vec&y,int& probes){
    auto test=[&](u64 p,u64 q){
        Vec a=mult(p,out),b=mult(q,out);
        probes++;
        Elt R=whole;
        u64 ker[64];int nk=0;
        for(int j=0;j<32;j++){
            Vec h=lo(1ull<<j);
            u64 v=1ull<<j;
            if(!R.push(h&b,v))ker[nk++]=v;
            v=1ull<<(32+j);
            if(!R.push(h&a,v))ker[nk++]=v;
        }
        u64 z=0;
        if(R.push(a&b,z))return false;
        u64 m=rng();for(int j=0;j<nk;j++)if(m>>j&1)z^=ker[j];
        for(int j=-1;j<nk;j++){
            u64 r=j==-1?z:z^ker[j];
            x=a^lo(r&0xffffffffull);
            y=b^lo(r>>32);
            if(!done.contains(x&y))return true;
        }
        return false;
    };
    if(n<=6){
        std::vector<std::pair<int,int>> choices;
        for(int i=1;i<(1<<n);i++)for(int j=i+1;j<(1<<n);j++)if((i^j)>j)choices.emplace_back(i,j);
        std::shuffle(choices.begin(),choices.end(),rng);
        for(auto [i,j]:choices)if(test(i,j))return true;
    }else{
        u64 mask=(1ull<<n)-1;
        for(int t=0;t<budget;t++){
            u64 p=rng()&mask,q=rng()&mask;
            if(t%6==0)p=1ull<<(rng()%2);
            if(p&&q&&p!=q&&test(p,q))return true;
        }
    }
    return false;
}
extern "C" int buildPrefix(Vec*H,Vec*Z,int nPairs,int goal,int seed,int ntrials,int budget,Vec*ev,int*order,int*hist,int*counts){
    std::mt19937_64 rng(seed);
    int ix[128];std::iota(ix,ix+nPairs,0);
    Elt core;
    for(int i=0;i<35;i++)core.add(H[i]);
    for(int i=0;i<ntrials;i++){
        std::shuffle(ix,ix+nPairs,rng);
        Elt whole=core,done=core;
        Vec outer[64];std::copy(H+6,H+9,outer);
        for(int j=0;j<goal;j++){
            whole.add(Z[2*ix[j]]);
            whole.add(Z[2*ix[j]+1]);
        }
        int j=0;
        for(;j<goal*2;j++){
            Vec a{},b{};
            if(!cutStep(whole,done,outer,j+3,rng,budget,a,b,counts[j]))break;
            Vec v=a&b;assert(whole.contains(v));
            done.add(v);outer[j+3]=v;
            ev[2*j]=a;ev[2*j+1]=b;
        }
        hist[j]++;
        if(j==goal*2){
            std::copy(ix,ix+nPairs,order);
            return i+1;
        }
    }
    return 0;
}
