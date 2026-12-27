// SPDX-License-Identifier: Apache-2.0
// From the raw delta table: find a pure two-sided quotient, and search
// mixed column annihilators. We count active old products eight masks at a
// time. A second elimination, not this bound, decides feasibility.
#include <cstdint>
#include <immintrin.h>
#include <vector>
#include <random>
#include <algorithm>
#include <array>
#include <cassert>
#include <bit>
using namespace std;
using u=uint32_t;using z=uint64_t;
struct TT{
    z a[20]{};
    void reduce(const TT& x){
        for(int i:{0,8})_mm512_storeu_si512(a+i,_mm512_xor_si512(_mm512_loadu_si512(a+i),_mm512_loadu_si512(x.a+i)));
        for(int i=16;i<20;i++)a[i]^=x.a[i];
    }
    int lead()const{
        for(int i=19;i>=0;i--)if(a[i])return i*64+63-__builtin_clzll(a[i]);
        return -1;
    }
    void set(int j){a[j/64]|=z(1)<<(j%64);}
};
extern "C" int quotient47(const z* table,unsigned *idx,z* fan){
    // Mod out 16 low functions and 76 bank functions, keeping only
    // complete banks. The last three cells are independent constraints.
    array<TT,1219> B{};array<z,1219> t{};
    int r=0;
    for(int bit=0;bit<35;bit++){
        TT a;z f=z(1)<<r;
        for(int j=16;j<1216;j++)if(((table[j]^table[j&15]^table[j&~15]^table[0])>>bit)&1)a.set(j);
        int p;
        while((p=a.lead())>=0){
            if(!t[p]){t[p]=f;B[p]=a;idx[r]=bit;fan[r++]=z(1)<<bit;break;}
            f^=t[p];a.reduce(B[p]);
        }
        if(p<0){
            f^=z(1)<<r;
            for(;f;f&=f-1)fan[__builtin_ctzll(f)]^=z(1)<<bit;
        }
    }
    return r;
}
extern "C" int contract47(int n,const u* pairs,const u* weights,u* best,z seed,int count){
    // Screen all 32767 nonzero low contractions. Each previous plane is
    // active when at least one of its two Walsh characters is negative.
    vector<pair<int,int>> rank;
    mt19937 gen(seed);
    const auto one=_mm512_set1_epi32(1);
    auto parity=[&](__m512i v,u m){
        return _mm512_and_si512(_mm512_popcnt_epi32(_mm512_and_si512(v,_mm512_set1_epi32(m))),one);
    };
    for(int v=0;v<32768;v+=16){
        __m512i x=_mm512_add_epi32(_mm512_set1_epi32(v),_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15));
        __m512i score=_mm512_setzero_si512();
        for(int i=0;i<n;i++){
            auto y=parity(x,pairs[2*i]),z=parity(x,pairs[2*i+1]);
            score=_mm512_add_epi32(score,_mm512_or_si512(y,z));
        }
        for(int j=0;j<16;j++)if(weights[j]){
            auto a=parity(x,j?1<<(j-1):32767);
            score=_mm512_add_epi32(score,_mm512_mullo_epi32(a,_mm512_set1_epi32(weights[j])));
        }
        u buf[16];_mm512_storeu_si512(buf,score);
        for(int j=0;j<16;j++)if(v+j)rank.emplace_back((buf[j]<<12)|(gen()&4095),v+j);
    }
    partial_sort(rank.begin(),rank.begin()+count,rank.end(),greater<>());
    for(int i=0;i<count;i++)best[i]=rank[i].second;
    return rank[0].first>>12;
}
