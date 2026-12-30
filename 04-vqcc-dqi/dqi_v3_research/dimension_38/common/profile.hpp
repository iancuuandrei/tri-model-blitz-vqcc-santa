// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "abi.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <stdexcept>
namespace r38 {
using U=uint64_t;
struct Space {
    unsigned v[16]{},pos[16]{}; int dim=0;
    unsigned reduce(unsigned x) const {
        for(int i=0;i<dim;++i)if((x>>pos[i])&1)x^=v[i];
        return x;
    }
    bool put(unsigned x){
        x=reduce(x);if(!x)return false;
        v[dim]=x;pos[dim++]=std::countr_zero(x);return true;
    }
};
// Factor rows in coefficient space F2^k. For flattening z use the
// rank of all inner products of rowspace Z with the Hadamard span X*Y.
struct Profile {
    int r[3]{},d[3]{},z=0,dmax=0,ab=0,area=0;
    Profile(const Term* terms,int n){
        unsigned rows[3][64]{}; Space R[3];
        for(int i=0;i<n;++i)for(int q=0;q<3;++q)
            for(U b=terms[i].m[q];b;b&=b-1)rows[q][std::countr_zero(b)]|=1u<<i;
        for(int q=0;q<3;++q){
            for(auto x:rows[q])if(x)R[q].put(x);
            r[q]=R[q].dim;
        }
        int p=0;for(int q=1;q<3;++q)if(r[q]>r[p])p=q;
        ab=r[(p+1)%3]+r[(p+2)%3];area=r[(p+1)%3]*r[(p+2)%3];
        for(int t=0;t<3;++t){
            int q=(t+p)%3;
            auto&X=R[(q+1)%3];auto&Y=R[(q+2)%3];
            Space h;
            for(int i=0;i<X.dim&&h.dim<n;++i)for(int j=0;j<Y.dim;++j)h.put(X.v[i]&Y.v[j]);
            if(h.dim==n)d[q]=r[q];
            else{
                Space g;for(int j=0;j<r[q];++j){
                    unsigned x=0;
                    for(int i=0;i<h.dim;++i)x|=(std::popcount(R[q].v[j]&h.v[i])&1u)<<i;
                    g.put(x);
                }
                d[q]=g.dim;
            }
            if(d[q]>dmax){dmax=d[q];z=q;}
        }
    }
};
inline bool same(const Term* x,int n,const Term* y,int m) {
    U diff[64][64]{};
    for(int k=0;k<2;++k){
        auto v=k?y:x;
        int r=k?m:n;
        for(int i=0;i<r;++i){
            if(!v[i].m[0]||!v[i].m[1]||!v[i].m[2])return false;
            for(U p=v[i].m[0];p;p&=p-1)
                for(U q=v[i].m[1];q;q&=q-1)diff[std::countr_zero(p)][std::countr_zero(q)]^=v[i].m[2];
        }
    }
    for(auto& row:diff)for(auto v:row)if(v)return false;
    return true;
}
inline uint64_t mix(uint64_t x){
    x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);
}
}
