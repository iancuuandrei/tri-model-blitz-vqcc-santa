// SPDX-License-Identifier: Apache-2.0
// Exact rank objective for one-way transitions of a common-control omitted layer.
// A row is an operand, with its requested coefficient in the last d coordinates.
#include <cstdint>
#include <algorithm>
#include <array>
#include <numeric>
#include <random>
#include <vector>
using u64=uint64_t;
struct Form {
    u64 l,h;
    int rhs;
};
struct Echelon {
    Form p[128]{};
    bool add(Form v) {
        while(v.l || v.h) {
            int k=v.l?__builtin_ctzll(v.l):64+__builtin_ctzll(v.h);
            const auto &b=p[k];
            if(!(b.l|b.h)){p[k]=v;return true;}
            v.l^=b.l;v.h^=b.h;v.rhs^=b.rhs;
        }
        return !v.rhs;
    }
    void solve(int *dst)const{
        for(int i=127;i>=0;i--){
            auto x=p[i];
            int y=x.rhs;
            for(u64 w=x.l;w;w&=w-1)y^=dst[__builtin_ctzll(w)];
            for(u64 w=x.h;w;w&=w-1)y^=dst[64+__builtin_ctzll(w)];
            dst[i]=y;
        }
    }
};
static int dim(const int*x,const int*y,int d){
    int B[12]{},r=0;
    for(int i=0;i<128;i++){
        int v=x[i]^y[i];
        while(v){
            int k=__builtin_ctz(v);
            if(!B[k]){B[k]=v;r++;break;}
            v^=B[k];
        }
        if(r==d)break;
    }
    return r;
}
extern "C" int search(int n,int d,int nreq,int trials,int seed,const u64*raw,int*out,int*stats){
    std::mt19937_64 rng(seed);
    auto row=[&](int i){return Form{raw[3*i],raw[3*i+1],int(raw[3*i+2])};};
    Echelon initial;
    for(int i=0;i<nreq;i++)initial.add(row(2*n+i));
    int best=10000;
    std::vector<int> ids(n);
    std::iota(ids.begin(),ids.end(),0);
    for(int t=0;t<trials;t++){
        std::shuffle(ids.begin(),ids.end(),rng);
        int cost=0,pre[128]{},cur[128]{},order[256]{},batches=0;
        Echelon e=initial;
        for(int i=0;i<=n;i++){
            int u=(i<n?ids[i]:0);
            auto copy=e;
            if(i==n||!e.add(row(2*u))||!e.add(row(2*u+1))){
                std::fill(cur,cur+128,0);
                copy.solve(cur);
                cost+=batches?dim(cur,pre,d):d;
                if(cost>=best)break;
                std::copy(cur,cur+128,pre);
                e=initial;batches++;
                if(i==n)break;
                if(!e.add(row(2*u))||!e.add(row(2*u+1)))return -1;
            }
            order[u]=batches;
        }
        if(cost<best){
            std::copy(order,order+n,out);
            best=cost;stats[0]=t;stats[1]=batches;
        }
    }
    return best;
}
