// SPDX-License-Identifier: Apache-2.0
// Rank-one steering on 153 bank entries. Gray-code walk with exact binary
// elimination of the right-hand factor. Rank the windows on the dual matrix.
#include <cstdint>
#include <vector>
#include <algorithm>
#include <random>
#include <cstdlib>
#include <cstdio>
using u64=uint64_t;
struct Vec {
    u64 a,b,c;
    Vec operator^(const Vec&o)const {return {a^o.a,b^o.b,c^o.c};}
    Vec operator&(const Vec&o)const {return {a&o.a,b&o.b,c&o.c};}
    int lead()const{return c?191-__builtin_clzll(c):b?127-__builtin_clzll(b):a?63-__builtin_clzll(a):-1;}
    int low()const{return a?__builtin_ctzll(a):b?64+__builtin_ctzll(b):c?128+__builtin_ctzll(c):-1;}
    void toggle(int i){if(i<64)a^=1ULL<<i; else if(i<128)b^=1ULL<<(i-64);else c^=1ULL<<(i-128);}
    static Vec single(int i){Vec x{};x.toggle(i);return x;}
};
struct Space {
    Vec B[153]{};
    bool add(Vec x){
        for(int p;(p=x.lead())>=0;){
            if(B[p].lead()<0){B[p]=x;return true;}
            x=x^B[p];
        }
        return false;
    }
};
extern "C" int order38(int n,u64 *dual,int want,int tries,int seed,int *idx,int*hist){
    std::mt19937_64 rng(seed);
    int order[128],best=1000;
    for(int i=0;i<n;i++) order[i]=i;
    for(int t=0;t<tries;t++){
        std::shuffle(order,order+n,rng);
        u64 basis[64]{};
        int r=0;
        for(int i=0;i<want;i++)for(int j=0;j<2;j++){
            u64 a=dual[2*order[i]+j];
            while(a){
                int b=__builtin_ctzll(a);
                if(!basis[b]){basis[b]=a;r++;break;}
                a^=basis[b];
            }
        }
        hist[r]++;
        if(r<best){
            best=r;
            std::copy(order,order+n,idx);
        }
    }
    return best;
}
extern "C" int cut(int d,int q,Vec *v,u64 seed,int budget,u64 *out){
    // v encodes the products of all pairs, reduced modulo W + required.
    std::mt19937_64 rng(seed);
    Vec cols[90]{};
    u64 init=rng()&((1ULL<<std::min(d,63))-1)&~1ULL;
    u64 extra=(d<=63?0:rng()&((1ULL<<(d-63))-1));
    for(int i=1;i<d;i++)if(i<63?(init>>i)&1:(extra>>(i-63))&1)for(int j=1;j<d;j++)cols[j]=cols[j]^v[i*d+j];
    int ig[90];
    for(int i=0;i<d-1;i++)ig[i]=i+1;
    std::shuffle(ig,ig+d-1,rng);
    for(int s=0;s<budget;s++){
        if(s){
            int p=ig[__builtin_ctz(s)%(d-1)];
            if(p<63)init^=1ULL<<p;else extra^=1ULL<<(p-63);
            for(int j=1;j<d;j++)cols[j]=cols[j]^v[p*d+j];
        }
        if(q<64 && d<63){
            // The quotient bits sit below bit q. The upper block records
            // whether a solution is a genuinely new product.
            u64 b[64]{};
            bool ok=false;
            int missing=0;
            for(int j=1;j<d;j++){
                u64 a=cols[j].a&((1ULL<<q)-1);
                while(a){
                    int u=__builtin_ctzll(a);
                    if(!b[u]){b[u]=a;break;}
                    a^=b[u];
                }
                if(!a&&++missing>1){ok=true;break;}
            }
            if(!ok)continue;
        }
        Vec bs[153]{}, co[153]{};
        for(int j=1;j<d;j++){
            Vec a=cols[j], y=Vec::single(j);
            for(int h;(h=a.low())>=0;){
                if(h>=q){
                    out[0]=init;out[1]=extra;out[2]=y.a;out[3]=y.b;
                    return s+1;
                }
                if(bs[h].low()<0){bs[h]=a;co[h]=y;break;}
                a=a^bs[h];y=y^co[h];
            }
        }
    }
    return -1;
}
