// SPDX-License-Identifier: Apache-2.0
// Wave 11. Bank size guard and larger caches. Rank-one steering on 192 bank entries. Gray-code walk with exact binary
// elimination of the right-hand factor. Rank the windows on the dual matrix.
#include <cstdint>
#include <vector>
#include <algorithm>
#include <random>
#include <cstdlib>
#include <cstdio>
#include <immintrin.h>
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
    Vec B[192]{};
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
// Wave 12. Test the rank of the projected right directions without
// tracking coefficients. One null relation is always present (x & x=x).
// Remove a direction occurring in x, so only additional dependencies
// can reach the much more expensive tagged elimination below.
static inline bool deficient(const Vec *cols,int d,int q,int omit){
    alignas(64) u64 lo[128]{},hi[128]{};
    const int n=d-2;
    const u64 mask=q==128?~u64(0):(u64(1)<<(q-64))-1;
    for(int i=1,j=0;i<d;i++)if(i!=omit){
        lo[j]=cols[i].a;hi[j++]=cols[i].b&mask;
    }
    const int e=(n+7)/8;
    for(int i=0;i<n;i++){
        const u64 a=lo[i],b=hi[i];
        if(!(a|b))return true;
        const u64 u=a?a&-a:b&-b;
        auto A=_mm512_set1_epi64(a),B=_mm512_set1_epi64(b),U=_mm512_set1_epi64(u);
        for(int k=i/8;k<e;k++){
            auto L=_mm512_load_si512(lo+8*k),H=_mm512_load_si512(hi+8*k);
            auto m=_mm512_test_epi64_mask(a?L:H,U);
            _mm512_store_si512(lo+8*k,_mm512_mask_xor_epi64(L,m,L,A));
            _mm512_store_si512(hi+8*k,_mm512_mask_xor_epi64(H,m,H,B));
        }
    }
    return false;
}
extern "C" int cut(int d,int q,Vec *v,u64 seed,int budget,u64 *out){
    // v encodes the products of all pairs, reduced modulo W + required.
    std::mt19937_64 rng(seed);
    Vec cols[128]{};
    u64 init=rng()&((1ULL<<std::min(d,63))-1)&~1ULL;
    u64 extra=(d<=63?0:rng()&((1ULL<<(d-63))-1));
    for(int i=1;i<d;i++)if(i<63?(init>>i)&1:(extra>>(i-63))&1)for(int j=1;j<d;j++)cols[j]=cols[j]^v[i*d+j];
    int ig[128];
    for(int i=0;i<d-1;i++)ig[i]=i+1;
    std::shuffle(ig,ig+d-1,rng);
    for(int s=0;s<budget;s++){
        if(s){
            int p=ig[__builtin_ctz(s)%(d-1)];
            if(p<63)init^=1ULL<<p;else extra^=1ULL<<(p-63);
            for(int j=1;j<d;j++)cols[j]=cols[j]^v[p*d+j];
        }
        if(q>=64 && q<=128 && q>=d-2 && d<=116 && init){
            if(!deficient(cols,d,q,__builtin_ctzll(init)))continue;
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
        Vec bs[192]{}, co[192]{};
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

// Wave 10. Quotient coordinates for the cache extended by a target subspace.
struct Tagged {
    Vec base[192]{}, tag[192]{};
    bool push(Vec v,Vec t){
        while(v.lead()>=0){
            int p=v.lead();
            if(base[p].lead()<0){base[p]=v;tag[p]=t;return true;}
            v=v^base[p]; t=t^tag[p];
        }
        return false;
    }
    Vec image(Vec v)const{
        Vec y{};
        while(v.lead()>=0){
            int p=v.lead();
            y=y^tag[p]; v=v^base[p];
        }
        return y;
    }
};
extern "C" int steer(int H,int d,int n,const Vec *w,const Vec *goal,u64 seed,int budget,u64 *out){
    if(H>192 || d>=127 || d<2)return -5; Tagged B;
    for(int i=0;i<d;i++)if(!B.push(w[i],{}))return -2;
    int a=0;
    for(int i=0;i<n;i++)if(B.push(goal[i],Vec::single(H-1-a)))a++;
    if(!a)return -3;
    int q=0;
    for(int i=0;i<H;i++)if(B.push(Vec::single(i),Vec::single(q)))q++;
    if(q!=H-d-a)return -4;
    std::vector<Vec> p(d*d);
    for(int i=1;i<d;i++)for(int j=1;j<i;j++)p[i*d+j]=p[j*d+i]=B.image(w[i]&w[j]);
    return cut(d,q,p.data(),seed,budget,out);
}
