// SPDX-License-Identifier: Apache-2.0
// Wave 11. Up to 128 high rows. Packed parity planes and AVX-512 Walsh search. No fixed subspace input.
#include <cstdint>
#include <algorithm>
#include <cassert>
#include <vector>
#include <random>
#include <numeric>
#include <immintrin.h>
using namespace std;
using u=uint32_t;using z=uint64_t;using w=__uint128_t;
inline int lo(w a){return z(a)?__builtin_ctzll(z(a)):64+__builtin_ctzll(z(a>>64));}
inline w unpack(const z* a){return w(a[1])<<64|*a;}
inline void save(z* a,w v){a[0]=z(v);a[1]=z(v>>64);}
struct Mat {
    w piv[128]{},tag[128]{};
    int push(w a,w t=0){
        while(a){
            int j=lo(a);
            if(!piv[j]){piv[j]=a;tag[j]=t;return j;}
            a^=piv[j];t^=tag[j];
        }
        return -1;
    }
    w solve(w a){
        w t=0;
        while(a){int j=lo(a);assert(piv[j]);a^=piv[j];t^=tag[j];}return t;
    }
    vector<w> nullspace(int n){
        vector<w> out;
        for(int i=0;i<n;i++)if(!piv[i]){
            w x=w(1)<<i;
            for(int j=i-1;j>=0;j--)if(piv[j]&&(__builtin_parityll(z(x&piv[j]))^__builtin_parityll(z((x&piv[j])>>64))))x^=w(1)<<j;
            out.push_back(x);
        }return out;
    }
};
static u contract(w v,int n,u s){
    u x=0;for(;s;s&=s-1)x^=u(v>>(__builtin_ctz(s)*n));
    return x&((1u<<n)-1);
}
// An odd-dimensional fibre gains a pair precisely when the proposed
// syndrome belongs to the image of its low contraction. Sum the indicator
// characters of each cokernel and score every extension in one transform.
static vector<int> extension_scores(const vector<w>& phi,int n,int b){
    int d=phi.size();assert(d<=19);
    vector<int>a(1<<d);
    for(u s=1;s<(1u<<b);s++){
        Mat m;vector<u> dep;
        for(int i=0;i<d;i++){
            w r=contract(phi[i],n,s),c=w(1)<<i;
            if(m.push(r,c)<0)dep.push_back(u(c^m.solve(r)));
        }
        if(!((n-d+int(dep.size()))&1))continue;
        int g=0;
        for(int i=0;i<(1<<dep.size());i++){
            if(i)g^=dep[__builtin_ctz(i)];
            a[g]+=1<<(19-dep.size());
        }
    }
    for(int h=1;h<int(a.size());h*=2)for(int j=0;j<int(a.size());j+=h*2){
        if(h<16)for(int i=j;i<j+h;i++){int x=a[i],y=a[i+h];a[i]=x+y;a[i+h]=x-y;}
        else for(int i=j;i<j+h;i+=16){
            auto x=_mm512_loadu_si512(&a[i]),y=_mm512_loadu_si512(&a[i+h]);
            _mm512_storeu_si512(&a[i],_mm512_add_epi32(x,y));
            _mm512_storeu_si512(&a[i+h],_mm512_sub_epi32(x,y));
        }
    }
    a[0]=-1;return a;
}
struct Plane{u s,y,v;w fan;};
struct Fiber{u s;w fan;vector<w> G;};
static vector<Fiber> fibres(const vector<w>& phi,int n,int b){
    vector<Fiber> a;
    for(u s=1;s<(1u<<b);s++){
        Mat m;w f=0;for(auto q:phi)m.push(contract(q,n,s));
        auto G=m.nullspace(n);
        if(G.size()<2)continue;
        for(u r=s;r;r&=r-1)f|=w(1)<<(__builtin_ctz(r)*n);
        a.push_back({s,f,G});
    }return a;
}
static vector<Plane> draw(vector<Fiber>& fs,int rank,mt19937_64& rnd){
    shuffle(fs.begin(),fs.end(),rnd);Mat m;vector<Plane> use;
    for(auto&f:fs){
        auto &B=f.G;
        shuffle(B.begin(),B.end(),rnd);
        for(int i=1;i<int(B.size());i++)if(rnd()&1)B[i]^=B[rnd()%i];
        u prev=0;int last=-1;
        for(u x:B){
            int j=m.push(f.fan*x);
            if(j<0)continue;
            if(last<0){last=j;prev=x;}
            else{use.push_back({f.s,prev,x,f.fan});last=-1;}
        }
        if(last>=0)m.piv[last]=0;
        if(2*int(use.size())==rank)break;
    }return use;
}
extern "C" int block47(int n,int b,const z* rows,const z* phi0,int d,int extra,z seed,
                       z* out,int count,int*stats){
    mt19937_64 rnd(seed);
    assert(b*n<=126 && b<=10 && n<=15 && d<=19 && d>=extra);
    vector<w> P;
    for(int i=0;i<d;i++)P.push_back(unpack(phi0+2*i));
    vector<int> idx{0}; int rank=n*b-d+extra;
    if(extra){
        auto score=extension_scores(P,n,b);
        idx.resize(1<<d);iota(idx.begin(),idx.end(),0);
        shuffle(idx.begin(),idx.end(),rnd);
        stable_sort(idx.begin(),idx.end(),[&](int i,int j){return score[i]>score[j];});
        stats[0]=score[idx[0]]>>19;
    }
    int num=0;
    for(int i=0;i<min(96,int(idx.size()))&&num<count;i++){
        auto Q=P;
        if(extra){
            int x=idx[i];if(!x)continue;
            int k=__builtin_ctz(x);
            for(int j=k+1;j<d;j++)if((x>>j)&1)Q[j]^=Q[k];
            Q.erase(Q.begin()+k);
        }
        auto fs=fibres(Q,n,b);
        int cap=0;Mat all;int dim=0;
        for(auto &f:fs){
            cap+=int(f.G.size())/2;
            for(auto y:f.G)dim+=all.push(f.fan*y)>=0;
        }
        stats[1]=max(stats[1],cap);stats[2]=max(stats[2],dim);
        if(cap*2<rank || dim<rank)continue;
        for(int rep=0;rep<128 && num<count;rep++){
            auto use=draw(fs,rank,rnd);
            stats[3]=max(stats[3],int(use.size()));
            if(2*int(use.size())!=rank)continue;
            Mat M;
            for(int j=0;j<rank/2;j++){
                auto [s,y,v,f]=use[j];
                M.push(f*y,w(1)<<(2*j));M.push(f*v,w(2)<<(2*j));
            }
            w H[128]{};
            for(int j=0;j<128;j++){
                w m=M.solve(unpack(rows+j*2));
                while(m){H[lo(m)]|=w(1)<<j;m&=m-1;}
            }
            z *p=out+num*512;
            for(int j=0;j<rank/2;j++){
                auto [s,y,v,f]=use[j];
                *p++=s;*p++=y;*p++=v;save(p,H[2*j]);p+=2;save(p,H[2*j+1]);p+=2;
            }
            num++;
        }
    }return num;
}

