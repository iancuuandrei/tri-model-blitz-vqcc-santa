// Colab V8 portable exports
#ifndef _WIN32
#define __declspec(x)
#endif
#include <cstdint>
#include <cmath>
#include <array>
// SPDX-License-Identifier: Apache-2.0
// Reprice all codewords at both affected positions, including a shared
// high bit on the 32-row parent. One thread. Coordinate-independent proxy.
#include <cstdint>
#include <algorithm>
#include <random>
#include <numeric>
#include <vector>
#include <array>
using namespace std;
struct Masks{
    int z;
    float sign[16][256];
    void init(const int *m){
        z=1<<m[0];
        for(int i=0;i<16;++i){
            sign[i][0]=1;
            for(int j=1;j<z;++j)sign[i][j]=(m[1+__builtin_ctz(j)]>>i&1)?-sign[i][j&(j-1)]:sign[i][j&(j-1)];
        }
    }
};
struct Bill{
    float data[256]={},low=0,high=0;
    void change(const Masks &m,int i,float w){
        for(int j=0;j<m.z;j++)data[j]+=m.sign[i&15][j]*w;
        low=*min_element(data,data+m.z);
        high=*max_element(data,data+m.z);
    }
    void test(const Masks &m,int i,float w,float &l,float &h)const{
        l=1.e30f;h=-1.e30f;
        for(int j=0;j<m.z;j++){
            float v=data[j]+m.sign[i&15][j]*w;
            l=min(l,v);h=max(h,v);
        }
    }
};
extern "C" __declspec(dllexport) void swaps(int n,int dep,int b,const float* price,const int* p,int* ord,int sweeps,int seed){
    const int C=dep*30,nb=(n+31)/32;
    vector<Masks> masks(C);
    for(int j=0;j<C;j++)masks[j].init(p+9*(j%30));
    vector<Bill> cache(nb*2*C);
    auto change=[&](int i,float sign){for(int j=0;j<C;j++)
        cache[i/16*C+j].change(masks[j],i,sign*price[ord[i]*C+j]);};
    for(int i=0;i<n;++i)change(i,1);
    auto test=[&](int i,int k,double cutoff){
        double cost=0.;
        if(i/32==k/32)return 0.;
        for(int j=0;j<C;j++){
            float w=price[ord[k]*C+j]-price[ord[i]*C+j];
            auto diff=[&](int a,float u){
                const Bill &one=cache[a/16*C+j], &other=cache[(a/16^1)*C+j];
                float l,h;
                one.test(masks[j],a,u,l,h);
                return min(l+other.low,-h-other.high)-min(one.low+other.low,-one.high-other.high);
            };
            cost+=diff(i,w)+diff(k,-w);
        }
        return cost;
    };
    mt19937 gen(seed);
    vector<int> idx(n);iota(idx.begin(),idx.end(),0);
    for(int s=0;s<sweeps;s++){
        shuffle(idx.begin(),idx.end(),gen);
        for(int i:idx){
            int base=i<76?0:76+(i-76)/b*b,end=i<76?76:base+b;
            int k=-1;double best=-1e-8;
            for(int l=base;l<end;l++)if(l/32!=i/32){
                double t=test(i,l,best);
                if(t<best){best=t;k=l;}
            }
            if(k>=0){
                change(i,-1);change(k,-1);swap(ord[i],ord[k]);change(i,1);change(k,1);
            }
        }
    }
}
