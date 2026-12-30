// Colab V8 portable exports
#ifndef _WIN32
#define __declspec(x)
#endif
#include <cstdint>
#include <cmath>
#include <array>
// Astra 96: exact per destination label prices, including both slots in one bank.
// SPDX-License-Identifier: Apache-2.0
// Same disjoint matching at every address. Price the L12 parity cycles
// with exact conditional two-word edit costs for one repair row per lane.
// Optional additional bank-specific prices come from a minimum-cost syndrome
// assignment. Unlike an adjacent chain there are no shared endpoint variables.
#include <cstdint>
#include <random>
#include <numeric>
#include <algorithm>
#include <vector>
using namespace std;
extern "C" __declspec(dllexport) double quad93(int n,int width,int b,int sweeps,int seed,int *perm,
    const int *d,const float *prices,const float *rank){
    int offsets[3][4]={{0,1,8,9},{2,3,10,11},{4,5,12,13}};
    int id[16]={0,0,1,1,2,2,-1,-1,0,0,1,1,2,2,-1,-1};
    auto group=[&](int i){return id[i%16]<0 || i/16>=n/16 ? -1 : (i/16)*3+id[i%16];};
    auto one=[&](int idx){
        if(idx<0) return 0.;
        auto rows=perm+idx/3*16;
        int *pick=offsets[idx%3];
        int x=rows[pick[0]]*width,y=rows[pick[1]]*width,z=rows[pick[2]]*width,t=rows[pick[3]]*width;
        double r=0;
        for(int j=0;j<width;j++,x++,y++,z++,t++){
            int u=d[x]^d[y]^d[z]^d[t];
            if(u) r+=min(min(prices[64*x+(u^d[x])],prices[64*y+(u^d[y])]),
                          min(prices[64*z+(u^d[z])],prices[64*t+(u^d[t])]));
        }
        return r;
    };
    vector<double> cur(3*(n/16));
    for(int k=0;k<int(cur.size());k++)cur[k]=one(k);
    mt19937 gen(seed);
    vector<int> idx(n);iota(idx.begin(),idx.end(),0);
    for(int sweep=0;sweep<sweeps;sweep++){
        shuffle(idx.begin(),idx.end(),gen);
        int changes=0;
        for(int i:idx){
            int st=i<76?0:76+(i-76)/b*b, end=i<76?76:st+b;
            int a=group(i),take=-1;
            double best=-1e-18;
            for(int j=st;j<end;j++){
                int k=group(j);
                if(i==j||((k==a)&&(!rank)))continue;
                double change=0.;
                if(rank){
                    auto l=rank+i*n,r=rank+j*n;
                    change=double(l[perm[j]])+r[perm[i]]-l[perm[i]]-r[perm[j]];
                }
                swap(perm[i],perm[j]);
                if(a>=0)change+=one(a)-cur[a];
                if(k>=0&&k!=a)change+=one(k)-cur[k];
                swap(perm[i],perm[j]);
                if(change<best){best=change;take=j;}
            }
            if(take>=0){
                swap(perm[i],perm[take]);int k=group(take);
                if(a>=0)cur[a]=one(a);
                if(k>=0)cur[k]=one(k);
                changes++;
            }
        }
        if(!changes)break;
    }
    return accumulate(cur.begin(),cur.end(),0.);
}
