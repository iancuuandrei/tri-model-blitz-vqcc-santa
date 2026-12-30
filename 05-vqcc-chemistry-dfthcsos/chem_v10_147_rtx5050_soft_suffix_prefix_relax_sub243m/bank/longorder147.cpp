// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <algorithm>
#include <random>
#include <cstring>
// Select a short prefix with a small rank on the restricted relation matrix.
extern "C" __declspec(dllexport) int choose147(const unsigned *rel,int n,int k,int tries,unsigned seed,int *out) {
    std::mt19937 gen(seed);
    int scoreBest=-10000; int used[128]={}, order[128], rows[128], r[16];
    for(int it=1;it<=tries;it++){
        unsigned piv[32]={};int total=0;
        for(int i=0;i<k;i++){
            int t;do{t=gen()%n;}while(used[t]==it);
            used[t]=it; order[i]=t;
            for(int j=0;j<2;j++){
                unsigned v=rel[2*t+j];
                while(v){int p=31-__builtin_clz(v); if(!piv[p]){piv[p]=v;total++;break;} v^=piv[p];}
            }
        }
        int drop=2*k-total;
        if(drop<2 || drop*100+80<scoreBest)continue;
        int score=drop*100;
        for(int i=k;i<12;i++){
            int best=3,tbest=-1;unsigned b[32];
            for(int t=0;t<n;t++) if(used[t]!=it){
                unsigned p2[32];std::memcpy(p2,piv,sizeof(p2));int inc=0;
                for(int j=0;j<2;j++){
                    unsigned v=rel[2*t+j];
                    while(v){int p=31-__builtin_clz(v);if(!p2[p]){p2[p]=v;inc++;break;}v^=p2[p];}
                }
                if(inc<best){best=inc;tbest=t;std::memcpy(b,p2,sizeof(b));if(!inc)break;}
            }
            order[i]=tbest;used[tbest]=it;std::memcpy(piv,b,sizeof(b));score+=(2-best)*(12-i);
        }
        if(score>scoreBest){
            scoreBest=score;std::copy(order,order+std::max(k,12),out);
            int i=std::max(k,12);for(int t=0;t<n;t++)if(used[t]!=it)out[i++]=t;
            if(drop>=2*k-18)break;
        }
    }
    return scoreBest;
}

