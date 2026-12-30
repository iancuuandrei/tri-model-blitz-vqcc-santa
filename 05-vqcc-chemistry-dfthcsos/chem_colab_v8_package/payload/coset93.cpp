// Colab V8 portable exports
#ifndef _WIN32
#define __declspec(x)
#endif
#include <cstdint>
#include <cstdlib>
#include <stddef.h>
// SPDX-License-Identifier: Apache-2.0
// Solve a four-address check conditional on a common 14-bit syndrome.
// Each row has 65536 allowed values. Keep a short list on three rows
// and eliminate the fourth exactly, cycling which row is eliminated.
// Enumeration is bounded and does not prove global optimality.
#include <cstdint>
#include <vector>
#include <algorithm>
#include <numeric>
using namespace std;
using U=uint32_t;
struct Entry{float bill;int index;bool operator<(const Entry &b)const{return bill<b.bill;}};
constexpr int S=65536;
inline float value(U x,const float* f){
    return f[x&63]+f[64+((x>>6)&63)]+f[128+((x>>12)&63)]+f[192+((x>>18)&63)]+f[256+((x>>24)&63)];
}
extern "C" __declspec(dllexport) double coset93(int count,int shortlist,const float* price,const U* codes,
        const U* base,U* out){
    vector<float> storage(4*S);
    vector<Entry> values(4*(shortlist+1));
    float incumbent=1.e30f;
    const int quad[3][4]={{0,1,8,9},{2,3,10,11},{4,5,12,13}};
    for(int s=0;s<count;s++){
        float total=0;
        U pick[16]={};
        for(int r:{6,7,14,15}){
            const float* p=price+320*r;float best=1.e30f;U z=0;
            for(int i=0;i<S;i++){
                U x=codes[i]^base[s];
                float t=value(x,p);
                if(t<best){best=t;z=x;}
            }
            total+=best;pick[r]=z;
        }
        for(const auto &q:quad){
            if(total>=incumbent)break;
            float* b[4];Entry* e[4];
            for(int j=0;j<4;j++){
                b[j]=storage.data()+j*S;
                e[j]=values.data()+j*(shortlist+1);
                const float* p=price+320*q[j];
                float* f=b[j];Entry* h=e[j];
                float high=1.e30f;
                for(int i=0;i<S;i++){
                    U x=codes[i]^base[s];float t=value(x,p);
                    f[i]=t;
                    if(i<shortlist){
                        h[i]={t,i};
                        if(i==shortlist-1){make_heap(h,h+shortlist);high=h[0].bill;}
                    }else if(t<high){
                        pop_heap(h,h+shortlist);h[shortlist-1]={t,i};push_heap(h,h+shortlist);
                        high=h[0].bill;
                    }
                }
                sort_heap(h,h+shortlist);
            }
            float best=1.e30f;
            for(int d=0;d<4;d++){
                int a=(d+1)&3,c=(d+2)&3,g=(d+3)&3;
                for(int i=0;i<shortlist;i++){
                    if(e[a][i].bill+e[c][0].bill+e[g][0].bill+e[d][0].bill>=best)break;
                    for(int j=0;j<shortlist;j++){
                        float ij=e[a][i].bill+e[c][j].bill;
                        if(ij+e[g][0].bill+e[d][0].bill>=best)break;
                        int y=e[a][i].index^e[c][j].index;
                        for(int k=0;k<shortlist;k++){
                            float v=ij+e[g][k].bill;
                            if(v+e[d][0].bill>=best)break;
                            int x=y^e[g][k].index;
                            v+=b[d][x];
                            if(v<best){
                                best=v;
                                pick[q[d]]=codes[x]^base[s];pick[q[a]]=codes[e[a][i].index]^base[s];
                                pick[q[c]]=codes[e[c][j].index]^base[s];pick[q[g]]=codes[e[g][k].index]^base[s];
                            }
                        }
                    }
                }
            }
            total+=best;
        }
        if(total<incumbent){incumbent=total;copy_n(pick,16,out);}
    }
    return incumbent;
}
