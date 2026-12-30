// Colab V8 portable exports
#ifndef _WIN32
#define __declspec(x)
#endif
#include <cstdint>
#include <cstdlib>
#include <stddef.h>
// Astra 96. Exact min-plus pruning on tag retuning.
#include <numeric>
// SPDX-License-Identifier: Apache-2.0
// Deterministic row-wise syndrome elimination. Never materialize A x B x S x S.
#include <cstdint>
#include <limits>
#include <algorithm>
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif
// S is a power of two. Color is the local index of the actual high gauge
// at the destination slot. cost[color][source][node][s]. Min over the free
// initial syndrome, accumulating independent chains in costMatrix.
EXPORT void assign_chains(int n,int m,int S,int start,int stop,
     const float *cost,const int32_t *color,const uint16_t *tags,double *costMatrix){
    double sums[1024];
    for(int i=0;i<n;i++)for(int j=0;j<n;j++){
        const float *p=cost+((size_t)color[j]*n+i)*m*S;
        const uint16_t *lab=tags+j*m;
        std::fill_n(sums,S,0.);
        for(int k=start;k<stop;k++){
            const float *a=p+k*S;
            int b=lab[k];
            for(int t=0;t<S;t++)sums[t]+=a[t^b];
        }
        costMatrix[i*n+j]+=*std::min_element(sums,sums+S);
    }
}
// Output minimum cost per absolute tag on node, allowing the free syndrome
// to move with it. Other labels remain fixed. Prefix labels need not be zero.
EXPORT void tag_costs(int n,int m,int S,int start,int stop,int node,
     const float *cost,const uint16_t *tags,double *out){
    double sums[1024];
    for(int i=0;i<n;i++){
        const float *p=cost+(size_t)i*m*S;
        const uint16_t *lab=tags+i*m;
        std::fill_n(sums,S,0.);
        for(int k=start;k<stop;k++)if(k!=node){
            const float *a=p+k*S;
            int b=lab[k];
            for(int t=0;t<S;t++)sums[t]+=a[t^b];
        }
        const float *a=p+node*S;
        // A sorted lower bound is useful on wide codes. This is the exact min-plus XOR convolution.
        const float mn=*std::min_element(a,a+S);
        int order[1024];
        std::iota(order,order+S,0);
        std::sort(order,order+S,[&](int i,int j){return sums[i]<sums[j];});
        for(int b=0;b<S;b++){
            double best=1.e90;
            for(int j=0;j<S;j++){
                int t=order[j];
                if(sums[t]+double(mn)>=best)break;
                best=std::min(best,sums[t]+a[t^b]);
            }
            out[(size_t)i*S+b]=best;
        }
    }
}
