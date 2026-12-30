// SPDX-License-Identifier: Apache-2.0
// Value functions for missing P_r and P_r^-1. Inputs are moments only.
// These CPU algorithms have no assigned quantum price or width.
#include "dual.cpp"

extern "C" __declspec(dllexport) int startS(int n,const F *rows,F *s){
    init();
    for(int q=0;q<n;q++,rows+=70,s+=70){
        std::fill(s,s+70,F(0));
        for(int i=0;i<35;i++)addm(s,70,rows[i],rows[35+i]);
    }
    return 0;
}
// On success s changes into [R0,...,R_{m-5}, S0,S1,S2,S3]. branch-local CPU scratch.
// 'min' only skips points already below the last decoded one, from the externally
// visible emitted slots. Using 1 always would give the same output on the promise.
extern "C" __declspec(dllexport) int peel(int n,int m,F *s,const F *lower,I *stats){
    init();
    for(int q=0;q<n;q++,s+=m){
        F held[4];std::copy(s,s+4,held);
        State w;if(!solve(s,m,w))return 1;
        int need=std::max(0,w.k-m/2+2);
        stats[need]++;
        for(int j=1+int(lower[q]);need && j<4096;++j){
            F a=F(j); ++stats[3];
            if(val(w.D,w.k,a))continue;
            F h=val(w.U,w.k-1,a);if(!h)return 2;
            addm(s,m-4,a,si[mul(h,h)]);--need;
        }
        if(need)return 3;
        std::copy(held,held+4,s+m-4);
    }
    return 0;
}
namespace {
void extrapolate(const State &w,F *s,int n,int count){
    for(int t=0;t<count;t++){
        F v=w.R[w.k-1-t];
        for(int j=1;j<=std::min(t,w.k);++j)v^=mul(w.D[w.k-j],s[n+t-j]);
        s[n+t]=v;
    }
}
}
extern "C" __declspec(dllexport) int insert(int n,int m,F *s,I *stats){
    init();
    for(int q=0;q<n;q++,s+=m){
        F four[70]{};
        for(int j=0;j<4;++j)four[j]=s[m-4+j]^s[j];
        State w,l;
        if(!solve(s,m-4,w) || !solve(four,4,l))return 4;
        if(l.k && w.k!=m/2-2)return 5;
        stats[l.k]++;
        extrapolate(w,s,m-4,4);
        extrapolate(l,four,4,m-4);
        for(int j=0;j<m;j++)s[j]^=four[j];
    }
    return 0;
}
