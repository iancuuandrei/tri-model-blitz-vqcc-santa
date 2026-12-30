// SPDX-License-Identifier: Apache-2.0
#include "pipeline.hpp"
#include "plane.hpp"
#include <cassert>
namespace r38 {
namespace pipeline {
inline unsigned isolated(const Term* t,int k,int q){
    U r[64]{};unsigned c[64]{},support=0;
    for(int i=0;i<k;++i){
        U u=t[i].m[q];unsigned m=1u<<i;
        while(u){
            int j=std::countr_zero(u);
            if(!r[j]){r[j]=u;c[j]=m;break;}
            u^=r[j];m^=c[j];
        }
        if(!u)support|=m;
    }
    return ((1u<<k)-1)^support;
}
int legacyWitness(const Term* in,int k,Term* out){
    for(int j=k;j>=10;--j){
        windows37::Stats st;
        int n=windows37::reduce(in,j,out,st,30000);
        if(n>=0){for(int i=j;i<k;++i)out[n++]=in[i];return n;}
        if(!st.skipped)break;
    }
    return UNKNOWN;
}
int shortened(const Term* in,int k,Term* out,Trace& tr,int flags){
    if(k==0){tr.lane=L_AXES;return PROVED;}
    const Profile pf(in,k);int d=pf.dmax,h=k-1-d;
    tr.z=pf.z;tr.d=d;tr.h=h;
    if(h<0){tr.lane=L_AXES;return PROVED;}
    if(h<2){
        int n=fast38(in,k,out);
        if(n!=UNKNOWN){tr.lane=L_FAST;return n;}
    }
    if(h>=2&&k>=10&&!(flags&8)){
        int n=bound38(in,k);
        if(n==PROVED){tr.lane=L_BOUND;return n;}
    }
    if(h>2&&k>=10&&!(flags&16)){
        int n=deep38(in,k,out);
        if(n>=0){tr.lane=L_DEEP;return n;}
    }
    if(h==3 && (flags&32)){
        Evidence e;
        int n=space38(in,k,out,pf.z,&e,(flags&64)?2000000LL:160000LL);
        tr.branch=e.decision;tr.tests=e.scans+e.tests+e.pairs;
        if(n!=UNKNOWN){tr.lane=L_PAIR;return n;}
    }
    if(h<=2 || !(flags&4)){
        Evidence e;
        int n=plane38(in,k,out,pf.z,&e);
        tr.branch=e.decision;tr.tests=e.pairs+e.tests;
        if(n!=UNKNOWN){tr.lane=L_PLANE;return n;}
    }
    return UNKNOWN;
}
}
int solve38(const Term* in,int k,Term* out,Trace& tr,int policy){
    if(k<1||k>14||!in||!out)return UNKNOWN;
    tr={};Term a[16],paid[16];int n=0,r=0;
    for(int i=0;i<k;++i)if(in[i].m[0]&&in[i].m[1]&&in[i].m[2])a[n++]=in[i];
    int original=n;
    if(!(policy&1)){
        unsigned p=pipeline::isolated(a,n,0),q=pipeline::isolated(a,n,1),s=pipeline::isolated(a,n,2);
        unsigned ids=(p&q)|(q&s)|(s&p);int z=0;
        for(int i=0;i<n;++i){
            if(ids>>i&1)paid[r++]=a[i];else a[z++]=a[i];
        }
        n=z;tr.peeled=r;
    }
    int b=pipeline::shortened(a,n,out,tr,policy);
    // The full-size certificates peel internally and can also bind small cores.
    // On a successful fallback the witness already covers all k original terms.
    if(b==UNKNOWN && n<10 && k>=10 && original==k && r>0){
        if(!(policy&8) && bound38(in,k)==PROVED){tr.lane=L_BOUND;return PROVED;}
        if(!(policy&16)){
            int a0=deep38(in,k,out);
            if(a0>=0){tr.lane=L_DEEP;return a0;}
        }
    }
    if(b>=0){
        for(int j=0;j<r;++j)out[b++]=paid[j];
        assert(b<k);
    }else if(original<k){
        b=0;
        for(int i=0;i<k;++i)if(in[i].m[0]&&in[i].m[1]&&in[i].m[2])out[b++]=in[i];
    }else if(b==UNKNOWN && (policy&2)){
        b=pipeline::legacyWitness(in,k,out);
        if(b>=0)tr.lane=L_LEGACY;
    }
    return b;
}
}
