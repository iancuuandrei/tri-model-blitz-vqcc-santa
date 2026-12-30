// SPDX-License-Identifier: Apache-2.0
#include "interval.cpp"
// Classical change S -> [S0..S34, padded D] and back. No auxiliary quantum data assumed.
// Classical F acts only on D, producing s,p and the complementary monic polynomial.
// Check reconstruction from those outputs and the final low-moment interface.
namespace {
void finish_series(F *s,int k,const F *d,int n){
    for(int j=k;j<n;++j){
        F v=0;
        for(int i=0;i<k;++i)v^=mul(d[i],s[j-k+i]);
        s[j]=v;
    }
}
}
extern "C" __declspec(dllexport) int cofactor(int count,const F *S,F *entry,F *Dout){
    init();
    for(int i=0;i<count;++i,S+=70,entry+=70,Dout+=35){
        State w;if(!solve(S,70,w))return 1;
        Poly d;
        for(int j=0;j<=w.k;++j)d[35-w.k+j]=w.D[j];
        std::copy(S,S+35,entry);std::copy(d.a,d.a+35,Dout);
        // From here, only D is used to get the quadratic.
        int next=0;
        for(int j=35;j>=34;--j){
            while(next<4096 && val(d,j,F(next))!=0)++next;
            if(next>=4096)return 2;
            if(j==35){entry[35]=F(next);entry[36]=0;}
            else{entry[36]=mul(entry[35],F(next));entry[35]^=F(next);}
            for(int t=j-1;t>0;--t)d[t]^=mul(F(next),d[t+1]);
            if(d[0]!=mul(F(next),d[1]))return 3;
            for(int t=0;t<j;++t)d[t]=d[t+1];
            if(next)++next;
        }
        std::copy(d.a,d.a+33,entry+37);
    }
    return 0;
}
extern "C" __declspec(dllexport) int compose(int count,const F *entry,F *original){
    init();
    for(int i=0;i<count;++i,entry+=70,original+=70){
        F d[36]{};
        for(int j=0;j<=33;++j){
            F z=(j==33)?1:entry[37+j];
            d[j]^=mul(z,entry[36]);
            d[j+1]^=mul(z,entry[35]);d[j+2]^=z;
        }
        if(d[35]!=1)return 4;
        std::copy(entry,entry+35,original);
        finish_series(original,35,d,70);
    }
    return 0;
}
extern "C" __declspec(dllexport) int high33(int count,const F *out,F *full){
    init();
    for(int i=0;i<count;++i,out+=70,full+=70){
        std::copy(out,out+33,full);finish_series(full,33,out+37,66);
        std::copy(out+33,out+37,full+66);
    }
    return 0;
}
