// SPDX-License-Identifier: Apache-2.0
#include "interval.cpp"
// Classical value references only: H and F_r. Operate on fixed input arrays.
extern "C" __declspec(dllexport) int startD(int count,const F *S,F *Dout){
    init();
    for(int i=0;i<count;++i,S+=70,Dout+=35){
        State w;if(!solve(S,70,w))return 1;
        std::fill(Dout,Dout+35,F(0));
        std::copy(w.D.a,w.D.a+w.k,Dout+35-w.k);
    }
    return 0;
}
extern "C" __declspec(dllexport) int finishS(int count,const F *D,const F *low,F *s){
    init();
    for(int i=0;i<count;++i,D+=35,low+=35,s+=70){
        std::copy(low,low+35,s);
        for(int j=35;j<70;++j){
            s[j]=0;
            for(int t=0;t<35;++t)s[j]^=mul(D[t],s[j-35+t]);
        }
    }
    return 0;
}
extern "C" __declspec(dllexport) int splitD(int count,int r,const F *input,const F *lower,F *out){
    init();
    for(int i=0;i<count;++i,input+=r,out+=r){
        F d[36]{};std::copy(input,input+r,d);d[r]=1;
        int next=lower[i]?int(lower[i])+1:0;
        out[0]=0;out[1]=0;
        for(int j=r;j>=r-1;--j){
            for(;next<4096;++next){
                F z=1;
                for(int t=j-1;t>=0;--t)z=mul(z,F(next))^d[t];
                if(!z)break;
            }
            if(next>=4096)return 2;
            out[1]=mul(out[0],F(next));out[0]^=F(next);
            for(int t=j-1;t>=0;--t)d[t]^=mul(d[t+1],F(next));
            if(d[0])return 3;
            for(int t=0;t<j;++t)d[t]=d[t+1];
            if(next)++next;
        }
        std::copy(d,d+r-2,out+2);
    }
    return 0;
}
extern "C" __declspec(dllexport) int mergeD(int count,int r,const F *packet,F *out){
    init();
    for(int i=0;i<count;++i,packet+=r,out+=r){
        std::fill(out,out+r,F(0));
        for(int j=0;j<=r-2;++j){
            F z=j==r-2?1:packet[j+2];
            out[j]^=mul(z,packet[1]);out[j+1]^=mul(z,packet[0]);
            if(j<r-2)out[j+2]^=z;
        }
    }
    return 0;
}
