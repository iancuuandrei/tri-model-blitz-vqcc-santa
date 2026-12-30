// SPDX-License-Identifier: Apache-2.0
#include "../../pair_council_03/chair/interval.cpp"
namespace unit {
F sq(F x){return mul(x,x);}
F tr(F x){F t=x;for(int i=1;i<12;i++){x=sq(x);t^=x;}return t;}
F line(F x){return x^sq(x)^sq(sq(x));}
F weight(F x,F c){return sq(sq(sq(x)))^x^c;}
void put(F *p,int n,F x,F g){
    // Accumulate a linear factor in a dual polynomial. Monic coefficient implicit.
    for(int j=n;j>=0;j--){
        F d=j==n?1:p[35+j],a=j==n?0:p[j];
        p[j]=mul(x,a)^mul(g,d)^(j?p[j-1]:0);
        p[35+j]=mul(x,d)^(j?p[34+j]:0);
    }
}
}
extern "C" __declspec(dllexport) int reference(int count,const F *entries,F *a,F *b,I *stats){
    using namespace unit;
    init();F w=1;while(!tr(w))w++;
    F c=line(w),qs[4]{};int idx=0;
    for(int j=0;j<4096;j++)if(line(F(j))==c){
        if(idx==4||tr(F(j))!=1)return 1;
        qs[idx++]=F(j);
    }
    if(idx!=4)return 2;
    for(int row=0;row<count;row++,entries+=70,a+=70,b+=70){
        for(int i=0;i<35;i++){
            F x=entries[i],g=entries[35+i];
            put(a,i,x,g);put(b,i,x,mul(g,weight(x,c)));
        }
        for(int i=0;i<4;i++){
            F r=1,s=0;
            for(int j=34;j>=0;j--){
                F t=mul(qs[i],s)^a[35+j];s^=r;r=t;
            }
            if(!r && !s)return 3;
            stats[i]+=r==0;stats[i+4]+=s==0;stats[i+8]+=r==s;
            if(!r)r^=s;
            F t=mul(s,si[r]);stats[i+12]+=t==si[qs[i]];
        }
    }
    return 0;
}
