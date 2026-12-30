// SPDX-License-Identifier: Apache-2.0
// Value reference for a different reversible cut. The product test uses no global locator.
#include "pencil.cpp"
namespace radial{
F sqr(F x){return mul(x,x);}
F weight(F x,F c){return sqr(sqr(sqr(x)))^x^c;}
void put(F *p,const F *lower,const F *u){
    std::copy(lower,lower+35,p);
    for(int i=0;i<35;i++){
        F z=rt[p[2*i]];
        for(int j=0;j<35;j++)z^=mul(u[j],p[i+j]);
        p[i+35]=z;
    }
}
}
extern "C" __declspec(dllexport) int rad7(int n,const F *s,const F *qs,F *orig,F *image,F *rec,I *stats){
    using namespace radial;
    init();F c=sqr(sqr(qs[0]))^sqr(qs[0])^qs[0];
    for(int k=0;k<n;k++,s+=70,orig+=70,image+=70,rec+=70){
        pencil::Factor h;h.init_h(s);
        F u[36]{};u[35]=1;
        for(int i=0;i<35;i++)u[i]=rt[s[i*2]]^s[35+i];
        h.apply(u);
        for(int i=h.k;i<35;i++)if(u[i])return 1;
        for(int i=0;i<35;i++){
            orig[i]=s[i];
            orig[i+35]=image[i+35]=u[i];
            image[i]=s[i+8]^s[i+1]^mul(c,s[i]);
        }
        put(rec,orig,orig+35);
        if(!std::equal(rec,rec+70,s))return 2;
        for(int i=0;i<4;i++){
            F z=1,w=0;
            for(int j=34;j>=0;j--){
                F t=mul(qs[i],w)^u[j];w^=z;z=t;
            }
            stats[i]+=!z&&!w;
            stats[i+4]+=!z&&w;
            stats[i+8]+=z&&!w;
        }
    }
    return 0;
}
