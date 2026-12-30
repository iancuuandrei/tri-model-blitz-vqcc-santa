// SPDX-License-Identifier: Apache-2.0
#include "../../pair_council_03/chair/interval.cpp"
// Classical test oracle fixing the full three outputs directly from the 35 positions.
// The circuit under test receives polynomials only.
extern "C" __declspec(dllexport) int sites(int count,const F *entries,F *out,I *stats){
    init();F y[35]{};
    for(int i=0;i<35;i++)y[i]=mul(2*i,2*i+1);
    for(int k=0;k<count;k++,entries+=70){
        F xg[35],qx[35];
        for(int j=0;j<35;j++){
            F x=entries[j];
            qx[j]=mul(x,x^1);
            xg[j]=mul(x,entries[35+j]);
        }
        for(int i=0;i<35;i++,out+=3){
            F a=1,b=0,c=0;int hits=0;
            for(int j=0;j<35;j++){
                F z=y[i]^qx[j];
                b=mul(b,z)^mul(a,entries[35+j]);
                c=mul(c,z)^mul(a,xg[j]);
                a=mul(z,a);hits+=z==0;
            }
            out[0]=a;out[1]=b;out[2]=c;
            stats[0]+=hits==0;stats[1]+=hits==1;stats[2]+=hits>1;
            if(hits>=2 && (a||b||c))return 1;
        }
    }
    return 0;
}
