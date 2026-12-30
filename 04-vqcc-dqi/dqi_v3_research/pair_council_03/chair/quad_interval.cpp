// SPDX-License-Identifier: Apache-2.0
// Algebraic J_r and inverse for the symmetric interface. No quantum charge implied.
#include "interval.cpp"
extern "C" __declspec(dllexport) int symmetric_peel(int n,int m,F *s,const F *lower,I *stats){
    init();
    for(int q=0;q<n;q++,s+=m){
        F held[4]{0,0,s[0],s[1]};
        State w;if(!solve(s,m,w))return 1;
        int need=std::max(0,w.k-m/2+2);
        stats[need]++;
        for(int j=1+int(lower[q]);need && j<4096;++j){
            F a=F(j); ++stats[3];
            if(val(w.D,w.k,a))continue;
            F h=val(w.U,w.k-1,a);if(!h)return 2;
            addm(s,m-4,a,si[mul(h,h)]);
            held[1]=mul(held[0],a);held[0]^=a;--need;
        }
        if(need)return 3;
        std::copy(held,held+4,s+m-4);
    }
    return 0;
}
extern "C" __declspec(dllexport) int symmetric_insert(int n,int m,F *s,I *stats){
    init();
    for(int q=0;q<n;q++,s+=m){
        F sum=s[m-4],prod=s[m-3],u=F(s[m-2]^s[0]),v=F(s[m-1]^s[1]);
        State w;if(!solve(s,m-4,w))return 4;
        if(!sum&&(prod||u||v))return 5;
        if(sum&&w.k!=m/2-2)return 6;
        stats[int(bool(sum))+int(bool(prod))]++;
        extrapolate(w,s,m-4,4);
        for(int i=0;i<m;i++){
            s[i]^=u;
            F y=mul(sum,v)^mul(prod,u);u=v;v=y;
        }
    }
    return 0;
}
