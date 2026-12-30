// SPDX-License-Identifier: Apache-2.0
// Conditional local model for a legal displacement at a five-lane XOR transition.
#include <cstdint>
#include <algorithm>
#include <cmath>
extern "C" __declspec(dllexport) void conditional98(int n,const uint8_t* in,const double* g,const double* h,float* out,uint8_t* roots) {
    for(int i=0;i<n;++i)for(int j=0;j<5;++j){
        int l=i*10+j,r=l+5;
        int a=((in[l]+32)&63)-32,b=((in[r]+32)&63)-32;
        double f[64],v[64];
        for(int p=0;p<64;++p){
            double x=((p+32)&63)-32-a, y=((p+32)&63)-32-b;
            f[p]=x*(g[l]+h[l]*x);v[p]=y*(g[r]+h[r]*y);
        }
        int offset=(5*i+j)*64;
        double mn=0;
        for(int t=0;t<64;++t){
            int best=0;double val=1e100;
            for(int p=0;p<64;++p){
                double x=f[p]+v[p^t];
                if(x<val){val=x;best=p;}
            }
            mn=std::min(val,mn);
            roots[offset+t]=best;out[offset+t]=float(val);
        }
        for(int t=0;t<64;++t)out[offset+t]=std::max(0.f,out[offset+t]-float(mn));
    }
}
