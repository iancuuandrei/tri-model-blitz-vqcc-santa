// Secondary long-double forward evaluation. Independent sine and cosine at all 128 words.
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <cfloat>
extern "C" __declspec(dllexport) int extra_precision(int n,const int64_t*e,const uint8_t*q,const uint8_t*w,const int64_t*sign,double*out){
    long double c[128],s[128];
    for(int i=0;i<128;i++){long double t=acosl(-1.L)*i/64.L;c[i]=cosl(t);s[i]=sinl(t);}
    long double largest=0,linf=0;
    for(int a=0;a<n;a++){
        long double x[76]={1},y[76]={1};
        for(int k=0;k<75;k++){
            int p=e[k*2],v=e[k*2+1],b=q[75*a+k],d=w[75*a+k];
            x[v]=x[p]*s[b];x[p]*=c[b];
            y[v]=y[p]*s[d];y[p]*=c[d];
        }
        long double v=0;
        for(int k=0;k<76;k++){long double z=x[k]-sign[a]*y[k];linf=std::max(linf,fabsl(z));v+=z*z;}
        largest=std::max(largest,sqrtl(v));
    }
    out[0]=double(linf);out[1]=double(largest);return LDBL_MANT_DIG;
}
