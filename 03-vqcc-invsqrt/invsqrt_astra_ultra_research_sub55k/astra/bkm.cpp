// Real multiplicative sign-digit analogue of BKM. The phase decoder uses
// the digit trace alone. The compressed data word does not include Y.
#include <cstdint>
#include <algorithm>
#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
API void trace(int p,int ybits,int n,int first,int count,const int32_t* js,const int64_t* cuts,uint64_t* out,int64_t* mins,int64_t* maxs,uint32_t* history,int32_t* residual,int twice){
    for(int i=0;i<count;i++){
        unsigned x=i+first;
        int k=(__builtin_clz(x)-10)/2;
        int64_t t=(int64_t(x)*9)<<(p-24+2*k);
        int64_t y=int64_t(3)<<(ybits-1);
        uint32_t h=0;
        for(int z=0;z<n;z++){
            int j=js[z];
            int b=t<=cuts[z],s=2*b-1;
            int64_t bias=int64_t(1)<<(j-1);
            h=2*h+b;
            if(twice){
                t+=(s*t+bias)>>j;
                t+=(s*t+bias)>>j;
            }else{
                t+=(2*s*t+(t>>j)+bias)>>j;
            }
            y+=(s*y+bias)>>j;
            mins[z]=std::min(mins[z],t);
            maxs[z]=std::max(maxs[z],t);
        }
        out[i]=uint64_t(y)<<(64-11-ybits+k);
        history[i]=h;
        residual[i]=int32_t(t-(int64_t(1)<<p));
    }
}
