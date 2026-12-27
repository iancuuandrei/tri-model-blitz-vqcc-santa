// Centered prefix with a single biased entry into the all-affine suffix.
#include <cstdint>
#include <algorithm>
#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
API int64_t replay_affine(int p,int n,int first,int count,const int32_t* js,const int64_t* cuts,uint64_t* out,int begin,int bias,int extra){
    int64_t wrap=0;
    for(int i=0;i<count;i++){
        unsigned x=i+first;
        int k=(__builtin_clz(x)-10)/2;
        int64_t t=(int64_t(x)*9)<<(p-24+2*k);
        int64_t y=int64_t(3)<<39;
        int64_t v=0;
        for(int z=0;z<n;z++){
            int j=js[z];
            int b;
            int64_t half=int64_t(1)<<(j-1);
            if(j<begin){
                b=t<=cuts[z];
                t+=(2*(2*b-1)*t+(t>>j)+half)>>j;
            }else{
                int width=p+3-z+extra;
                if(j==begin&&js[z-1]!=j)v=t-(int64_t(1)<<p)-1-bias;
                b=v<0;
                v+=(2*b-1)*(int64_t(1)<<(p+1-j));
                int64_t lim=int64_t(1)<<(width-2);
                int64_t real=((v+lim)&(2*lim-1))-lim;
                // The very last update does not affect a digit.
                wrap+=real!=v && z+1<n;
                v=real;
            }
            y+=((2*b-1)*y+half)>>j;
        }
        out[i]=uint64_t(y)<<(64-11-40+k);
    }
    return wrap;
}
