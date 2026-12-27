// g++ -O3 -std=c++17 -shared run.cpp -o run.dll
#include <cstdint>
#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
API int64_t evaldigits(int p,int n,int init,int r,int size,int xstart,const int32_t* a,const int32_t* delta,uint64_t* out){
    int64_t wraps=0;
    const int32_t* table[32];
    int shifts[32];
    for(int i=0;i<n-1;i++){
        table[i]=delta;
        const int bits=a[i]<0?-a[i]-1:a[i];
        shifts[i]=i-bits;
        delta+=(1<<bits);
    }
    for(int i=0;i<size;i++){
        unsigned x=i+xstart;
        int k=(__builtin_clz(x)-10)/2;
        int w=init-((x*r)<<(p-24+2*k));
        int h=0;
        for(int j=0;j<n-1;j++){
            int b=w>=0;
            if(a[j]<0){
                int dv=table[j][h>>shifts[j]];
                w+=(1-2*b)*dv;
                h=h*2+b;
            }else{
                h=h*2+b;
                w+=table[j][h];
            }
            int lim=1<<(p-j-1);
            int next=((w+lim)&(2*lim-1))-lim;
            wraps+=next!=w;
            w=next;
        }
        h=h*2+(w>=0);
        out[i]=(uint64_t)(((1<<n)+h)*2+1)<<(64-11-n-1+k);
    }
    return wraps;
}
