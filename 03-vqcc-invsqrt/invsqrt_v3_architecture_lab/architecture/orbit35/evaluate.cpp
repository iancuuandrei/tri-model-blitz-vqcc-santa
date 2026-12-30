// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <algorithm>
#include <cstdlib>
using i64 = int64_t;
using u64 = uint64_t;
using u32 = uint32_t;
struct Row {u64 ref; i64 tol; int32_t p; uint8_t q,k; uint16_t pad;};
static_assert(sizeof(Row)==24);
inline int sw(int a,int n){return int32_t(u32(a)<<(32-n))>>(32-n);}
inline u64 ideal(u64 y,int k){
    u64 w=y<<k;
    for(int j=0;j<k;j++)
        w|=((y>>((j&~3)+((j-k)&3)))&1)<<j;
    if(k==9)for(int j:{4,8})w=(w&~(1ULL<<j))|(((y>>3)&1)<<j);
    int kc=std::min(k,7);return (w&~1ULL)|((y^kc^(kc>>1))&1);
}
inline int quot(const Row &a,int u, const u32* taps){
    int q=a.q,d=q*2+1;
    auto r=(1<<27)+u-3*d*(1<<18);
    u32 mix=((q-64)&taps[15])^(u&taps[0]);
    for(int i=17;i>=1;i--){
        r+=(r<0?d:-d)*(1<<i);
        if(i<=14)mix^=r&taps[i];
    }
    u^=__builtin_parity(mix);
    r=u+(1<<27);
    int h=r/(d*2); r-=(h*2+1)*d;
    int y=2*h+(r>=0),ref=0;
    for (int i=1;i<=6;i++){
        int s=r<0;if(i==2)ref=s;
        int b=i==1?s:i==2?!s:((d>>(i==3?(s==ref?1:2):i<6?i-1:6))&1);
        int tail=i==6;r=sw(r-(1-2*s)*(((d>>(i+tail))+b)<<tail),9-i);
        y=y*2+(r>=0);
    }
    return y;
}
extern "C" __declspec(dllexport) void envelope(const Row *rows, int n, const int32_t* g, const u32* taps,const i64* coeff,i64* margins, int rad, int freeze){
    for(int i=0;i<n;i++){
        auto &a=rows[i];int t=a.p>>6;int ix=t+8192;
        for(int j=-rad;j<=rad;j++){
            i64 &bound=margins[ix*(2*rad+1)+(j+rad)];
            int u=(2*(a.p+g[ix]+j))+(t&1);
            if(u>=(1<<20)||u<-(1<<20)|| (j && i<freeze)){bound=-1000000000000LL;continue;}
            int y=quot(a,u,taps);u64 w=ideal(y,a.k);
            u64 val=w<<28;
            for(int k=0;k<33;k++)if((w>>k)&1)val+=coeff[k];
            i64 err=i64(val-a.ref);
            bound=std::min(bound,i64(a.tol-std::abs(err)));
        }
    }
}
