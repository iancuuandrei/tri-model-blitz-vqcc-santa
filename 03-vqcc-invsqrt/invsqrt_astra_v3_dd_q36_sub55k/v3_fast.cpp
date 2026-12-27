// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
static inline int wrap(int x,int n){int h=1<<(n-1);return ((x+h)&(h*2-1))-h;}
static inline int dd(int d,int delta,int F,int T) {
    int u=delta*(1<<F), bits=u<0;
    for(int j=1;j<=18;++j) {
        const int shift=T-j+F, s=u<0;
        int w=shift>=0?d<<shift:d>>(-shift);
        if(shift==-1)w+=s;
        else if(shift<-1) w+=(d>>(-shift-2+s))&1;
        u=wrap(u-(1-2*s)*w, T+10-j+F);
        bits=bits*2+(u<0);
    }
    return bits;
}
extern "C" void front(int n, int F,int8_t *ks, int32_t *qs,int32_t *ds,int32_t *ps){
    for(int x=1;x<=n;x++){
        int k=0,t=x;while(t<(1<<20)){t*=4;++k;}
        int q=128;for(int z=64;z;z>>=1)if((q+z)*(q+z)<=(t>>6))q+=z;
        const int d=2*q+1;
        int D=wrap(dd(d,t-16*d*d,F,6)^(1<<18)^(k==8||k==9),19);
        int P=wrap(dd(d,D,1,9)^((1<<18)-1),19);
        ks[x-1]=k;qs[x-1]=q;ds[x-1]=D;ps[x-1]=P;
    }
}
extern "C" void route(int n,const int8_t *ks,const int32_t* qs,const int32_t *us,int64_t* ws,int32_t* ys){
    for(int i=0;i<n;++i){
        int k=ks[i],d=2*qs[i]+1,V=(1<<27)+us[i],yr=0;
        // Exact rows all the way through t=0.  Their collected signs are complemented quotient digits.
        int p=V/d;
        int Y=(~p)&((1<<19)-1);
        V-=d*(p|1);
        for(int j=1;j<=7;++j){
            int s=V<0, b=j==7;
            if(j==2)yr=s;
            int d1=(d>>(j-1))&1,d2=j>1?(d>>(j-2))&1:0;
            int cin=j==1?s:j==2?1-s:j<=4?(s==yr?d2:d1):j==5?(d1|(s^yr^d2)):j==6?d1:(d>>7)&1;
            V=wrap(V-(1-2*s)*((d>>(j+b))+cin)*(1<<b),10-j);
            Y=Y*2+(V<0);
        }
        ys[i]=Y;
        int64_t W=((int64_t(Y)-(1LL<<26))<<k)&((1LL<<36)-1);
        for(int pos=0;pos<k;++pos){
            int w=36-pos,j=w%4,g=(w-12)/4,t=(k+j)/4;
            int lane=j<2?(g==6?6:g==5?5+(t&1):g+t):(g+(t&1)+(g<5?(t&2):0))%7;
            int r=lane==6?27:3+4*lane+(k+j)%4;
            W|=int64_t((Y>>(27-r))&1)<<pos;
        }
        ws[i]=W;
    }
}
