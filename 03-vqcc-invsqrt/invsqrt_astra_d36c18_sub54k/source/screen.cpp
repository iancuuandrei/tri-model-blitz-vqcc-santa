// SPDX-License-Identifier: Apache-2.0
// Integer score-chart separation. Native Windows, one worker.
#include <cstdint>
#include <limits>
#include <cmath>
#include <algorithm>
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif
static inline int signword(int x,int n){int b=1<<(n-1);return ((x+b)&(2*b-1))-b;}
static inline int mainword(int d, int u){
    int a=(1<<27)+u;
    int h=a/(2*d);
    int v=a-(2*h+1)*d;
    int y=2*h+(v>=0),ref=0;
    for(int j=1;j<=7;++j){
        int s=v<0, hi=(d>>(j-1))&1, low=(d>>std::max(0,j-2))&1;
        if(j==2)ref=s;
        int c=j==1?s:j==2?1-s:j<5?(s==ref?low:hi):j==5?(hi|(s^ref^low)):j==6?hi:(d>>7)&1;
        int pos=j==7;
        v=signword(v-(1-2*s)*(((d>>(j+pos))+c)<<pos),10-j);
        y=y*2+(v>=0);
    }
    return y;
}
EXPORT int makewords(int n,const int8_t* k,const int16_t* q,const int32_t* p,
                     const int32_t* corr,int shift, int mode, int64_t* w){
    int wrap=0;
    for(int i=0;i<n;++i){
        int u=(p[i]*2+corr[(p[i]+262144)>>shift]) ^ int(k[i]>=9);
        if(u>=524288||u< -524288)++wrap;
        int y=mainword(q[i]*2+1,std::max(-524288,std::min(524287,u)));
        int64_t z=(int64_t(y)<<k[i]);
        if(mode==1)z|=(y&1)*((1<<k[i])-1);
        if(mode==4) z|=(1<<k[i])-1;
        if(mode==5) {
            // Quartet wrap for lower positions from the six grouped rotations.
            for(int j=0;j<k[i];++j){
                int lane=(24-j)&3;
                int digit=24-((lane+k[i])&3);
                int t=j<5?digit-20:digit-16;
                z|=int64_t((y>>t)&1)<<j;
            }
        }
        if(mode==2)z|=z>>26;
        if(mode==3)z|=z>>26&~127LL;
        w[i]=z;
    }
    return wrap;
}
EXPORT int sep(int n,const int64_t* w,const int64_t* error,const int64_t* tol,const int64_t* data,
               int64_t bias, int64_t bound,int64_t* low,int32_t* ids,int64_t* gaps){
    int count=0,worst=0;
    int64_t minv=INT64_MAX;
    for(int i=0;i<n;++i){
        uint64_t z=w[i];
        int64_t delta=data[z&2047]+data[2048+((z>>11)&2047)]+data[4096+((z>>22)&2047)];
        int64_t s=tol[i]-std::abs(error[i]+bias+delta);
        if(s<minv){minv=s;worst=i;}
        if(s<bound){ids[count]=i;gaps[count++]=s;}
    }
    low[0]=minv;low[1]=worst;
    return count;
}

static int divstage(int d,int initial,int top,int cut,int rule,int mid){
    int x=initial*(1<<cut)+mid;
    int a=-(x<0),ref=0;
    for(int t=top;t>top-18;--t){
        int s=x<0;
        int j=-t-cut, op;
        if(j<=0)op=d<<(-j);
        else{
            int lo=(d>>(j-1))&1,prev=(d>>std::max(0,j-2))&1, c;
            if(j==2)ref=s;
            if(rule==2)c=lo;
            else if(j==1)c=s;
            else if(rule==0)c=s?lo:prev;
            else if(rule==1)c=j==2?1-s:j<=7?(s==ref?prev:lo):lo;
            else c=j==2?1-s:j<=4?(s==ref?prev:lo):lo;
            op=(d>>j)+c;
        }
        x=signword(x-(1-2*s)*op,10-j);
        a=2*a+(x>=0);
    }
    return a;
}
EXPORT void frontend(int n,int8_t* k,int16_t* q,int32_t* p,int rule,int mid){
    for(int i=0;i<n;++i){
        int x=i+1,cl=0;
        while(x<1048576){x*=4;cl++;}
        int v=int(std::sqrt(double(x)))>>3,d=2*v+1;
        int a=divstage(d,x-16*d*d,5,5,rule,0);
        k[i]=cl;q[i]=v;
        p[i]=divstage(d,(~a)^(cl==8||cl==9),8,1,rule,mid);
    }
}
