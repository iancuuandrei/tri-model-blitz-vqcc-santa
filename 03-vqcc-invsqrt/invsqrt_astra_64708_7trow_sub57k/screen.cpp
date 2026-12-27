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
        int u=p[i]*2+corr[(p[i]+262144)>>shift];
        if(u>=524288||u< -524288)++wrap;
        int y=mainword(q[i]*2+1,std::max(-524288,std::min(524287,u)));
        int64_t z=(int64_t(y)<<k[i]);
        if(mode==1)z|=(y&1)*((1<<k[i])-1);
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
#include "project.hpp"
