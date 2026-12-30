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

EXPORT void intervals(int n, const int8_t* k, const int16_t* q, const int32_t* p,
 const uint64_t* target,const int64_t* tol,const int64_t* table,const int32_t* reg,
 int shift,int mode,int drop,int64_t* scores) {
 for(int i=0;i<n;++i){
  int idx=(p[i]+262144)>>shift;
  int p0=2*p[i]+reg[idx];
  for(int off=-7;off<=7;++off){
   int u=(p0+off)^(k[i]>=9);
   int64_t s=-(1LL<<60);
   if(u>=-524288 && u<524288){
    int y=mainword(q[i]*2+1,u);
    uint64_t z=(uint64_t(y)<<k[i]);
    if(mode==4) z|=(1<<k[i])-1;
    if(mode==1) z|=(y&1)*((1<<k[i])-1);
    if(drop)z&=~1ULL;
    int64_t delta=table[z&2047]+table[2048+((z>>11)&2047)]+table[4096+((z>>22)&2047)];
    s=tol[i]-std::abs(int64_t((z<<28)-target[i])+delta);
   }
   auto &cell=scores[15*idx+off+7];cell=std::min(s,cell);
  }
 }
}
