// Independent check of every admissible local perturbation using a fixed set of phases.
#include <cstdint>
#include <cstdlib>
#include <algorithm>
using ll=long long;
using u64=unsigned long long;
extern "C" __declspec(dllexport) void tally(int len, ll* data, ll* table, ll* margin, ll* worst, int* invalid, int* count) {
  constexpr int STRIDE=41;
  for (int l=0;l<len;l++) {
    auto t=data+8*l;
    int x=t[0], k=t[1], q=t[2], p=t[3], d=2*q+1;
    u64 ref=t[4]; ll tol=t[5]; int h0=t[6]; int h661=t[7];
    int cell=(p+262144)>>6;
    count[cell]++;
    for(int h=h0-20;h<=h0+20;h++){
      int key=cell*STRIDE+h-h0+20;
      int u=2*p+h;
      int v=(1<<27)+u;
      int y=(v/(2*d))*2;
      v-=(y+1)*d;
      y+=v>=0;
      int old=0;
      for(int i=1;i<=7;i++){
        int s=v<0;
        if(i==2)old=s;
        int a=(d>>(i-1))&1,b=(d>>std::max(0,i-2))&1;
        int c=i==1?s:i==2?1-s:i==3?(s==old?b:a):i<=6?a:(d>>7)&1;
        int low=i==7;
        v-=(1-2*s)*(((d>>(i+low))+c)<<low);
        int half=1<<(9-i);
        v=((v+half)&(2*half-1))-half;
        y=2*y+(v>=0);
      }
      if(y < (1<<25)|| y >= (1<<26) || u<-(1<<19)||u>=(1<<19)|| ((u^p)<0)) invalid[key]++;
      u64 w=(u64)y<<k;
      for(int j=0;j<k;j++)
        w|=((y>>((j&~3)+((j-k)&3)))&1)<<j;
      for(int j=0;j<2;j++) if(((k+3-j)>>2)==3) {
        for(int g:{4,8}) w=(w&~(1ULL<<(g+j)))|(((y>>((j-k)&3))&1)<<(g+j));
      }
      int kc=std::min(k,7);
      w=(w&~1ULL)|((y^kc^(kc>>1))&1);
      u64 phase=w<<28;
      for(int j=0;j<5;j++)phase+=table[j*256+((w>>(8*j))&255)];
      ll slack=tol-std::llabs((ll)(phase-ref));
      if(slack<margin[key]){ margin[key]=slack;worst[key]=x; }
      if(h==h661 && (slack<=0 || invalid[key])) count[8192]++;
    }
  }
}
