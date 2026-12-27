// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cmath>
#include <algorithm>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
using ll=int64_t;
inline int wd(int r,int t){return ((r+t)&(2*t-1))-t;}
inline int taper(int d,int m,int a,int rows,int rule,int &r){
 int h=(a+10000*(2*d))/(2*d)-10000;
 r=a-(2*h+1)*d;
 int y=2*h+(r>=0),ref=0;
 for(int j=1;j<=rows;j++){
  int s=r<0, hi=d>>(j-1)&1, lo=d>>std::max(0,j-2)&1;
  if(j==1)ref=s;
  int c=rule==9||j>=rule&&rule>=2 ? hi:j==1?s:j==2?1-s:s==ref?hi:lo;
  r=wd(r-(1-2*s)*((d>>j)+c),1<<(m+2-j));
  y=2*y+(r>=0);
 }
 return y;
}
API void dd(int n,int m,int neg,int rule,int f1,int f2,int off,int8_t*k,int16_t*d,int*p){
 for(int i=0;i<n;++i){
  int x=i+1,u=0;
  while(x<(1<<20)){x*=4;u++;}
  k[i]=u;
  int v=2*int(sqrt(x>>(20-2*m)))+1;
  d[i]=v;
  int a=x-(v*v<<(18-2*m)),r;
  int z=taper(v,m,(neg?-a:a)*(1<<f1),5+m-f1,rule,r);
  if(!neg)z=~z;
  p[i]=taper(v,m,z*(1<<f2)+off,m+2-f2,rule,r);
 }
}
API int stage(int n,int m,int rule,int L,int8_t*k,int16_t*d,int*p,int*H,int code,int pre,ll*w){
 int bad=0;
 for(int i=0;i<n;++i){
  int z=k[i]>7?((code>>(2*(k[i]-8)))&3):0;
  int q=p[i]^(pre?z:0);
  int u=(2*q+H[(q>>(L-1))+(1<<(26-m-L))])^(pre?0:z);
  u^=__builtin_parity(unsigned(u>>L)&(unsigned(code)>>6))^((code>>29)&1);
  if(u>=1<<(26-m)||u< -(1<<(26-m))){++bad;continue;}
  int r,y=taper(d[i],m,(1<<27)+u,m,rule,r);
  if(y<(1<<25)||y>=(1<<26))++bad;
  ll a=ll(y)<<k[i];
  for(int j=0;j<k[i];j++)a|=ll((y>>((j&~3)+((j-k[i])&3)))&1)<<j;
  for(int j=0;j<2;j++)if((k[i]+3-j)>>2==3){
   a&=~(ll(17)<<(j+4));a|=ll(y>>((j-k[i])&3)&1)<<(j+4);
  }
  w[i]=a;
 }
 return bad;
}
API ll cuts(int n,ll*w,ll*err,ll*tol,ll*table,ll*low,int *ids,int count){
 ll best=INT64_MAX;
 int step=(n+count-1)/count;
 for(int j=0;j<count;++j){
  ll b=INT64_MAX;int idx=-1;
  for(int i=j*step;i<std::min(n,(j+1)*step);i++){
   ll a=w[i];ll z=tol[i]-std::abs(err[i]+table[a&2047]+table[2048+((a>>11)&2047)]+table[4096+((a>>22)&2047)]);
   if(z<b){b=z;idx=i;}
  }
  low[j]=b;ids[j]=idx;if(b<best)best=b;
 }
 return best;
}
