// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <vector>
#include <cstdio>
using ll=long long;
constexpr int N=3133452;
extern "C" {
int wrap(int x,int b){return ((x+(1<<(b-1)))&((1<<b)-1))-(1<<(b-1));}
int divv(int d,int m,int a,int top,int cut,int rows,int add,int mode){
 int r=a*(1<<cut)+add,y=-(r<0),ref=0;
 for(int t=top;t>top-rows;t--){
  int s=r<0,j=-cut-t,z=d;
  if(j<=0)z=d<<(-j);
  else{
   int c=(d>>(j-1))&1;
   if(mode&&j==1)c=s;
   else if(mode&&j==2){ref=s;c=1-s;}
   else if(mode&&j>=3&&j<=mode&&s==ref)c=(d>>(j-2))&1;
   z=(d>>j)+c;
  }
  r=wrap(r-(1-2*s)*z,m+3-j);
  y=2*y+(r>=0);
 }
 return y;
}
int cont(int d,int m,int a,int f,int rows,int mode){
 int u=a,t=d,y=-(u<0),ref=0;
 for(int j=1;j<=rows;j++){
  int s=u<0,e=f+2*(9-m-j),z=4*t+1-2*s;
  if(e<0){
   int b=-e,carry=(z>>(b-1))&1;
   if(mode&&b>=4){
    if(b<=5){ref=s;carry=s;}
    else if(s==ref && j<rows)carry=(z>>(b-2))&1;
   }
   z=(z>>b)+carry;
  }else z<<=e;
  u=wrap(u-(1-2*s)*z,22-m+f-j);
  y=2*y+(u>=0);t=2*t+1-2*s;
 }
 return y;
}
void make(int m,int cr,int f1,int b1,int f2,int b2,int mode1,int mode2,int* p,int* d0,int* k0){
 for(int i=0;i<N;i++){
  int n=i+1,k=0;while(n<(1<<20)){n*=4;k++;}
  int d=2*(int)sqrt(n>>(20-2*m))+1, sc=(m==10?2:0),r=(n<<sc)-((d*d)<<(18-2*m+sc));
  d0[i]=d;k0[i]=k;
  int a=cr?cont(d,m,r*(1<<(f1-sc)),f1,b1-2,mode1):divv(d,m,r,19-2*m+sc,f1-sc,b1-1,0,mode1);
  p[i]=divv(d,m,~a,b1-m-4,f2,b2-1,1<<(f2-1),mode2);
 }
}
void calc(int m,int a,int mode,int h,int shift,int* tab,int* p,int* d0,int* k0,int* u,int* y,int* rest,ll* mask,ll* err){
 for(int i=0;i<N;i++){
  int d=d0[i],k=k0[i];
  int x=p[i]*(1<<h),U=x+tab[x>>shift];u[i]=U;
  int V=(1<<a)+U, q=V/(d*2), r=V-(2*q+1)*d;
  int z=2*q+(r>=0),ref=0;
  for(int j=1;j<=27+m-a;j++){
   int s=r<0,c=(d>>(j-1))&1;
   if(mode&&j==1)c=s;
   else if(mode&&j==2){ref=s;c=1-s;}
   else if(mode&&j>=3&&j<=mode&&s==ref)c=(d>>(j-2))&1;
   r=wrap(r-(1-2*s)*((d>>j)+c),m+3-j);
   z=2*z+(r>=0);
  }
  y[i]=z;rest[i]=r;
  ll w=ll(z)<<k;
  for (int j=0;j<k;j++)
     w|=ll((z>>((j&~3)+((j-k)&3)))&1)<<j;
  for(int r=0;r<=1;r++)if(((k+3-r)>>2)==3){
     w &= ~((1ll<<(4+r))|(1ll<<(8+r)));
     w |= ll((z>>((r-k)&3))&1)<<(4+r);
  }
  mask[i]=w; err[i]+=uint64_t(w)<<28;
 }
}
ll slack(ll* mask,ll* err,ll* tol,ll* table,ll bias,ll* cuts,int cnt,int* arg){
 ll low=1ll<<60;
 int step=(N+cnt-1)/cnt;
 for(int j=0;j<cnt;j++){
  ll best=1ll<<60;int pt=-1;
  for(int i=j*step;i<std::min(N,(j+1)*step);i++){
   ll w=mask[i],v=err[i]+bias+table[w&2047]+table[2048+((w>>11)&2047)]+table[4096+((w>>22)&2047)];
   ll x=tol[i]-std::abs(v);
   if(x<best){best=x;pt=i;}
  }
  cuts[j]=pt;
  if(best<low){low=best;*arg=pt;}
 }
 return low;
}
}
