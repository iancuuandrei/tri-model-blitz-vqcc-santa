// SPDX-License-Identifier: Apache-2.0
// Integer word generator for Astra 70. All signed right shifts are arithmetic.
#include <cstdint>
#include <cmath>
#include <algorithm>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
using ll=long long;
using u64=uint64_t;
constexpr int MAXX=3133452;
static inline ll fd(ll z,ll d){return z>=0 ? z/d : -1-((-1-z)/d);}
static inline ll rounddiv(ll z,ll d){return fd(z+d/2,d);}
static inline ll sqr(ll x){return x*x;}
static inline ll exactroot(ll n){ll h=ll(std::sqrt(double(n)));while(h*h>n)--h;while((h+1)*(h+1)<=n)++h;return h;}
static inline int sgnwrap(int x,int n){int b=1<<(n-1);return ((x+b)&(2*b-1))-b;}
static inline ll obs(int y,int k){
 ll w=ll(y)<<k;
 for(int j=0;j<k;j++)w|=ll((y>>((j&~3)+((j-k)&3)))&1)<<j;
 for(int r=0;r<2;r++)if(((k+3-r)>>2)==3)for(int g=1;g<=2;g++){
  int j=4*g+r,alt=g==1?(y>>((r-k)&3))&1:(y>>23)&1;
  w=(w&~(1LL<<j))|(ll(alt)<<j);
 }
 return w^((k>>1)&1);
}
static inline int mainword(int d, int u,int m,int tail){
 int a=(1<<27)+u;
 if(!tail)return (ll(a)<<m)/d;
 int h=a/(2*d),v=a-(2*h+1)*d,y=2*h+(v>=0),ref=0;
 for(int j=1;j<=m;j++){
  int s=v<0, hi=(d>>(j-1))&1, low=(d>>std::max(0,j-2))&1;
  if(j==2)ref=s;
  int p=0, c=j==1?s:j==2?1-s:j<5?(s==ref?low:hi):j==5?(hi|(s^ref^low)):hi;
  if(tail==2)c=j==1?s:hi;
  if(tail==3)c=hi;
  if(tail==4)c=j==1?s:j==2?1-s:(s==ref?low:hi);
  if(tail==5&&j==m){p=1;c=(d>>m)&1;}
  if(tail==6&&j>5)c=s?hi:low;
  if(tail==7&&j>=3)c=s?hi:low;
  v=sgnwrap(v-(1-2*s)*(((d>>(j+p))+c)<<p),m+3-j);
  y=y*2+(v>=0);
 }
 return y;
}
// A signed W-bit numerator. Shift span chosen so the post-row width shrinks by one.
static inline int nr(int val,int W,int div,int dw,int g,int out,int rule,int neg){
 int r=val*(1<<g),result=0,ref=0;
 for(int j=0;j<out;j++){
  int s=r<0;
  result=2*result+(j==0?(s^neg):1^s^neg);
  if(j+1==out)break;
  int l=W-dw-2+g-j;
  int t;
  if(l>=0)t=div<<l;
  else {
   int a=(div>>(-l-1))&1,b=l==-1?0:(div>>(-l-2))&1;
   if(l==-1)ref=s;
   int c=rule==0?a:rule==1?(l==-1?s:a):rule==2?(l==-1?s:(s?a:b)):rule==3?(l==-1?s:l==-2?1-s:(s==ref?b:a)):rule==4?(l==-1?s:l==-2?1-s:a):rule==5?(l==-1?s:(s==ref?b:a)):rule==6?(l==-1?s:l==-2?a:(s?a:b)):rule==7?(l==-1?s:l==-2?a:(s?b:a)):a;
   if(rule==8)c=l==-1?s:l==-2?1-s:s?a:b;
   t=(div>>(-l))+c;
  }
  r=sgnwrap(r-(1-2*s)*t,W+g-j-1);
 }
 return sgnwrap(result,out);
}
static inline int cont(int a,int delta,int m,int f,int g,int rule){
 // State represented by the bits of a+w_1*e_1+... in units 2^-f.
 const int L=f+9-m+1;
 int r=delta*(1<<g),z=0,ref=0;
 ll B=ll(a)<<f;
 for(int j=0;j<L;j++){
  int s=r<0;
  z=2*z+(j==0?1-s:s);
  if(j+1==L)break;
  ll w=1LL<<(L-2-j);
  ll T=(2*B+(1-2*s)*w)*w;
  int sh=2*f-g;
  int add=(T+(1LL<<(sh-1)))>>sh;
  int l=(L-2-j)-f,ex=2*l+g;
  if(ex<0){
   int aa=(B>>(f-l-2-g))&1,bb=(B>>(f-l-3-g))&1;
   if(ex==-1||ex==-2) ref=s;
   if(rule){
    int c=rule==1?aa:rule==2?s:rule==3?(s==ref?bb:aa):rule==4?(s?aa:bb):rule==5?(s?bb:aa):rule==6?(s==ref?aa:bb):aa;
    if(ex==-1||ex==-2)c=aa;
    else if(ex==-3||ex==-4){c=s;ref=s;}
    add=int((2*B*w)>>sh)+c;
   }
  }
  B+=(1-2*s)*w;
  r=sgnwrap(r-(1-2*s)*add,22-m+g-j-1);
 }
 return sgnwrap(z,L);
}
static int sqtable[2048][24];
static int sqval(int d,int m,int sh,int rule){
 int K=(1<<(m+2))-1;
 int a=sh>0?(K*K+(1<<(sh-1)))>>sh:(K*K)<<(-sh);
 int n=0;
 for(int i=1;i<m+2;i++)for(int j=0;j<std::min(i,m);j++){
  int x=((i>=m?1:(d>>(i+1))&1)^((d>>(j+1))&1));
  int e=i+j+2-sh;
  if(e>=0)a-=x<<e;
  else if(e==-1){
   if(rule==1||(rule==2&&(i&1))||(rule==3&&!(i&1))||(rule==4&&i>=m)||(rule==5&&i<m))a-=x;
   n++;
  }
 }
 if(rule==6)a-=(n+1)/2;
 return a;
}
struct Spec {
 int m,dd,mode,bins,depth,f,g1,g2,r1,r2,ho,B,bias,tail,route,sat;
};
static inline int correction(int p,int dd,int ho,int B,int bias,int m){
 if(ho==0)return 2*p+bias;
 if(ho==7)return 2*p+rounddiv((dd?3:2)*sqr(p)+ll(3)*p*(1<<8),1LL<<26)+bias;
 if(ho==1)return 2*p+rounddiv((dd?3:2)*sqr(p),1LL<<26)+bias;
 ll ph=(p>>B),pm=(ph<<B)+(1<<(B-1));
 int h=rounddiv((dd?3:2)*sqr(pm),1LL<<27);
 int mask=(1<<B)-1;
  if(ho>=10){
  int w=26-m,keep=ho%10,lim=2*w-26;
  int val=0;
  for(int v=0;v<=dd;v++)for(int i=1;i<=w-B;i++)for(int j=i+1;j<=w-B;j++){
   int e=lim-i-j+keep-v;
   if(e<0)break;
   int x=(i==1?p<0:1-((p>>(w-i))&1))^(1-((p>>(w-j))&1));
   val+=x<<e;
  }
  int top=(1<<(2*w-28))*(dd?3:2)/2;
  int slope=ho>=20?(p>>(w-2))*(ho/10-1):0; h=((top<<keep)+bias+slope-val)>>keep;
  int a=(p&((1<<B)-1))+h;
  return 2*(p+h)+((a>>B)&1);
 }
 if(ho>=4){
  int w=26-m,lim=2*(w-1)+2-26;
  int keep=ho-4;
  int val=0;
  for(int i=1;i<=w-B;i++)for(int j=i+1;j<=w-B;j++){
   int e=lim-i-j+keep;
   if(e<0)break;
   int x=(i==1?p<0:1-((p>>(w-i))&1))^(1-((p>>(w-j))&1));
   val+=x<<e;
  }
  int top=(1<<(w-1))-(1<<(B-1));
  h=(int(rounddiv(sqr(top)<<keep,1LL<<26))-val);
  if(dd)h=(3*h+1)>>1;
  h=(h+(keep?(1<<(keep-1)):0))>>keep;
 }
 int a=(p&mask)+h;
 return 2*(p+h)+((ho==3?ph:a>>B)&1)+bias;
}
static inline int calculate(const Spec &c,int n,int &d,int &D,int &p,int &u){
 int m=c.m,dd=c.dd,b=9-m,scale=1<<b;
 int q=exactroot(n)>>(b+1);
 if(c.bins){ // optimal point on the fixed odd-center grid, choose smaller |z|
  for(int i=std::max(1<<m,q-1);i<=std::min((2<<m)-2,q);i++){
   ll a=(2*i+1)*scale,h=a+2*scale;
   bool lo=dd?ll(n)*(a*a+h*h)<=2*a*a*h*h : ll(n)*sqr(a+h)<=4*a*a*h*h;
   if(lo){q=i;break;}q=i+1;
  }
 }
 d=2*q+1;
 int a=d*scale,delta=n-a*a,pw=26-m;
 int f=c.f;D=0;
 if(c.mode==0||c.mode==1||c.mode==2||c.mode==3){
  // Ideal normalized correction, or D divided by compressed/static proxy a'.
  int dc=d;
  if(c.mode==1)dc=3<<m;
  if(c.mode==2){int shift=m+1-c.depth;dc=(d>>shift<<shift)+(1<<(shift-1));}
  int ac=dc*scale;
  if(dd)p=rounddiv(-ll(delta)*(1ll<<25),ll(a)*ac);
  else {
   // ceil(sqrt(n)*2^26/ac - 1/2), using 128-bit comparisons.
   using I=__int128;
   ll z=ll((double(a)-sqrt(double(n)))*(1<<26)/ac+0.5);
   auto at_least=[&](ll v){ll x=(ll(a)<<27)-(2*v-1)*ac;return I(x)*x>=(I(n)<<54);};
   while(!at_least(z))--z;
   while(at_least(z+1))++z;
   p=int(z);
  }
  if(c.mode==3){int width=pw-1-c.depth;
   if(width>0)p=(p>>width<<width)+(1<<(width-1));}
 } else if(c.mode==4){
  D=dd?nr(delta,23-m,d,m+2,c.g1,f+b+2,c.r1,1):cont(a,delta,m,f,c.g1,c.r1);
  p=nr(D,f+b+2,d,m+2,c.g2,pw,c.r2,0);
 } else if(c.mode==5){
  int den=d*d;
  if(c.depth>0){int k=2*m+4-c.depth;den=((den>>k)<<k)+(1<<(k-1));}
  p=nr(delta,23-m,den,2*m+4,c.g1,pw,c.r1,1);
  } else if(c.mode==7){
  D=cont(a,delta,m,f,c.g1,c.r1);
  p=u=0;
  ll div=(ll(a)<<(f+1))-2*D-1;
  return (1LL<<(37+f))/div;
 } else if(c.mode==6){
  int w=23-m+c.g1;
  int r=delta*(1<<c.g1),z=0;
  for(int j=0;j<pw;j++){
   int s=r<0;
   z=2*z+(j==0?!s:s);
   if(j+1<pw)r=sgnwrap(r-(1-2*s)*sqtable[d][j],w-j-1);
  }
  p=sgnwrap(z,pw);
 } else {p=0;}
 u=correction(p,dd,c.ho,c.B,c.bias,m);
 int y=mainword(d,u,m,c.tail);
 if(c.sat)y=std::min(std::max(y,1<<25),(1<<26)-1);
 return y;
}
API void words(const Spec* sp,int count,const int* xs,ll* w,ll* err,const u64* tar,int* traces,ll *stats){
  const Spec c=*sp;
 if(c.mode==6)for(int d=(2<<c.m)+1;d<(4<<c.m);d+=2)for(int j=0;j<25-c.m;j++){
  int sh=2*c.m+4+2-(23-c.m+c.g1)+j;
  sqtable[d][j]=sqval(d,c.m,sh,c.r1);
 }
 int umin=1<<30,umax=-umin,pmin=umin,pmax=-umin,rng=0,neg=0,over=0;
 for(int i=0;i<count;i++){
  int x=xs?xs[i]:i+1, k=0,n=x;
  while(n<(1<<20)){n<<=2;k++;}
  int ofs=0;
  if(c.route){
   if(x<=3){int a[]={0,4194301,1527887,1600561};k=8;n=a[x];ofs=x==1?7:x==2?4:3;}
   if(c.route==2&&x>3&&k>=8)n+=k==9?2:1;
  }
  int d,D,p,u;
  int y=calculate(c,n,d,D,p,u);
    if(c.route>=3&&k>=8){
   u^=(k==8?1:2);
   y=mainword(d,u,c.m,c.tail);
  }
  if(y<(1<<25)||y>=(1<<26))rng++;
  umin=std::min(umin,u);umax=std::max(umax,u);pmin=std::min(pmin,p);pmax=std::max(pmax,p);
  if((u^p)<0)neg++;
  if(u<-(1<<(27-c.m-1))||u>=(1<<(27-c.m-1)))over++;
  ll z=c.route?obs(y,k):ll(y)<<k;
  w[i]=z;
  if(err)err[i]=ll((u64(z)<<28)+(u64(ofs)<<61)-tar[i]);
  if(traces){int *t=traces+8*i;t[0]=k;t[1]=n;t[2]=d;t[3]=D;t[4]=p;t[5]=u;t[6]=y;t[7]=ofs;}
 }
 stats[0]=rng;stats[1]=umin;stats[2]=umax;stats[3]=pmin;stats[4]=pmax;stats[5]=neg;stats[6]=over;
}
#include "kit/screen.cpp"






