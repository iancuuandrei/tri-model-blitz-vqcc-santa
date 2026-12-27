// SPDX-License-Identifier: Apache-2.0
#include "explore.cpp"
// Prefix B = 64q + b1...b6. The rest of the root uses only B.
static inline int cont(int B,int V,int mask,int alt){
 int y=B&63;
 for(int j=7;j<=17;++j){
  int s=V<0;
  int i=j-7;
  int a=(B>>i)&1,b=(B>>(i+1))&1,ref=(B&1)^1;
  int h=j==17?b:((mask>>i)&1)?((alt>>i)&1?a:b):(s==ref?a:b);
  V=signword(V+(2*s-1)*((B>>(i+2))+h),20-j);
  y=(y<<1)|(1-s);
 }
 return signword(~((y<<1)|(V>=0))^(1<<17),18);
}
static inline int d2(int q,int D){
 int d=q*2+1;
 int h=D>>31;
 int v=D;
 for(int j=1;j<=9;j++){
   v=signword(v+((v<0)?1:-1)*(d<<(9-j)),19-j);
   h=2*h+(v>=0);
 }
 int s=v<0;
 v=signword(v+(2*s-1)*(q+s),9);h=2*h+(v>=0);
 s=v<0;int ext=s^(q&1);
 v=signword(v+(2*s-1)*((q>>1)+(q&1)),8);h=2*h+(v>=0);
 v=2*v+ext;
 for(int j=12;j<=18;j++){
    s=v<0;
    int a=(d>>(j-12+s))&1;
    v=signword(v+(2*s-1)*((d>>(j-10))+a),20-j);h=2*h+(v>=0);
 }
 return h;
}
static inline int64_t actual_obs(int y,int k){
 int64_t z=obs(y,k,0);
 if(k==9)z|=int64_t(y>>23&1)<<8;
 return z;
}
EXPORT int makecoarse(int n,const int8_t *k,const int16_t *B,const int16_t *V,const int32_t *corr,const int32_t *D0,const int32_t *q0,int mask,int alt,int parity,int64_t *w,int32_t *pout,int32_t *dout,int32_t *uout){
 int fails=0;
 for(int i=0;i<n;++i){
  int q=B[i]>>6;
  int D=cont(B[i],V[i],mask,alt);
  dout[i]=D;
  if(k[i]>=7){
   if(q0[i]>=0){D=D0[i]; q=q0[i];}
   else D^=k[i]-7;
  }
  int p=d2(q,D);pout[i]=p;
  int u=2*p+corr[(p+262144)>>7];
  u^=__builtin_parity(unsigned((u>>8)&4095|4096)&parity);
  uout[i]=u;
  if(u>=524288||u< -524288||(u^p)<0||p==253056||p==253057||p==253184)++fails;
  int y=mainword(q*2+1,u);
  if(y<(1<<25)||y>=(1<<26))++fails;
  w[i]=actual_obs(y,k[i]);
 }
 return fails;
}
