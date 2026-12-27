// SPDX-License-Identifier: Apache-2.0
// Integer non-restoring continuation and divider rounding sweeps.
#include "screen.cpp"
EXPORT int prepare(int n,const int8_t* k,const int16_t* q,int* out){
 for(int i=0;i<n;++i){
  int Q=q[i],d=Q*2+1;
  int delta=((i+1)<<(k[i]*2))-16*d*d;
  int r=delta*32,b=Q;
  int ss=0;
  for(int j=1;j<=6;++j){
   int neg=r<0;
   ss=ss*2+neg;
   b=2*b+1-neg;
   int p=j==1?2:j==2?0:j==3?1:j==4?0:j==5?-2:-3;
   int val=b<<(j<=5?11-2*j:0);
   int top=j<=5?val>>(p+5):val>>(p+6);
   int cin=j<3?0:j==6?neg:val>>(p+4)&1;
   if(j<=2)top+=1+2*neg;
   if(j==5)r+=((1^(ss>>1)^(ss>>2))&1)*16+8;
   if(j==6)r+=((1^(ss>>1)^(ss>>2))&1)*4;
   r=signword(r-(1-2*neg)*((top+cin)<<(p+5)),20-j);
  }
  r+=((ss^(ss>>2))&1)*2+((ss^(ss>>1))&1);
  out[i]=(r+8192)*64+ss;
 }
 return 0;
}
static inline int D1(int a,int Q,unsigned int mask){
 int s=a&63,r=(a>>6)-8192;
 int b=Q*64+63-s;
 int ref=s&1;
 for(int j=7;j<=17;++j){
  int neg=r<0;
  s=2*s+neg;
  b=2*b+1-neg;
  int w=b>>(2*j-13);
  int cin=(j==17 || (mask>>(j-7)&1)) ? (w>>1&1): ((neg^ref)?(w>>1&1):(w&1));
  r=signword(r-(1-2*neg)*((w>>2)+cin),20-j);
 }
 return signword((s*2+(r<0))^(1<<17),18);
}
static inline int D2(int D,int Q,unsigned int mask,int nofrac){
 int d=2*Q+1;
 int r=2*D, s=0;
 for(int j=1;j<=18;++j){
  int neg=r<0;
  s=2*s+neg;
  int h=j<=9?1:0;
  int op;
  if(j<=9)op=d<<(10-j);
  else if(j==10)op=((d>>1)+neg)*2;
  else if(j==11)op=((d>>2)+(Q&1))*2;
  else {
   if(j==12 && !nofrac)r+=((s>>1)^Q)&1;
   int b=j-10+nofrac;
   int cin=(d>>(b-((mask>>(j-12)&1)||neg?1:2)))&1;
   op=((d>>b)+cin)<<nofrac;
  }
  r=signword(r-(1-2*neg)*op,(j==1?19:20-j));
 }
 return signword((2*s+(r<0))^((1<<18)-1),19);
}
EXPORT void divs(int n,const int* a,const int16_t* q,int* p,int* D,int m1,int m2,int nofrac){
 for(int i=0;i<n;i++){
  if(m1>=0)D[i]=D1(a[i],q[i],m1);
  p[i]=D2(D[i],q[i],m2,nofrac);
 }
}

