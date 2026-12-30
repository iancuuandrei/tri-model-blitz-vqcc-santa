// SPDX-License-Identifier: Apache-2.0
#define main rounding_grid
#include "calibrate.cc"
#undef main
struct State{
 int v,root,D,org,P;
 unsigned char k,q; signed char oct,pad;
};
static_assert(sizeof(State)==24);
int tap[24];
void cfg(){
   mode=0;bs=27;tail=7;fifth=0;style=1;
   auto f=fopen("scratch/fz_config.bin","rb");assert(f);
   assert(33==fread(delta,8,33,f));assert(4096==fread(h0,4,4096,f));assert(24==fread(tap,4,24,f));fclose(f);
   for(int n=0;n<33;n++)for(int j=0;j<256;j++)if(j>>(n%8)&1)price[n/8][j]+=U(delta[n]);
}
inline int lowbit(int q,int u,int k){
   int v=(tap[0]&1)^(q&tap[1])^(min(k,7)&tap[2])^(u&tap[3]);
   int d=2*q+1,r=(1<<27)+u-3*d*(1<<17);
   v^=r&tap[4];
   for(int t=16;t>=14;t--){
      int s=-(r>=0);
      v^=(r^s)&tap[21-t];
      r+=(1+2*s)*(d<<t);
      v^=(r^(s&0x7fffff))&tap[24-t];
   }
   for(int t=13;t;t--){
      r+=(2*(r<0)-1)*(d<<t);
      v^=r&tap[24-t];
   }
   return __builtin_parity(v);
}
inline int divi2(int q,int D){
   int v=2*D,d=2*q+1,P=-(D<0);
   int prev=0;
   for(int j=1;j<=18;j++){
      int s=(v<0),a;
      if(j<=9)a=d<<(10-j);
      else if(j==10)a=2*(q+s);
      else if(j==11)a=2*((d>>2)+(q&1));
      else {
         if(j==12)v+=prev^(q&1);
         a=(d>>(j-10))+((d>>(j-12+s))&1);
      }
      v=sx(v+(2*s-1)*a,20-j);P=2*P+(v>=0);
      prev=s;
   }
   return P;
}
inline int ext(const State&u,int f,int mode=0){
   int r=u.root;
   int t=(r>>1&1),a=(r>>3&1),b=(r>>2&1);
   int h=((t^a)<<1)+(t^b);
   int start=(u.v+h)>>(5-f);
   if(mode==1)return ((u.v+h)+(1<<(4-f)))>>(5-f);
   if(mode==2)return (u.v>>(5-f))+(a^b);
   if(mode==3)return (u.v>>(5-f))+(a^t^1);
   if(mode==4)return (u.v>>(5-f))+(b^t);
   if(mode==5)return (u.v>>(5-f))+(b^t^1);
   return start;
}
inline int odd(const State &u,int f,int rule,int init=0){
   int r=u.root,v=ext(u,f,init),old=1-(r>>1&1);
   int D=-((r>>6)&1)*64+(~r&63);
   for(int j=7;j<=17;j++){
      int s=v<0,p=j+1-f;
      int a=r>>(p-1)&1,b=r>>(p-2)&1;
      int c=0;
      switch(rule){
      case 0:c=j==17?a:(s==old?b:a);break;
      case 1:c=a;break;
      case 2:c=b;break;
      case 3:c=(s==old?b:a);break;
      case 4:c=(s==old?a:b);break;
      case 5:c=(s?a:b);break;
      case 6:c=(s?b:a);break;
      case 7:c=s;break;
      case 8:c=1^s;break;
      case 9:c=(s^old);break;
      case 10:c=1^(s^old);break;
      case 11:c=(a==b?a:s);break;
      case 12:c=(a==b?a:1^s);break;
      case 13:c=a^b^s;break;
      case 14:c=0;break;
      case 15:c=1;break;
      default:abort();
      }
      v=sx(v+(2*s-1)*((r>>p)+c),15+f-j);
      D=D*2+(v<0);
   }
   return D;
}
struct Info {int f,rule,start,flipped=0,invalid=0,diffD=0,range=0,diffP=0,no_flip=0,first=0;
 Hit actual,opt;};
inline void runrow(int x,State&s,Ref&r,Info& a){
   int D=odd(s,a.f,a.rule,a.start);
   a.diffD+=(D!=s.org);
   a.range=max(a.range,abs(D-s.org));
   if(x==4)D=s.D;else D^=max(0,s.k-7);
   int p=divi2(s.q,D);
   a.diffP+=p!=s.P;
   int u=2*p+h0[(p>>7)+2048];a.invalid+=((u^p)<0||u<-(1<<19)||u>=(1<<19));
   int b=lowbit(s.q,u,s.k);
   I m0=margin(s.q,u,s.k,s.oct,r),m1=margin(s.q,u^1,s.k,s.oct,r);
   I mz=b?m1:m0;
   a.actual.add(mz,x);a.opt.add(max(m0,m1),x);
   a.no_flip+=(m0<0);a.flipped+=b;
   if(mz<0&&!a.first)a.first=x;
}
#ifndef FZ_IMPORT
int main(int argc,char**argv){
   if(argc!=4)return 1;
   cfg();Info A[128]={};int len=0;
   int n=atoi(argv[1]);int group=atoi(argv[2]);
   A[len++]={5,0,0};
   for(int f:{4,3})for(int r=0;r<16;r++){
      if(group&&f!=group)continue;
      A[len++]={f,r,0};
   }
   auto data=fopen("scratch/fz65.bin","rb"),rf=fopen("scratch/targets.u64","rb");assert(data&&rf);
   static Ref R[8192];static State S[8192];auto file=fopen(argv[3],"w");assert(file);
   for(int i=0;i<n;i+=8192){
      int t=min(n-i,8192);
      assert((int)fread(R,16,t,rf)==t&&(int)fread(S,24,t,data)==t);
      for(int p=0;p<len;p++)for(int j=0;j<t;j++)runrow(i+j+1,S[j],R[j],A[p]);
   }
   fprintf(file,"inputs,F,rule,ext,D_changes,D_max,P_changes,invalid,parity_ones,bad_unflipped,bad_control,slack_control,x_control,bad_free,slack_free,x_free,first\n");
   for(int i=0;i<len;i++){
      auto t=A[i];if(!i){assert(!t.diffD&&!t.diffP);if(n==N)assert(t.actual.margin==61689477);}
      fprintf(file,"%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%lld,%d,%d,%lld,%d,%d\n",n,t.f,t.rule,t.start,t.diffD,t.range,t.diffP,t.invalid,t.flipped,t.no_flip,t.actual.bad,(long long)t.actual.margin,t.actual.worst,t.opt.bad,(long long)t.opt.margin,t.opt.worst,t.first);
   }
   fclose(file);fclose(rf);fclose(data);
   PROCESS_MEMORY_COUNTERS p{};GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof(p));
   printf("inputs %d variants %d peak %llu\n",n,len,(unsigned long long)p.PeakWorkingSetSize);return 0;
}
#endif
