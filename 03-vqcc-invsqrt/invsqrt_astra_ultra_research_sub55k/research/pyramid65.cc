// SPDX-License-Identifier: Apache-2.0
#define FZ_IMPORT
#include "fz65.cc"
struct Zone{uint16_t all[4][3];};
struct Screen {int rows=0,base=0,different=0,freeok=0,anyok=0,anyx=0,hole=0;};
inline int run(const State&u,int f,int y,int policy,int flip=0){
   int r=u.root,v=(u.v>>(5-f))+y;
   int D=-((r>>6)&1)*64+(~r&63);
   int s=v<0;
   for(int j=7;j<=17;j++){
      int p=j+1-f;
      int a=r>>(p-1)&1,b=r>>(p-2)&1;
      int h=(policy>>(j-7))&1;
      int c=(s==h?b:a);
      v=sx(v+(2*s-1)*((r>>p)+c),15+f-j);s=(v<0);
      D=D*2+s;
   }
   return D;
}
inline uint16_t bit(int a){return abs(a)<=7?1u<<(a+7):0;}
#ifndef PREPROBE
int main(int argc,char**argv){
   if(argc!=2)return 1;
   cfg();const int goal[]={0,15000000,40000000,60000000};
   auto data=fopen("scratch/fz65.bin","rb"),rf=fopen("scratch/targets.u64","rb");assert(data&&rf);
   static Ref R[8192];static State S[8192];static Zone Z[8192];
   auto file=fopen(argv[1],"wb");assert(file);int n=N;Screen reports[4][4][3]={};
   for(int i=0;i<n;i+=8192){
      int t=min(n-i,8192);
      assert((int)fread(R,16,t,rf)==t&&(int)fread(S,24,t,data)==t);
      for(int j=0;j<t;j++){
          auto x=i+j+1;auto &s=S[j];auto &r=R[j];auto &z=Z[j];z={};
          for(int u=-7;u<=7;u++){
              int D=s.org+u;
              if(x!=4)D^=max(0,s.k-7);
              else{if(u)continue;D=s.D;}
              if(D< -131072||D>=131072)continue;
              int p=divi2(s.q,D);int V=2*p+h0[(p>>7)+2048];if((V^p)<0)continue;
              I m0=margin(s.q,V,s.k,s.oct,r),m1=margin(s.q,V^1,s.k,s.oct,r);
              int c=lowbit(s.q,V,s.k);
              for(int l=0;l<4;l++){
                  int g=goal[l];z.all[l][0]|=(m0>=g)*bit(u);
                  z.all[l][1]|=((c?m1:m0)>=g)*bit(u);
                  z.all[l][2]|=(max(m0,m1)>=g)*bit(u);
              }
          }
          for(int f:{3,4}){
              int a=s.root;int old=1-(a>>1&1);
              int y0=ext(s,f)- (s.v>>(5-f));
              int u0=run(s,f,y0,2047*old)-s.org;
              assert(u0==odd(s,f,3)-s.org);
              int any=0,free=0;
              for(int y=0;y<2;y++)for(int ref=0;ref<2;ref++)free|=bit(run(s,f,y,2047*ref)-s.org);
              for(int y=-4;y<=5;y++)any|=bit(run(s,f,y,2047*old)-s.org);
              for(int l=0;l<4;l++)for(int b=0;b<3;b++){
                  auto &q=reports[f-3][l][b];q.rows++;auto g=z.all[l][b];
                  q.base+=!(g&bit(u0));q.freeok+=!(g&free);q.anyok+=!(g&any);q.anyx+=!g;
                  if(g){unsigned d=g>>__builtin_ctz(g);q.hole+=bool(d&(d+1));}
              }
          }
      }
      assert(fwrite(Z,sizeof(Zone),t,file)==size_t(t));
   }
   fclose(file);fclose(rf);fclose(data);
   printf("F,slack,profile,N,baseline,no_ext_ref,no_y,no_D,holey_D\n");
   for(int f:{4,3})for(int l=0;l<4;l++)for(int b=0;b<3;b++){
      auto&a=reports[f-3][l][b];
      printf("%d,%d,%d,%d,%d,%d,%d,%d,%d\n",f,goal[l],b,a.rows,a.base,a.freeok,a.anyok,a.anyx,a.hole);
   }
   PROCESS_MEMORY_COUNTERS p{};GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof(p));
   fprintf(stderr,"peak %llu\n",(unsigned long long)p.PeakWorkingSetSize);return 0;
}
#endif
