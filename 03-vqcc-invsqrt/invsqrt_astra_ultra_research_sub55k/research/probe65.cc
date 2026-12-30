// SPDX-License-Identifier: Apache-2.0
#define PREPROBE
#include "pyramid65.cc"
#include <vector>
#include <array>
struct Policy{
 int enter,ref,start,seed,last,upd;
 int misses[4][3]={},outside=0,changed=0,maxd=0,mark=0;
};
inline int headD(int r){return -((r>>6)&1)*64+(~r&63);}
inline int step(int r,int v,int j,int f,int h,int last){
   int p=j+1-f;
   int s=v<0;
   int a=r>>(p-1)&1,b=r>>(p-2)&1;
   int c=j==17&&last?a:(s==h?b:a);
   return sx(v+(2*s-1)*((r>>p)+c),15+f-j);
}
inline int pick(int r,int D,int j,int flag){
    if(flag==0)return 0;
    if(flag==1)return 1;
    if(flag>=2&&flag<=7)return 1^(r>>(7-flag)&1);
    if(flag==8)return (D>>1)&1;
    if(flag==9)return (D>>2)&1;
    if(flag==10)return (D>>3)&1;
    if(flag==11)return 1^(D>>1&1);
    return 0;
}
inline int decision(const State&u,const Policy&t){
   int r=u.root,D=headD(r),s6=1-(r>>1&1),s4=1-(r>>3&1),s5=1-(r>>2&1);
   int enter=t.enter;int e=(s6^s4);
   if(t.start==1)e=s5^s4;
   if(t.start==2)e=s6^s5;
   if(t.start==3)e=s5^s4^1;
   if(t.start==4)e=s6^s4^1;
   int v=(u.v>>1)+e;
   for(int j=7;j<enter;j++){
      int h=pick(r,D,j,t.ref);
      v=step(r,v,j,4,h,t.last);D=D*2+(v<0);
   }
   if(enter<=17){
      int a=t.seed==0?s6^s5:t.seed==1?0:t.seed==2?1:t.seed==3?s6^s4:t.seed==4?((D>>1)^D)&1:t.seed==5?s5^s4:t.seed==6?((r>>(enter-6))^s6^1)&1:((r>>(enter-5))^s6^1)&1;
      v=2*v+a;
      for(int j=enter;j<=17;j++){
         v=step(r,v,j,5,s6,t.upd);D=D*2+(v<0);
      }
   }
   return D;
}
void score(Policy&t,State&s,Zone&z,int x){
    int d=decision(s,t)-s.org;
    t.changed+=!!d;t.maxd=max(t.maxd,abs(d));
    if(x<=255)t.mark+=!!d;
    if(abs(d)>7)t.outside++;
    unsigned b=bit(d);
    for(int k=0;k<4;k++)for(int l=0;l<3;l++)t.misses[k][l]+=!(z.all[k][l]&b);
}
#ifndef PROBE_IMPORT
int main(int argc,char**argv){
    if(argc!=4)return 2;
    auto in=fopen("scratch/fz65.bin","rb"),zone=fopen("scratch/fz_zone.bin","rb");assert(in&&zone);
    int task=atoi(argv[1]);int cap=atoi(argv[2]);
    vector<Policy> all;
    if(task==0)for(int e=7;e<=18;e++)for(int h:{6,5,7,8,9,10,11,0,1}){
       if(e==7&&h!=6)continue;
       for(int l=0;l<=(e==18);l++)all.push_back({e,h,int(h==5),0,l,1});
    }
    if(task==1)for(int e=8;e<=16;e++)for(int seed=0;seed<8;seed++)for(int h:{5,6})for(int a:{0,1}){
       all.push_back({e,h,a,seed,0,1});
    }
    static State S[16384];static Zone Z[16384];
    for(int i=0;i<cap;i+=16384){
       int n=min(16384,cap-i);
       assert(fread(S,24,n,in)==unsigned(n));assert(fread(Z,24,n,zone)==unsigned(n));
       for(auto &t:all)for(int j=0;j<n;j++)score(t,S[j],Z[j],i+j+1);
    }
    fclose(in);fclose(zone);
    auto f=fopen(argv[3],"w");assert(f);
    fprintf(f,"n,enter,ref,start,seed,last,upd,changed,maxd,mark,outside");
    for(int i=0;i<4;i++)fprintf(f,",plain%d,actual%d,free%d",i,i,i);fputc('\n',f);
    for(auto &t:all){
       fprintf(f,"%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d",cap,t.enter,t.ref,t.start,t.seed,t.last,t.upd,t.changed,t.maxd,t.mark,t.outside);
       for(auto &a:t.misses)for(int z:a)fprintf(f,",%d",z);fputc('\n',f);
    }
    fclose(f);PROCESS_MEMORY_COUNTERS p{};GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof(p));
    fprintf(stderr,"tested %d policies on %d rows peak %llu\n",int(all.size()),cap,(unsigned long long)p.PeakWorkingSetSize);return 0;
}
#endif
