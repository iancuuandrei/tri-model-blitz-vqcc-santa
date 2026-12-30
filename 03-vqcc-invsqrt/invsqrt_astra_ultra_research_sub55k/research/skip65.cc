// SPDX-License-Identifier: Apache-2.0
#define PROBE_IMPORT
#include "probe65.cc"
struct Count{
 int a[4][3]={},outside=0,changed=0,marks=0;
 void add(int d,Zone&z,int x){
    int q=bit(d);outside+=!q;changed+=!!d;if(x<=255)marks+=!!d;
    for(int j=0;j<4;j++)for(int k=0;k<3;k++)a[j][k]+=!(z.all[j][k]&q);
 }
};
int trig(int r,int j,int s,int which){
 int a=r>>(j-5)&1,b=r>>(j-6)&1, S=1-(r>>1&1);
 return which==0?a:which==1?b:which==2?1-s:which==3?s:which==4?(s^S):which==5?(a^b^s):which==6?0:1;
}
int main(int argc,char**argv){
   if(argc!=3)return 1;
   FILE*in=fopen("scratch/fz65.bin","rb"),*zone=fopen("scratch/fz_zone.bin","rb");assert(in&&zone);
   static State S[16384];static Zone Z[16384];
   Count hs[11][8];auto masks=fopen(argv[2],"wb");assert(masks);
   for(int i=0;i<N;i+=16384){
      int n=min(16384,N-i);
      assert(fread(S,24,n,in)==unsigned(n));assert(fread(Z,24,n,zone)==unsigned(n));
      for(int j=0;j<n;j++){
         auto&u=S[j];auto&z=Z[j];int r=u.root,D=headD(r),v=ext(u,5),s6=1-(r>>1&1);
         // For each step determine exactly which choices are compatible with
         // all later unmodified decisions. Ties are left unconstrained.
         for(int k=7;k<=17;k++){
             int p=k-4,a=r>>(p-1)&1,b=r>>(p-2)&1,s=v<0;
             int c=(s==s6&&k!=17?b:a);
             int vv=sx(v+(2*s-1)*((r>>p)+1-c),20-k),d=D*2+(vv<0);
             for(int t=k+1;t<=17;t++){
               vv=step(r,vv,t,5,s6,1);d=d*2+(vv<0);
             }
             int change=d-u.org;
             for(int h=0;h<8;h++)hs[k-7][h].add((trig(r,k,s,h)!=c)*change,z,i+j+1);
             uint16_t code=(change>=-7&&change<=7?change+7:15)|(c<<4);
             fwrite(&code,2,1,masks);
             v=step(r,v,k,5,s6,1);D=D*2+(v<0);
         }
         assert(D==u.org);
      }
   }
   fclose(in);fclose(zone);fclose(masks);
   auto f=fopen(argv[1],"w");assert(f);
   fprintf(f,"n,j,mode,changed,marked,outside");
   for(int i=0;i<4;i++)fprintf(f,",plain%d,actual%d,free%d",i,i,i);fputc('\n',f);
   for(int j=0;j<=10;j++)for(int h=0;h<8;h++){
      auto&t=hs[j][h];fprintf(f,"%d,%d,%d,%d,%d,%d",N,j+7,h,t.changed,t.marks,t.outside);
      for(auto &a:t.a)for(int z:a)fprintf(f,",%d",z);fputc('\n',f);
   }
   fclose(f);PROCESS_MEMORY_COUNTERS p{};GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof(p));
   fprintf(stderr,"tested %d policies on %d rows peak %llu\n",88,N,(unsigned long long)p.PeakWorkingSetSize);return 0;
}
