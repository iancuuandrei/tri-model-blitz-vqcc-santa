// SPDX-License-Identifier: Apache-2.0
#define PROBE_IMPORT
#include "probe65.cc"
struct Trial{int cut,h;int err[9][4][3]={};int wild[9]={};int flips[9]={};};
int main(int argc,char**argv){
   if(argc!=2)return 1;
   FILE*in=fopen("scratch/fz65.bin","rb"),*zone=fopen("scratch/fz_zone.bin","rb");assert(in&&zone);
   vector<Trial> study;
   for(int cut=8;cut<=17;cut++)for(int ref:{6,5,0,1})study.push_back({cut,ref});
   static State S[16384];static Zone Z[16384];
   for(int i=0;i<N;i+=16384){
      int n=min(16384,N-i);
      assert(fread(S,24,n,in)==unsigned(n));assert(fread(Z,24,n,zone)==unsigned(n));
      for(auto&t:study)for(int j=0;j<n;j++){
         auto&u=S[j];auto&z=Z[j];int r=u.root,D=headD(r),v=ext(u,5),s6=1-(r>>1&1);
         for(int k=7;k<t.cut;k++){v=step(r,v,k,5,s6,1);D=D*2+(v<0);}
         int m=v&1,seeds[9]={0,m,-m,1,-1,0,m,-m,1},deltas[9]={};
         int h=pick(r,D,t.cut,t.h);
         for(int o:{0,1,2,3,4,5,6,7,8}){
            int d0=D,vt=(v>>1)+seeds[o];
            if(o>0&&seeds[o]==0&&o!=5)deltas[o]=deltas[o>=5?5:0];
            else{
               for(int k=t.cut;k<=17;k++){
                  vt=step(r,vt,k,4,h,o>=5);d0=d0*2+(vt<0);
               }
               deltas[o]=d0-u.org;
            }
            int d=deltas[o];t.wild[o]+=abs(d)>7;t.flips[o]+=!!d;
            unsigned b=bit(d);
            for(int p=0;p<4;p++)for(int l=0;l<3;l++)t.err[o][p][l]+=!(z.all[p][l]&b);
         }
      }
   }
   fclose(in);fclose(zone);
   auto f=fopen(argv[1],"w");assert(f);
   fprintf(f,"n,cut,h,align,changed,outside");
   for(int i=0;i<4;i++)fprintf(f,",plain%d,actual%d,free%d",i,i,i);fputc('\n',f);
   for(auto &t:study)for(int o=0;o<9;o++){
      fprintf(f,"%d,%d,%d,%d,%d,%d",N,t.cut,t.h,o,t.flips[o],t.wild[o]);
      for(auto &a:t.err[o])for(int z:a)fprintf(f,",%d",z);fputc('\n',f);
   }
   fclose(f);PROCESS_MEMORY_COUNTERS p{};GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof(p));
   fprintf(stderr,"tested %d policies on %d rows peak %llu\n",9*int(study.size()),N,(unsigned long long)p.PeakWorkingSetSize);return 0;
}
