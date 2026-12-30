// SPDX-License-Identifier: Apache-2.0
#define PROBE_IMPORT
#include "probe65.cc"
// For each leading denominator, enumerate every effective round-bias vector.
// The reference at a digit only affects the sum if its two adjacent bits differ.
struct Group{int v,u,x;Zone z;};
struct Record{
   uint16_t root,m,p,lim;
   uint16_t cost[4][3];
};
static_assert(sizeof(Record)==32);
static vector<Group> G[32768];
int main(int argc,char**argv){
   if(argc!=3)return 1;
   int F=atoi(argv[1]);assert(F==4||F==3);
   auto in=fopen("scratch/fz65.bin","rb"),zone=fopen("scratch/fz_zone.bin","rb");assert(in&&zone);
   static State S[16384];static Zone Z[16384];
   for(int i=0;i<N;i+=16384){
      int n=min(16384,N-i);
      assert(fread(S,24,n,in)==unsigned(n));assert(fread(Z,24,n,zone)==unsigned(n));
      for(int j=0;j<n;j++){
         auto &u=S[j];G[u.root].push_back({u.v>>(5-F),u.org,i+j+1,Z[j]});
      }
   }
   fclose(in);fclose(zone);
   auto out=fopen(argv[2],"wb");assert(out);
   long long steps=0;int written=0;
   int roots=0,all[4][3]={},bad[4][3]={};
   for(int r=16384;r<32768;r++){
      if(G[r].empty())continue;
      int mask=2048;
      if(F==3)mask=0;
      for(int j=7;j<=17;j++)if(((r>>(j-F))^(r>>(j-F-1)))&1)mask|=1<<(j-7);
      int best[4][3];for(auto &u:best)for(auto &v:u)v=INT_MAX;
      int m=mask;
      while(true){
          Record t{};t.root=r;t.m=m;t.p=mask;t.lim=G[r].size();
          const int D0=headD(r);
          for(auto &b:G[r]){
              int v=b.v+(m>>11),d=D0;
              for(int j=7;j<=17;j++){
                  int p=j+1-F,h=(m>>(j-7))&1;
                  int a=(r>>(p-1))&1,c=(r>>(p-2))&1;
                  int s=v<0;
                  v=sx(v+(2*s-1)*((r>>p)+(s==h?c:a)),15+F-j);
                  d=d*2+(v<0);
              }
              int fb=bit(d-b.u);
              for(int j=0;j<4;j++)for(int k=0;k<3;k++)t.cost[j][k]+=!(b.z.all[j][k]&fb);
          }
          steps+=G[r].size();
          for(int j=0;j<4;j++)for(int k=0;k<3;k++)best[j][k]=min(best[j][k],int(t.cost[j][k]));
          assert(fwrite(&t,sizeof(t),1,out)==1);written++;
          if(!m)break;
          m=(m-1)&mask;
      }
      roots++;
      for(int j=0;j<4;j++)for(int k=0;k<3;k++){
          all[j][k]+=best[j][k];bad[j][k]+=best[j][k]>0;
      }
   }
   fclose(out);
   for(int j=0;j<4;j++)for(int k=0;k<3;k++)printf("goal %d policy %d min-fails %d no-good-roots %d\n",j,k,all[j][k],bad[j][k]);
   PROCESS_MEMORY_COUNTERS p{};GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof(p));
   printf("F %d, rows %d, root groups %d evals %lld entries %d peak %llu\n",F,N,roots,steps,written,(unsigned long long)p.PeakWorkingSetSize);return 0;
}
