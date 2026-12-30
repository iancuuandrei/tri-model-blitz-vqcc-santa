// SPDX-License-Identifier: Apache-2.0
// Search for a cofactor on which the sparse target is affine.
// Partition into <=64-row pieces and keep a GF(2) basis across pieces.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <ctime>
#include <windows.h>
#include <psapi.h>
using U=uint64_t;
struct Col{U v[4];Col& operator^=(const Col&c){for(int i=0;i<4;i++)v[i]^=c.v[i];return *this;}};
Col X[33],G;
struct Row{
 uint32_t mask,goal;
} A[256];
int n;FILE* fo;
unsigned gauss[31],seen[31],epoch;
bool solve(const Col& S, unsigned &sol){
  ++epoch;
  for(int j=0;j<4;j++)for(U s=S.v[j];s;s&=s-1){
    auto r=A[64*j+__builtin_ctzll(s)];
    unsigned x=(r.mask<<1)|r.goal;
    while(x>1){
      int k=31-__builtin_clz(x);
      if(seen[k]!=epoch){seen[k]=epoch;gauss[k]=x;x=0;break;}
      x^=gauss[k];
    }
    if(x)return false;
  }
  sol=1;
  for(int j=1;j<=n;j++)if(seen[j]==epoch&&__builtin_parity(gauss[j]&sol))sol|=1u<<j;
  sol>>=1;return true;
}
int main(int argc,char**argv){
   if(argc!=7)return 2;
   FILE*f=fopen(argv[1],"rb");if(!f||fread(X,sizeof(X),1,f)!=1)return 3;fclose(f);
   FILE*r=fopen(argv[2],"r");fo=fopen(argv[3],"w");if(!r||!fo)return 4;
   n=atoi(argv[4]);int first=atoi(argv[5]);int last=atoi(argv[6]);
   for(int i=0;i<255;i++){
       A[i].goal=(i<63);A[i].mask=0;
       for(int j=0;j<n;j++)A[i].mask|=uint32_t(X[j].v[i/64]>>(i%64)&1)<<j;
   }
   for(int idx=0;idx<=last;idx++){
      int h,l,a,b,s,t;
      if(fscanf(r,"%d%d%d%d%d%d",&h,&l,&a,&b,&s,&t)!=6)break;
      if(idx<first)continue;
      auto val=[](int m){Col K{};while(m){K^=X[__builtin_ctz(m)];m&=m-1;}return K;};
      Col L=val(l),U0=val(a),V=val(b);
      for(int i=0;i<4;i++)G.v[i]=L.v[i]^(U0.v[i]&V.v[i]);
      Col WT{};int ct=0,threshold=std::min(62,h-26);
      Col Y[31]={};
      for(int i=0;i<n;i++)for(int k=0;k<4;k++)Y[i].v[k]=X[i].v[k]&G.v[k];
      for(unsigned j=1;j<(1u<<n);j++){
         WT^=Y[__builtin_ctz(j)];
         int count=0;
         for(int k=0;k<4;k++)count+=__builtin_popcountll(WT.v[k]);
         if(!count||count>threshold)continue;
         unsigned sol;
         if(solve(WT,sol)){
            ct++;fprintf(fo,"%d %d %u %u\n",idx,count,(j^(j>>1))^1,sol);
         }
      }
      fflush(fo);printf("candidate %d h1=%d affine splits <=%d: %d, seconds %.3f\n",idx,h,threshold,ct,clock()/double(CLOCKS_PER_SEC));fflush(stdout);
   }
   fclose(fo);fclose(r);
   PROCESS_MEMORY_COUNTERS p{};GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof(p));
   printf("peak %llu\n",(unsigned long long)p.PeakWorkingSetSize);return 0;
}
