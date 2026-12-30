// SPDX-License-Identifier: Apache-2.0
#include <windows.h>
#include <psapi.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <ctime>
#include <algorithm>
#include <cassert>
using U=uint64_t;
struct Fit{
 int dim;U X[31][31]={},E,Q[31]={};
 unsigned mask[31];
 unsigned it[64]={},rep[64];U piv[64];
 inline bool solve(unsigned cnt, unsigned & m){
    for(int i=0;i<dim;i++){
       U x=Q[i];unsigned w=1u<<i;
       while(x){
          unsigned k=__builtin_ctzll(x);
          if(it[k]!=cnt){it[k]=cnt;piv[k]=x;rep[k]=w;break;}
          x^=piv[k];w^=rep[k];
       }
    }
    m=0;
    for(U z=E;z;){
       unsigned k=__builtin_ctzll(z);
       if(it[k]!=cnt)return false;
       z^=piv[k];m^=rep[k];
    }
    return true;
 }
 bool get(unsigned &a,unsigned &b){
    for(unsigned j=1;j<1u<<(dim-1);j++){
       int i=__builtin_ctz(j);
       for(int t=0;t<dim;t++)Q[t]^=X[i][t];
       if(solve(j,b)){a=j^(j>>1);return true;}
    }
    return false;
 }
};
int main(int argc,char**argv){
   if(argc!=2)return 1;
   FILE*f=fopen(argv[1],"rb");assert(f);
   int pos,dim;
   while(fread(&pos,4,1,f)){
      Fit r{};
      assert(fread(&dim,4,1,f)&&dim>=2&&dim<=30);r.dim=dim;
      assert(fread(&r.E,8,1,f));
      for(int i=0;i<dim;i++)assert(fread(&r.X[i][0],8,dim,f)==unsigned(dim));
      unsigned a=0,b=0;bool found=r.get(a,b);
      printf("%d %d %u %u %.2f\n",pos,int(found),a,b,clock()/double(CLOCKS_PER_SEC));fflush(stdout);
      if(found)break;
   }
   fclose(f);
   PROCESS_MEMORY_COUNTERS p{};GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof(p));
   fprintf(stderr,"peak %llu\n",(unsigned long long)p.PeakWorkingSetSize);
}
