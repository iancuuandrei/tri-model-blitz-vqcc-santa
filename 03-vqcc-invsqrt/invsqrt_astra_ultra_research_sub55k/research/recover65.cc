// SPDX-License-Identifier: Apache-2.0
// Check whether the affine and quadratic span on a specified half contains
// the target after two arbitrary hidden products. The finite code quotient
// has one bit per address and fits in a native word.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cassert>
#include <algorithm>
#include <vector>
#include <array>
#include <ctime>
#include <windows.h>
#include <psapi.h>
using U=uint64_t;
struct Space{
   U base[64]={};
   bool add(U x){
      while(x){int k=__builtin_ctzll(x);if(base[k])x^=base[k];
      else{base[k]=x;return true;}}
      return false;
   }
   bool has(U x)const{
      while(x){int k=__builtin_ctzll(x);if(base[k])x^=base[k];else return false;}
      return true;
   }
};
int main(int argc,char**argv){
   if(argc!=3)return 1;
   FILE*f=fopen(argv[1],"rb"),*fo=fopen(argv[2],"w");assert(f&&fo);
   U a,b;int key=0;
   U X[64]={},A[128];
   for(int i=1;i<64;i++)for(int j=0;j<64;j++)if(__builtin_parity(i&j))X[i]|=1ull<<j;
   long long checked=0;int hits=0;
   while(fread(&a,8,1,f)){
       assert(fread(&b,8,1,f));
       U m=a,goal=b&m;
       Space L;L.add(m);
       for(int i=1;i<64;i*=2){
          L.add(X[i]&m);for(int j=1;j<i;j*=2)L.add(X[i]&X[j]&m);
       }
       int count=0;
       for(int p=1;p<64;p++)for(int q=p+1;q<64;q++){
          if((p^q)<q)continue;
          U T=X[p]&X[q];
          Space Y=L;
          for(int i=1;i<64;i*=2)Y.add(T&X[i]&m);
          for(int i=0;i<64;i++){A[i]=X[i];A[i+64]=X[i]^T;}
          for(int k=1;k<128;k++)for(int l=k+1;l<128;l++){
             if((k^l)<l)continue;
             if(l<64&&(k<p||(k==p&&l<=q)))continue;
             U z=A[k]&A[l]&m;
             Space R=Y;
             // B is already in the current degree-2 space.
             for(int i=1;i<64;i*=2)R.add(z&X[i]);
             R.add(z&T);
             checked++;
             if(R.has(goal)){
                 count++;hits++;
                 fprintf(fo,"%d %d %d %d %d\n",key,p,q,k,l);
             }
          }
       }
       if(key%10==0||count)printf("id %d count %d cum %d %.3fs\n",key,count,hits,clock()/double(CLOCKS_PER_SEC));fflush(stdout);fflush(fo);
       key++;
   }
   fclose(f);fclose(fo);
   PROCESS_MEMORY_COUNTERS p{};GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof(p));
   printf("sets %d checked %lld hits %d peak %llu\n",key,checked,hits,(unsigned long long)p.PeakWorkingSetSize);return 0;
}
