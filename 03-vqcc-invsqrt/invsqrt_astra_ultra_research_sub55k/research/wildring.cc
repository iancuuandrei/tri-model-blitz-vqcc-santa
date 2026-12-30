// SPDX-License-Identifier: Apache-2.0
// Explicit binomial palettes. Seek a fixed-cardinality residue cover, not
// an estimate from dividing the interval by the number of labels.
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <cassert>
#include <algorithm>
#include <windows.h>
#include <psapi.h>
using U=uint64_t;
struct State {U s1,s2,s3,s4;};
int M;U full;long long tries=0;int data[8],hits=0;
inline U rot(U v,int delta){return ((v<<delta)|(v>>(M-delta)))&full;}
inline State add(State v,int b){
    return {v.s1|(U(1)<<b),v.s2|rot(v.s1,b),v.s3|rot(v.s2,b),v.s4|rot(v.s3,b)};
}
int gap(U v){
   assert(v);int first=__builtin_ctzll(v),p=first,best=0;
   for(v&=v-1;v;v&=v-1){int i=__builtin_ctzll(v);best=std::max(best,i-p);p=i;}
   return std::max(best,M-p+first);
}
bool visit(State z,int j,int lo){
   for(int a=lo;a<=M-8+j;a++){
       State w=add(z,a);data[j]=a;
       if(j==7){
           tries++;
           if(w.s4!=full)continue;
           if(2*gap(w.s3)>=M||5*gap(w.s2)>=7*M)continue;
           printf("cover %d",M);for(int i:data)printf(" %d",i);
           printf(" gaps %d %d %d %d tries %lld sec %.2f\n",gap(w.s1),gap(w.s2),gap(w.s3),gap(w.s4),tries,clock()/double(CLOCKS_PER_SEC));fflush(stdout);
           hits++;return true;
       }else{
           if(j==6 && 2*__builtin_popcountll(w.s3)<M)continue;
           if(visit(w,j+1,a+1))return true;
       }
   }
   return false;
}
int main(){
   data[0]=0;data[1]=1;
   for(M=63;M>=28;--M){
      full=(1ull<<M)-1;
      if(visit(add({1,0,0,0},1),2,2))break;
      printf("tested %d tries %lld s %.3f\n",M,tries,clock()/double(CLOCKS_PER_SEC));fflush(stdout);
   }
   PROCESS_MEMORY_COUNTERS pp{};GetProcessMemoryInfo(GetCurrentProcess(),&pp,sizeof(pp));
   printf("peak %llu hits %d\n",(unsigned long long)pp.PeakWorkingSetSize,hits);
}
