/* SPDX-License-Identifier: Apache-2.0
  For each common output permutation, count necessary transpositions for the
  supported maps i -> p[i+k]. Each component is a path or cycle; the unused
  inputs close paths to cycles without joining components.
*/
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <windows.h>
#include <psapi.h>
using namespace std;
using P=array<int,11>;
int dist(const P &p,int k,int L=11) {
  unsigned done=0;int d=L;
  for(int j=L-k;j<L;j++){
    int i=p[j-(L-k)];
    done|=1u<<j;
    while(i<L-k){done|=1u<<i;i=p[i+k];}
    d--;
  }
  for(int j=0;j<L-k;j++)if(!(done>>j&1)){
    int i=j;d--;
    do{done|=1u<<i;i=p[i+k];}while(i!=j);
  }
  return d;
}
int main(int argc,char **argv){
  assert(SetProcessWorkingSetSizeEx(GetCurrentProcess(),1u<<20,424u<<20,4));
  int L=argc>1?atoi(argv[1]):11;
  assert(L>=4&&L<=11);
  P p{};for(int i=0;i<L;i++)p[i]=i;
  int hist[21][21]={},test=0;
  do{
    int a=dist(p,0,L),b=dist(p,1,L),c=dist(p,2,L);
    int s=a+b+c;test++;
    if(s>16)continue;
    int d=dist(p,3,L);
    hist[s][d]++;
    if(s>15)continue;
    for(int j=0;j<L;j++)printf("%x",p[j]);printf(" %d %d %d %d\n",a,b,c,d);
  }while(next_permutation(p.begin(),p.begin()+L));
  PROCESS_MEMORY_COUNTERS pp{};GetProcessMemoryInfo(GetCurrentProcess(),&pp,sizeof(pp));
  fprintf(stderr,"tested %d peak %llu time %.2f\n",test,(unsigned long long)pp.PeakWorkingSetSize,double(clock())/CLOCKS_PER_SEC);
  for(int n=0;n<=16;n++)for(int j=0;j<=L;j++)if(hist[n][j])fprintf(stderr,"%d %d %d\n",n,j,hist[n][j]);
}
