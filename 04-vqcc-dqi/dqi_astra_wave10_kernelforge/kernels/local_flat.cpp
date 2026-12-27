// SPDX-License-Identifier: Apache-2.0
// Check every three-space in the span of non-unique quotient labels.
#include <bit>
#include <cassert>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cstdint>
using namespace std;
using U=uint64_t;
struct Basis{
 U b[36]{};int rank=0;
 void add(U u){
  while(u){int j=countr_zero(u);if(!b[j]){b[j]=u;rank++;return;}u^=b[j];}
 }
};
int main(){
 vector<U> groups[1024];int k;unsigned long long w;
 int size[1024]{};
 while(scanf("%d %llu",&k,&w)==2){assert(0<k&&k<1024);groups[k].push_back(w);size[k]++;}
 int best=0,num=0,hits=0,total=0;
 for(int a=1;a<1024;a++)for(int b=a+1;b<1024;b++)if((a^b)>b)
  for(int c=b+1;c<1024;c++)if((c^a)>c&&(c^b)>c&&(c^a^b)>c){
    total++;
    int n=size[a]+size[b]+size[a^b]+size[c]+size[a^c]+size[b^c]+size[a^b^c];
    if(n<11)continue;
    num++;Basis D;
    for(int z:{a,b,a^b,c,a^c,b^c,a^b^c})for(U x:groups[z])D.add(x);
    best=max(best,D.rank);
    if(D.rank>=11){if(hits<10)printf("witness %d %d %d rank=%d\n",a,b,c,D.rank);hits++;}
  }
 printf("total=%d can_reach_11=%d best=%d hits=%d\n",total,num,best,hits);
 assert(total==6347715);
}