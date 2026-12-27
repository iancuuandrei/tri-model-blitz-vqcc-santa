// SPDX-License-Identifier: Apache-2.0
// Exact rank minimization of the complete six-by-three subproblem.
#include <bit>
#include <cassert>
#include <cstdio>
#include <array>
#include <cstdint>
#include <vector>
#include <algorithm>
using namespace std;
struct Term{int a,b,w;};
struct Basis{
 int v[24]{},m[24]{};
 int rank=0;
 int add(int x,int tag=0){
  while(x){int j=countr_zero(unsigned(x));if(!v[j]){v[j]=x;m[j]=tag;rank++;return 0;}x^=v[j];tag^=m[j];}
  return tag;
 }
 int reduce(int x){
  for(int j=0;j<24;j++)if(v[j]&&(x>>j&1))x^=v[j];
  return x;
 }
 int coords(int x){
  int w=0;
  while(x){int j=countr_zero(unsigned(x));assert(v[j]!=0);x^=v[j];w^=m[j];}
  return w;
 }
};
int outer(int a,int b){
 return ((b&1)?a:0)^((b&2)?(a<<6):0)^((b&4)?(a<<12):0);
}
int main(int argc,char**argv){
 assert(argc==2);FILE*in=fopen(argv[1],"r");assert(in);
 int ids[]={20,26,27,48,49,51,53,54,57,58,60,61};
 vector<Term> rows,others;
 Term t;int i=0;Basis A,B,T;
 while(fscanf(in,"%d%d%d",&t.a,&t.b,&t.w)==3){
  if(find(begin(ids),end(ids),i++)==end(ids)){others.push_back(t);continue;}
  rows.push_back(t);A.add(t.a,1<<A.rank);B.add(t.b,1<<B.rank);
 }
 assert(A.rank==6&&B.rank==3&&others.size()==50&&rows.size()==12);
 int target[24]{};
 for(auto h:rows){
  int z=outer(A.coords(h.a),B.coords(h.b));
  for(int k=0;k<24;k++)if(h.w>>k&1)target[k]^=z;
 }
 for(int z:target)T.add(z);assert(T.rank==8);
 int mask=0;for(int j=0;j<18;j++)if(!T.v[j])mask|=1<<j;
 assert(popcount(unsigned(mask))==10);
 vector<int>P[1024];int sizes[1024]{};
 for(int a=1;a<64;a++)for(int b=1;b<8;b++){
  int z=outer(a,b),r=T.reduce(z),k=0;
  for(int x=mask,j=0;x;x&=x-1,j++)if(r&(x&-x))k|=1<<j;
  P[k].push_back(z);sizes[k]++;
 }
 auto decode=[](Basis&D,int n){for(int w=1;w<4096;w++)if(!D.reduce(w)&&D.coords(w)==n)return w;abort();};
 int best=0;long long tests=0,pop=0,passed=0;
 // All binary three-spaces, using their lexicographically minimal ordered bases.
 for(int a=1;a<1024;a++)for(int b=a+1;b<1024;b++)if((a^b)>b)
  for(int c=b+1;c<1024;c++)if((c^a)>c&&(c^b)>c&&(c^a^b)>c){
    tests++;
    int n=sizes[0]+sizes[a]+sizes[b]+sizes[a^b]+sizes[c]+sizes[a^c]+sizes[b^c]+sizes[a^b^c];
    if(n<11)continue;
    pop++;
    Basis D;
    int kept[18]{};
    for(int z:{0,a,b,a^b,c,a^c,b^c,a^b^c})for(int y:P[z]){
      int k=D.rank;D.add(y,1<<k);
      if(k!=D.rank)kept[k]=y;
    }
    best=max(best,D.rank);
    if(D.rank<11)continue;
    assert(D.rank==11);
    for(int w:target)assert(!D.reduce(w));
    passed++;
    if(passed>1)continue;
    FILE*out=fopen("receipts/local-win.dat","w");assert(out);
    for(auto h:others)fprintf(out,"%d %d %d\n",h.a,h.b,h.w);
    for(int j=0;j<11;j++){
     int x=kept[j],a=0,b=0,w=0;
     for(int q=0;q<3;q++)if((x>>(6*q))&63){a=(x>>(6*q))&63;b|=1<<q;}
     assert(outer(a,b)==x);
     for(int q=0;q<24;q++)w|=((D.coords(target[q])>>j)&1)<<q;
     if(w)fprintf(out,"%d %d %d\n",decode(A,a),decode(B,b),w);
    }
    fclose(out);
  }
 printf("ambient=18 target=8 matrices=441 quotient_spaces=%lld with_11_points=%lld best_rank_at_11_or_more=%d successes=%lld\n",tests,pop,best,passed);
}