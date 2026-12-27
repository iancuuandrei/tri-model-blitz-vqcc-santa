// SPDX-License-Identifier: Apache-2.0
// Three paid ANDs and any final Clifford phase, on six field bits.
#include <bit>
#include <vector>
#include <cstdio>
#include <algorithm>
#include <cstdint>
using U=uint64_t;
struct Span{
 U row[64]={},rep[64]={};
 bool add(U v,U m){
   while(v){int j=std::countr_zero(v);if(!row[j]){row[j]=v;rep[j]=m;return true;} v^=row[j];m^=rep[j];}
   return false;
 }
 U rem(U x,U& m) const{
   U r=0;
   while(x){int j=std::countr_zero(x);if(row[j]){x^=row[j];m^=rep[j];}else{r|=U(1)<<j;x&=x-1;}}
   return r;
 }
 U red(U x) const{U m=0;return rem(x,m);}
};
U f=0,lin[256];
int main(){
 int cert[][2]={{27,28},{32,50},{89,127},{228,273},{146,293},{26,843}};
 for(int x=0;x<64;x++){
  int z=x;
  for(int j=0;j<6;j++)z|=((std::popcount(unsigned(z&cert[j][0]))&std::popcount(unsigned(z&cert[j][1]))&1)<<(6+j));
  f|=U(std::popcount(unsigned(z&3100))&1)<<x;
  for(int i=1;i<64;i++)lin[i]|=U(std::popcount(unsigned(x&i))&1)<<x;
 }
 int normal=0;
 for(int k=0;k<6;k++)normal|=(std::popcount(f&~lin[1<<k])&1)<<k;
 auto hyp=[&](int a){return !(std::popcount(unsigned(a&normal))&1);};
 printf("Mask %llx normal %d\n",(unsigned long long)f,normal);
 if(!normal)return 1;
 size_t prefixes=0,solves=0;
 for(int a=1;a<64;a++)if(hyp(a))for(int b=a+1;b<64;b++)if(hyp(b)&&(a^b)>b){
   U g=lin[a]&lin[b];
   for(int dep=0;dep<2;dep++)
   for(int q=1;q<64;q++)if(hyp(q)&&q!=a&&q!=b&&q!=(a^b))
   for(int p=0;p<64;p++){
    if(dep){if((p^q)<p)continue;}else if(!hyp(p)||p<=q||(p^q)<=p)continue;
    int A=p+64*dep,B=q;
    U h=((dep?g:0)^lin[p])&lin[q];
    U wires[8]={lin[1],lin[2],lin[4],lin[8],lin[16],lin[32],g,h};
    Span S;int idx=0;
    for(int j=0;j<8;j++)for(int k=0;k<=j;k++)S.add(wires[j]&wires[k],U(1)<<idx++);
    for(int i=0;i<64;i++){lin[64+i]=g^lin[i];lin[128+i]=h^lin[i];}
    prefixes++;
    for(int w=1;w<64;w++)if(hyp(w)){
     if(w==a||w==b||w==(a^b)||w==q)continue;
     // A rank-one projection on {g,h} has h as its nonlinear
     // direction and requires h cubic. A rank-two projection
     // allows elimination of g and h from the third factor.
     for(int rank2=(dep?0:1);rank2<2;rank2++){
      U r=S.red(f^(lin[w]&h&(rank2?g:0)));
      U delta[6];for(int i=0;i<6;i++)delta[i]=S.red(lin[w]&h&wires[i]);
      for(int u=0;u<64;u++){
       if(!rank2&&(!hyp(u)||u<=w))continue;
       if((u^w)<u)continue;
       U target=r;
       for(int i=0;i<6;i++)if(u>>i&1)target^=delta[i];
       if(std::popcount(target)&1)continue;
       bool low=true;for(int k=0;k<6;k++)if(std::popcount(target&lin[1<<k])&1){low=false;break;}
       if(!low)continue;
       int F=u+(rank2?64:0);U term=lin[F]&lin[w];
       Span t;
       for(int i=0;i<6;i++)t.add(S.red(term&wires[i]),1<<i);
       U v=0;solves++;
       if(t.rem(target,v))continue;
       U dec=0;if(S.rem(f^(term&lin[128+v]),dec))return 2;
       printf("FOUND %d %d %d %d %d %d %d %llu\n",a,b,A,B,F,w,128+int(v),(unsigned long long)dec);
       return 0;
      }
     }
    }
   }
 }
 printf("No 3-gate witness. prefixes %llu solves %llu\n",(unsigned long long)prefixes,(unsigned long long)solves);
}
