// SPDX-License-Identifier: Apache-2.0
// Truth-table search for a final layer of <=8 products after a fixed
// six-product norm and three-product GF(8) inverse. Quotient out the
// 15 available signals and six desired outputs. At most two independent
// off-target directions may remain. Exhaust the low-dimensional cosets.
#include <bit>
#include <cstdint>
#include <iostream>
#include <vector>
#include <array>
#include <cassert>
#include <algorithm>
#include <fstream>
using namespace std;
using U=uint64_t;
struct Bin {
 U r[64]{},tag[64]{};
 U reduce(U a)const{
   U h=0,o=0;
   while(a){
    int i=countr_zero(a);
    if(!r[i]){o^=U(1)<<i;a&=a-1;continue;}
    a^=r[i];h^=tag[i];
   }
   U out=h;
   int t=6;for(int i=0;i<64;i++)if(!r[i]){out|=((o>>i)&1)<<t;t++;}
   return out;
 }
 bool put(U a,U w=0){
  while(a){
    int i=countr_zero(a);
    if(!r[i]){r[i]=a;tag[i]=w;return true;}
    a^=r[i];w^=tag[i];
  }return false;
 }
};
struct Basis {
 unsigned char c[6]{};
 int rank()const{int n=0;for(auto u:c)n+=!!u;return n;}
 void add(unsigned x){while(x){int i=countr_zero(x);if(!c[i]){c[i]=x;return;}x^=c[i];}}
 void merge(const Basis& d){for(auto x:d.c)add(x);}
};
struct Group {U residue;unsigned start;Basis basis;};
unsigned f8(unsigned a,unsigned b){unsigned r=0;for(;b;b>>=1){if(b&1)r^=a;a<<=1;if(a&8)a^=11;}return r;}
unsigned inv(unsigned n){n=f8(n,n);return f8(n,f8(n,n));}
int main(int argc,char**argv){
 int d=argc==1?15:atoi(argv[1]);assert(d>=9&&d<=15);
 U x[15]={},y[6]={};
 int L[6]={6,2,7,1,4,5},R[6]={5,4,6,3,1,2};
 for(unsigned a=0;a<8;a++)for(unsigned b=0;b<8;b++){
   unsigned u=a|(b<<3);U t=U(1)<<u;
   unsigned n=f8(a,a)^f8(a,b)^f8(5,f8(b,b)),w=inv(n);
   unsigned out=f8(a^b,w)|(f8(b,w)<<3);
   for(int j=0;j<6;j++){
     if(u>>j&1)x[j]^=t;
     if(out>>j&1)y[j]^=t;
     if(popcount(unsigned(L[j])&a)&popcount(unsigned(R[j])&b)&1)x[j+9]^=t;
   }
   for(int j=0;j<3;j++)if(w>>j&1)x[j+6]^=t;
 }
 Bin s;for(auto t:x)assert(s.put(t));for(int j=0;j<6;j++)assert(s.put(y[j],1<<j));
 U tab[8][256];for(int i=0;i<8;i++)for(int j=0;j<256;j++)tab[i][j]=s.reduce(U(j)<<(8*i));
 U len=U(1)<<d;
 vector<U> vs(len);
 for(U i=1;i<len;i++)vs[i]=vs[i&(i-1)]^x[countr_zero(i)];
 const U mask=824536801280ULL,second=4334679113470ULL;
 for(U a=1;a<len;a++)for(U b=a+1;b<len;b++)if((a^b)>b){
   U v=vs[a]&vs[b],w=0;
   for(int i=0;i<8;i++,v>>=8)w^=tab[i][v&255];
   U key=w>>6;
   if(key==mask||key==second||key==(mask^second))cout<<key<<" "<<(w&63)<<" "<<a<<" "<<b<<" "<<(vs[a]&vs[b])<<"\n";
 }
}
