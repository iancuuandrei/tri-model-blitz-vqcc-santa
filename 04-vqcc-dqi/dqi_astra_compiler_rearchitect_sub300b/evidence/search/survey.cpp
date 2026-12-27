// SPDX-License-Identifier: Apache-2.0
// Check a four-product first half with all six raw norm products available.
// Group by the exact truth-table quotient, filtering out singleton groups by multiplicity.
#define main preliminary_main
#include "quotient.cpp"
#undef main
#include <fstream>
#include <chrono>
#include <cstring>
struct Project {
 U d[64]={},rep[64]={};
 bool add(U x,U m){
  while(x){int i=countr_zero(x);if(!d[i]){d[i]=x;rep[i]=m;return true;}x^=d[i];m^=rep[i];}
  return false;
 }
 U operator()(U x){
  U m=0;while(x){int i=countr_zero(x);assert(d[i]);x^=d[i];m^=rep[i];}
  return m;
 }
};
constexpr size_t LOGN=27;
static uint8_t bucket[1<<LOGN];
inline U hashkey(U k){U v=k>>6;return (v*0xaaf34267facd0db5ULL)>>(64-LOGN);}
static U p[32768][15];
struct Slot{
 U key;unsigned a,b;
 bool operator<(const Slot& s)const{return key<s.key;}
};
template<int pass> unsigned walk(vector<Slot>&vals){
 unsigned seen=0;
 for(unsigned a=2;a<32768;++a){
    unsigned hi=bit_width(a)-1;
    auto r=p[a];
    for(unsigned j=0;j<hi;j++)if(!(a>>j&1)){
        U y=r[j];unsigned len=1u<<j;
        seen+=len;
        for(unsigned b=0;b<len;b++){
            if(b)y^=r[countr_zero(b)];
            auto &v=bucket[hashkey(y)];
            if constexpr(pass==0){
                if(v!=255)++v;
            }else if(v>=4)vals.push_back({y,a,(1u<<j)|(b^(b>>1))});
        }
    }
 }
 return seen;
}
int main(int argc,char**argv){
 init();ifstream f("receipts/orbit-planes.txt");assert(f);
 int wedge[32768]{};
 for(int a=1;a<64;a++)for(int b=a+1;b<64;b++)if((a^b)>b){
   int r=0,k=0;for(int u=0;u<6;u++)for(int v=0;v<u;v++)r|=((((a>>u)&(b>>v))^((b>>u)&(a>>v)))&1)<<k++;
   wedge[r]=64*a+b;
 }
 auto assign=[&](int a){U z=0;for(int i=0;i<6;i++)if(a>>i&1)z^=X[i];return z;};
 int st=1,en=29;if(argc>2){st=atoi(argv[1]);en=atoi(argv[2]);}
 for(int orbit=1;orbit<=en;orbit++){
   auto start=chrono::steady_clock::now();
   for(int i=0;i<6;i++){
      int x;f>>x;assert(f&&wedge[x]);int v=wedge[x];P[i]=assign(v>>6)&assign(v&63);
   }
   if(orbit<st)continue;
   vector<U> base(X,X+6);base.insert(base.end(),W,W+3);base.insert(base.end(),P,P+6);
   Project B,L;for(int i=0;i<15;i++)assert(L.add(base[i],1ull<<i));
   for(int i=0;i<6;i++)assert(L.add(Z[i],1ull<<(i+15)));
   U input[32768]={};
   for(unsigned k=1;k<32768;k++)input[k]=input[k&(k-1)]^base[countr_zero(k)];
   for(U x:base)assert(B.add(x,0));
   for(int i=0;i<6;i++)assert(B.add(Z[i],1ull<<i));
   int nb=6;for(int i=0;i<64;i++)if(B.add(U(1)<<i,1ull<<nb))nb++;
   assert(nb==49);
   for(U x:base)assert(B(x)==0);
   for(int i=0;i<6;i++)assert(B(Z[i])==(U(1)<<i));
   for(int i=0;i<15;i++)for(int j=0;j<15;j++){
      p[1<<i][j]=B(base[i]&base[j]);
   }
   for(unsigned a=1;a<32768;a++)if(a&(a-1)){
      for(int k=0;k<15;k++)p[a][k]=p[a&(a-1)][k]^p[a&-a][k];
   }
   // The zero class has no requested output component, even when only
   // a single signal out of the three is requested.
   for(int a=1;a<32768;a++){
      Project R;
      for(int j=0;j<15;j++)R.add(p[a][j],0);
      for(int j=0;j<6;j++)assert(R.add(1ull<<j,0));
   }
   memset(bucket,0,sizeof(bucket));
   vector<Slot> vals;vals.reserve(66000000);
   auto n=walk<0>(vals);assert(n==178940587u);
   assert(walk<1>(vals)==n);
   sort(vals.begin(),vals.end());
   int bound=0,large=0,good=0;
   for(size_t i=0;i<vals.size();){
      size_t e=i+1;while(e<vals.size()&&(vals[i].key>>6)==(vals[e].key>>6))e++;
      if(e>=i+4){
         Project Q;int rank=0;
         for(size_t j=i+1;j<e;j++)if(Q.add(vals[j].key^vals[i].key,0))rank++;
         bound=max(bound,rank);large++;
         if(rank>=3){
             for(size_t j=i;j<e;j++){
               auto &x=vals[j];
               U off=L((input[vals[i].a]&input[vals[i].b])^(input[x.a]&input[x.b]));
               assert((off>>15)==(x.key^vals[i].key));
               cout<<"P "<<orbit<<" "<<x.key<<" "<<x.a<<" "<<x.b<<" "<<(off&32767)<<"\n";
             }
             good++;
         }
      }
      i=e;
   }
   cout<<"orbit "<<orbit<<" tested "<<n<<" filtered_size "<<vals.size()<<" occupied_ge4 "<<large<<" max_dimension "<<bound<<" admissible "<<good<<" seconds "<<chrono::duration<double>(chrono::steady_clock::now()-start).count()<<endl;
 }
 return 0;
}
