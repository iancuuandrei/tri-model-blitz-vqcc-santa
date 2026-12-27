// SPDX-License-Identifier: Apache-2.0
// Check every independent three-row binary input plane and three-row output plane.
#include <cstdint>
#include <array>
#include <bit>
#include <iostream>
#include <vector>
#include <set>
#include <algorithm>
using U=uint64_t;
using V=std::array<int,3>;
unsigned mul(unsigned x,unsigned y){
 unsigned z=0;
 for(;y;y>>=1,x=(x<<1)^((x&4)?11:0))if(y&1)z^=x;
 return z;
}
struct Lin{
 U a[64]={},b[64]={};
 bool reduce(U x,U &y,bool insert=false){
  while(x){int i=std::countr_zero(x);
   if(!a[i]){if(insert){a[i]=x;b[i]=y;}return false;}
   x^=a[i];y^=b[i];
  }return true;
 }
};
int rank(U mask){
 unsigned a[9]={};int k=9;
 for(int i=0;i<9;i++)for(int j=i+1;j<9;j++,k++)if(mask>>k&1){a[i]^=1u<<j;a[j]^=1u<<i;}
 int r=0;
 for(int i=0;i<9;i++)if(a[i]){
   auto p=a[i]&-a[i];r++;
   for(int j=i+1;j<9;j++)if(p&a[j])a[j]^=a[i];
 }
 return r/2;
}
int main(){
 U X[64]={},Z[64]={},W[8]={};
 for(int x=0;x<64;x++){
  int a=x&7,b=x>>3;
  int n=mul(a,a)^mul(a,b)^mul(5,mul(b,b));
  int w=1;for(int j=0;j<6;j++)w=mul(w,n);
  int z=mul(a,w)|(mul(b,w)<<3);
  for(unsigned i=1;i<64;i++){
    X[i]|=U(std::popcount(i&x)&1)<<x;
    Z[i]|=U(std::popcount(i&z)&1)<<x;
    if(i<8)W[i]|=U(std::popcount(i&w)&1)<<x;
  }
 }
 std::vector<V> planes;
 for(int i=1;i<64;i++)for(int j=i+1;j<64;j++)if((i^j)>j)
  for(int k=j+1;k<64;k++)if((i^k)>k&&(j^k)>k&&(i^j^k)>k)planes.push_back({i,j,k});
 if(planes.size()!=1395)return 2;
 std::set<V> validout; int tested=0,injective=0,quadratic=0,excl=0,minrank=99,maxnull=0,possible=0;
 std::array<int,32> hist={};
 for(auto o:planes){
    Lin basis;
    U tmp=0;for(int m:o)basis.reduce(m,tmp,true);
    int h[3]={},nh=0;
    for(int j=1;j<64;j*=2)if(!basis.reduce(j,tmp,true))h[nh++]=j;
    if(nh!=3)return 3;
    for(auto inp:planes){
        ++tested;
        U sig[9]={X[inp[0]],X[inp[1]],X[inp[2]],W[1],W[2],W[4],Z[o[0]],Z[o[1]],Z[o[2]]};
        U used[8]={};
        bool valid=true;
        for(int x=0;x<64;x++){
           int t=0;for(U v:sig)t=(t<<1)|((v>>x)&1);
           U bit=U(1)<<(t%64);if(used[t>>6]&bit){valid=false;break;}used[t>>6]|=bit;
        }
        if(!valid)continue;
        ++injective;
        Lin L;U null[45]={};int dim=0,idx=0;
        auto put=[&](U x){U z=U(1)<<idx++;if(L.reduce(x,z,true))null[dim++]=z;};
        for(auto v:sig)put(v);
        for(int i=0;i<9;i++)for(int j=i+1;j<9;j++)put(sig[i]&sig[j]);
        U sol[3]={};
        if(!(L.reduce(Z[h[0]],sol[0])&&L.reduce(Z[h[1]],sol[1])&&L.reduce(Z[h[2]],sol[2])))continue;
        validout.insert(o);std::cout<<o[0]<<" "<<o[1]<<" "<<o[2]<<" "<<inp[0]<<" "<<inp[1]<<" "<<inp[2]<<"\n";++quadratic;maxnull=std::max(dim,maxnull);
        if(dim>18)return 4;
        int sum=0;
        for(int m=1;m<8;m++){
          U z=0;for(int j=0;j<3;j++)if(m>>j&1)z^=sol[j];
          int lo=rank(z);
          for(int k=1;k<(1<<dim);k++){z^=null[std::countr_zero(unsigned(k))];lo=std::min(lo,rank(z));}
          sum+=lo;
        }
        hist[sum]++;minrank=std::min(minrank,sum);
        if(sum>20)excl++;else{
         if(possible<3)std::cerr<<"open "<<o[0]<<" "<<o[1]<<" "<<o[2]<<" "<<inp[0]<<" "<<inp[1]<<" "<<inp[2]<<" sum "<<sum<<"\n";
         possible++;
        }
    }
 }
 std::cerr<<"pairs "<<tested<<" injective "<<injective<<" quadratic "<<quadratic<<" excluded "<<excl<<" possible "<<possible<<" minsum "<<minrank<<" maxnull "<<maxnull<<"\n";
 for(int i=0;i<32;i++)if(hist[i])std::cerr<<"sum "<<i<<" count "<<hist[i]<<"\n";
}


