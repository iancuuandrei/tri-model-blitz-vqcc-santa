// SPDX-License-Identifier: Apache-2.0
// Recover the six-helper GF(64) inverse straight from the admissible norm
// planes. All 64*8 inputs of its scaling layer are checked independently.
#include <bit>
#include <vector>
#include <array>
#include <cstdlib>
#include <cassert>
#include <fstream>
#include <iostream>
using namespace std;
int parity(int x){return popcount(unsigned(x))&1;}
int mul(int x,int y,int poly=11){
 int z=0;for(;y;y>>=1){if(y&1)z^=x;x*=2;if(x>=bit_floor(unsigned(poly)))x^=poly;}return z;
}
int wedge(int a,int b){
 int r=0,k=0;for(int i=0;i<6;i++)for(int j=0;j<i;j++)
  r|=((((a>>i)&(b>>j))^((b>>i)&(a>>j)))&1)<<k++;
 return r;
}
int pairbit(int x,int a,int b){return parity(x&a)&parity(x&b);}
int norm(int x){
 int a=x&7,b=x>>3;
 return mul(a,a)^mul(a,b)^mul(5,mul(b,b));
}
int correction(int x){return pairbit(x,5,51)^pairbit(x,6,46);}
int main(int argc,char**argv){
 assert(argc==2);ifstream in(argv[1]);assert(in);
 pair<int,int> planes[32768]{};
 for(int a=1;a<64;a++)for(int b=a+1;b<64;b++)if((a^b)>b)planes[wedge(a,b)]={a,b};
 array<int,6> p{},chosen{};int seen=0,num=0;
 int raw=wedge(5,51)^wedge(6,46);
 while(in>>p[0]>>p[1]>>p[2]>>p[3]>>p[4]>>p[5]){
  seen++;for(int i=1;i<64;i++){
   int u=0;for(int j=0;j<6;j++)if(i>>j&1)u^=p[j];
   if(u==raw)chosen=p,num++;
  }
 }
 assert(seen==8904&&num==1);
 cout<<"selected "<<num<<" norm span of "<<seen<<endl;
 int weights[6]{},lin[6]{};
 auto rawbits=[&](int x){
  int value=0;
  for(int j=0;j<6;j++){auto [a,b]=planes[chosen[j]];value|=pairbit(x,a,b)<<j;}
  return value;
 };
 auto want=[](int x){return norm(x)|(correction(x)<<3);};
 for(int j=0;j<4;j++){
  int count=0;
  for(int k=0;k<64;k++){
   auto val=[&](int x){return parity(k&rawbits(x))^(want(x)>>j&1);};
   bool ok=true;
   for(int a=0;a<6;a++)for(int b=0;b<a;b++)if(val(1<<a)^val(1<<b)^val((1<<a)|(1<<b)))ok=false;
   if(!ok)continue;
   count++;
   for(int bit=0;bit<6;bit++){
    if(k>>bit&1)weights[bit]^=1<<j;
    lin[bit]^=val(1<<bit)<<j;
   }
  }
  assert(count==1);
 }
 for(int j=0;j<6;j++){
  auto [a,b]=planes[chosen[j]];cout<<"gate "<<a<<" "<<b<<" "<<weights[j]<<" linear "<<lin[j]<<"\n";
 }
 int rows[6]={17,8,54,32,58,28},back[6]={53,46,22,2,52,8};
 auto apply=[](int *mat,int x){int z=0;for(int j=0;j<6;j++)z|=parity(mat[j]&x)<<j;return z;};
 for(int x=0;x<64;x++){
  int t=0;for(int j=0;j<6;j++){
   if(x>>j&1)t^=lin[j];
   if(rawbits(x)>>j&1)t^=weights[j];
  }
  assert(t==want(x));
  int a=x&7,b=x>>3;
  for(int w=0;w<8;w++){
   int z=t>>3;
   auto g=[&](int l,int r,int weight){if((parity(l&x)^parity(6&w))&(parity(r&x)^parity(5&w)))z^=weight;};
   g(54,27,7);g(45,54,6);g(24,40,8);g(48,24,55);g(40,48,62);
   const int e[3]={1,7,4},h[3]={2,5,4},l[3]={1,6,7};
   for(int j=0;j<3;j++){
    if(parity(w&e[j])){if(parity(a&e[j]))z^=h[j];if(parity(b&e[j]))z^=h[j]<<3;}
    if(a>>j&1)z^=l[j];
    if(b>>j&1)z^=l[j]<<3;
   }
   assert(z==(mul(a,w)^(mul(b,w)<<3)));
   if((!x&&!w)||mul(t&7,w)==1){
    int s=apply(back,x);assert(apply(rows,s)==x);
    int ans=apply(back,z^(z>>3));
    assert(s?mul(s,ans,0x43)==1:ans==0);
   }
  }
 }
 cout<<"512 scaling cases, 64 field reciprocals verified"<<endl;
}