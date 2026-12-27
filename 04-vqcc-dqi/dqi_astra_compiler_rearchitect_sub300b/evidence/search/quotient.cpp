// SPDX-License-Identifier: Apache-2.0
// Exact rank <= k+2 for k selected Boolean outputs, modulo the live linear signals.
#include <bit>
#include <vector>
#include <array>
#include <unordered_map>
#include <iostream>
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
using namespace std;
using U=uint64_t;
struct Basis{
 U b[64]{};int p[64]{},rank=0;
 pair<U,int> reduce(U x,int m=0)const{
  U y=x;
  while(y){int j=63-countl_zero(y);
   if(b[j]){x^=b[j];m^=p[j];y^=b[j];}
   else y^=1ull<<j;
  }
  return {x,m};
 }
 bool add(U x,int m=0){
  auto [r,t]=reduce(x,m);if(!r)return false;int i=63-countl_zero(r);
  ++rank;b[i]=r;p[i]=t;return true;
 }
};
int mul(int x,int y){int r=0;for(;y;y>>=1){if(y&1)r^=x;x*=2;if(x>=8)x^=11;}return r;}
int inv(int x){for(int i=1;i<8;i++)if(mul(x,i)==1)return i;return 0;}
U X[6],W[3],Z[6],N[3],P[6];
void init(){
 for(int i=0;i<64;i++){
  int x=i&7,y=i>>3,n=mul(x,x)^mul(x,y)^mul(5,mul(y,y)),w=inv(n),z=mul(x,w)+8*mul(y,w);
  for(int j=0;j<6;j++){
   X[j]|=U(i>>j&1)<<i;Z[j]|=U(z>>j&1)<<i;
   int l[6]={6,2,7,1,4,5},r[6]={5,4,6,3,1,2};
   P[j]|=U(popcount(unsigned(x&l[j]))&popcount(unsigned(y&r[j]))&1)<<i;
   if(j<3){W[j]|=U(w>>j&1)<<i;N[j]|=U(n>>j&1)<<i;}
  }
 }
}
struct Term{int a,b,m; U v;};
struct Bucket{int h=0;vector<Term> t;};
int ctr[8]{},directs[8]{};
int search(vector<U> in,vector<U> out,bool verbose=false){
 Basis B;int n=in.size(),k=out.size();
 for(int i=0;i<n;i++)assert(B.add(in[i],1<<i));
 for(int i=0;i<k;i++)assert(B.add(out[i],1<<(n+i)));
 vector<U> f(1<<n);for(int i=1;i<1<<n;i++)f[i]=f[i&(i-1)]^in[countr_zero(unsigned(i))];
 unordered_map<U,Bucket> dict;
 for(int a=1;a<1<<n;a++)for(int b=a+1;b<1<<n;b++)if((a^b)>b){
  U v=f[a]&f[b];auto [r,m]=B.reduce(v);auto &d=dict[r];
  if(d.h>>(m>>n)&1)continue;
  d.h|=1<<(m>>n);d.t.push_back({a,b,m,v});
 }
 vector<U> keys;for(auto &[r,d]:dict)if(r&&d.t.size()>=2)keys.push_back(r);
 auto &zero=dict[0]; int e=popcount(unsigned(zero.h&~1));directs[min(7,e)]++;
 if(verbose)cout<<"shape "<<n<<"+"<<k<<" buckets "<<dict.size()<<" mult "<<keys.size()<<" direct "<<e<<endl;
 auto test=[&](U x,U y){
  Basis R;vector<Term> ts;int c=0;
  for(U r:{U(0),x,y,x^y}){
    auto it=dict.find(r);if(it==dict.end())continue;
    int offset=r==0?0:(r==x?1:r==y?2:3);
    for(auto g:it->second.t)if(R.add((g.m>>n)*4^offset,1<<c)){ts.push_back(g);c++;}
  }
  vector<int> coeff;
  for(int j=0;j<k;j++){auto [v,p]=R.reduce(4<<j);if(v)return false;coeff.push_back(p);}
  cout<<"found "<<c<<" products on "<<n<<" signals"<<endl;
  for(auto t:ts)cout<<t.a<<" "<<t.b<<" "<<t.m<<endl;
  for(int j=0;j<k;j++){int l=0;U v=out[j];for(int i=0;i<c;i++)if(coeff[j]>>i&1){l^=ts[i].m;v^=ts[i].v;}
    l&=(1<<n)-1;assert(f[l]==v);cout<<"out "<<coeff[j]<<" "<<l<<endl;}
  return true;
 };
 if(e>=k&&test(0,0))return k;
 for(U x:keys)if(e+int(dict[x].t.size())>=k+1&&test(x,0))return k+1;
 // If no direct, 5 gates in a 2-dimensional quotient require two repeated
 // buckets, or one bucket with >=3 different target offsets and a 3rd bucket.
 for(auto x:keys){
  if(e+int(dict[x].t.size())>=k){
   for(auto &[y,d]:dict)if(y&&x!=y&&dict.count(x^y)&&test(x,y))return k+2;
  }
  for(auto y:keys)if(x<y){
   auto p=dict.find(x^y);int t=p==dict.end()?0:p->second.t.size();
   if(e+int(dict[x].t.size()+dict[y].t.size())+t>=k+2&&test(x,y))return k+2;
  }
 }
 return k+3;
}
int main(){
 init();
 for(int m=0;m<512;m++){
  vector<U> in{Z[0],Z[1],Z[2],W[0],W[1],W[2],X[3],X[4],X[5]};
  for(int i=0;i<9;i++)if(m>>i&1)in[6+i/3]^=X[i%3];
  int h=search(in,{Z[3],Z[4],Z[5]},m==0);
  ctr[h]++;
  if(h<=5){cout<<"m="<<m<<endl;break;}
 }
 cout<<"Histogram ";for(int i:ctr)cout<<i<<" ";cout<<endl;return 0;
}
