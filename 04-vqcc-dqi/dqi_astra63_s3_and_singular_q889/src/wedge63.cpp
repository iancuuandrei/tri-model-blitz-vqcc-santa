// SPDX-License-Identifier: Apache-2.0
// Project each pair of binary GF(4096) input forms through the quotient
// of the 144-dimensional product space by the 20 G-side corrections (exterior products, ignoring linear terms).
#include <cstdint>
#include <algorithm>
#include <vector>
#include <map>
#include <bit>
#include <iostream>
#include <array>
#include <cassert>
#include <iomanip>
using namespace std;
using U=uint64_t;
struct B{
 U a=0,b=0,c=0;
 B operator^(const B&v)const{return {a^v.a,b^v.b,c^v.c};}
 auto operator<=>(const B&)const=default;
 bool bit(int j)const{return ((j<64?a:j<128?b:c)>>(j%64))&1;}
 int last()const{return c?191-countl_zero(c):b?127-countl_zero(b):a?63-countl_zero(a):-1;}
};
B col[144];U label[144];U vals[20];
B unit(int i){
 U a=1ULL<<(i%64);
 return i<64?B{a,0,0}:i<128?B{0,a,0}:B{0,0,a};}
B prod(int a,int b){
 B q{};while(a){int j=countr_zero(unsigned(a));a&=a-1;
 int x=b;while(x){int k=countr_zero(unsigned(x));x&=x-1;q=q^unit(12*j+k)^unit(12*k+j);}}return q;}
pair<B,U> query(int id){
 B v=prod(id>>12,id&4095);U c=0;
 for(int k=143;k>=0;k--)if(label[k]&&v.bit(k)){v=v^col[k];c^=label[k];}
 return {v,c};}
int main(){
 for(int i=0;i<20;i++){int a,b;cin>>a>>b>>vals[i];B v=prod(a,b);
 U mask=1ULL<<i;while(1){int k=v.last();assert(k>=0);if(!label[k]){label[k]=mask;col[k]=v;break;}v=v^col[k];mask^=label[k];}}
 U cc[144]{};U mix=1234567;
 for(int i=0;i<144;i++){
  if(!label[i]){mix^=mix<<13;mix^=mix>>7;mix^=mix<<17;cc[i]=mix&~U(0xffffff);}
  else for(int j=0;j<i;j++)if(col[i].bit(j))cc[i]^=cc[j];
 }
 vector<U> vs;vs.reserve(4095*4094/6);
 U form[12]{},rs[4096]{};
 for(int i=1;i<4096;i++){
   int a=i^(i>>1),k=12*countr_zero(unsigned(i));
   for(int j=0;j<12;j++)form[j]^=cc[k+j]^cc[12*j+k/12];
   for(int b=1;b<4096;b++){U z=rs[b&(b-1)]^form[countr_zero(unsigned(b))];rs[b]=z;if(b>a&&(b^a)>b)vs.push_back(z|(a<<12)|b);}
 }
 sort(vs.begin(),vs.end());
 map<int,int> sizes;int dup=0;map<pair<int,int>,int> kinds;
 for(size_t i=0,j=0;i<vs.size();i=j){
   j=i+1;while(j<vs.size()&&((vs[j]^vs[i])>>24)==0)j++;
   if(j-i==1){sizes[1]++;continue;}
   map<B,vector<pair<int,U>>> exact;
   for(size_t k=i;k<j;k++){int id=vs[k]&0xffffff;auto [x,t]=query(id);exact[x].emplace_back(id,t);}
   dup+=exact.size()-1;
   for(auto &[x,g]:exact){
      if(x==B{}){
          cerr<<"inside "<<g.size()<<"\n";
          cout<<"core";for(auto [id,t]:g)if(popcount(t)>1)cout<<" "<<t;cout<<"\n";continue;
      }
      int m=g.size();sizes[m]++;if(m==1)continue;
      U support=0;for(auto [id,t]:g)support|=t^g[0].second;
      kinds[{m,popcount(support)}]++;
      if(m>=2){cout<<"extension";for(auto [id,t]:g)cout<<" "<<id<<" "<<(t^g[0].second);cout<<"\n";}
   }
 }
 cerr<<"exact collision partitions "<<dup<<"\n";
 for(auto [m,n]:sizes)cerr<<"size "<<m<<" count "<<n<<"\n";
 for(auto [v,n]:kinds)cerr<<"class "<<v.first<<" support "<<v.second<<" count "<<n<<"\n";
}
