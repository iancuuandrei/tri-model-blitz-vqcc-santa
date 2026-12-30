// SPDX-License-Identifier: Apache-2.0
// Test whether the full Gaussian stencil of 77 bilinear products admits
// fewer than the incumbent 62 products with any binary output recombination.
#include <cstdint>
#include <vector>
#include <iostream>
#include <algorithm>
#include <array>
#include <set>
#include <bit>
#include <map>
#include <cassert>
#include <unordered_map>
using namespace std;
using U=uint64_t;
struct Rep{U l=0,h=0;void flip(int j){if(j<64)l^=U(1)<<j;else h^=U(1)<<(j-64);} bool has(int j)const{return j<64?(l>>j&1):(h>>(j-64)&1);}
 int size()const{return popcount(l)+popcount(h);}
 Rep operator^(const Rep&b)const{return {l^b.l,h^b.h};}
 auto operator<=>(const Rep&)const=default;};
U w[77]; constexpr U dom=(1u<<14)-1,inner=1|4|32|64|128|2048,outer=dom^inner;
vector<int> core,fringe;set<Rep> good;
vector<pair<U,Rep>> lefts,rights;
void check(Rep supp){
 int n=supp.size();if(n<2||n>15)return;
 U p[14]{},x=0;int r=0;
 for(int i=0;i<77;i++)if(supp.has(i)){
    U v=w[i]&dom;x^=w[i];
    while(v){
      int j=countr_zero(v);if(!p[j]){p[j]=v;r++;break;}v^=p[j];
    }
 }
 assert(!x);if(r==n-1)good.insert(supp);
}
void enumcore(int at,int k,U x,Rep rows) {
 rights.push_back({x,rows});if(k<=3)lefts.push_back({x,rows});
 if(k==4)return;
 for(int i=at;i<(int)core.size();i++){auto r=rows;r.flip(core[i]);enumcore(i+1,k+1,x^w[core[i]],r);}
}
int main(){
 for(int i=0;i<77;i++){
    U a,b;cin>>a>>b;assert(a&&a<16384);w[i]=a|(b<<14);
    ((a&outer)?fringe:core).push_back(i);
 }
 assert(fringe.size()==21&&core.size()==56);
 enumcore(0,0,0,{});
 unordered_map<U,vector<Rep>> three,four;
 for(auto [u,b]:lefts)three[u].push_back(b);
 for(auto [u,b]:rights)four[u].push_back(b);
 for(auto [u,b]:lefts){auto it=four.find(u);if(it!=four.end())for(auto r:it->second) check(b^r);}
 cout<<"core-only "<<good.size()<<" triples "<<lefts.size()<<" through four "<<rights.size()<<endl;
 U x=0;Rep r{};int trials=0;
 for(int j=1;j<(1<<fringe.size());j++){
    int i=fringe[countr_zero((unsigned)j)];r.flip(i);x^=w[i];if((x&outer)||r.size()>15)continue;
    trials++;
    for(auto [z,ss]:lefts){
       auto it=three.find(z^x);if(it!=three.end())for(auto t:it->second)check(ss^r^t);
    }
 }
 cout<<"mixed candidates checked "<<trials<<" total circuits "<<good.size()<<endl;
 for(auto m:good){cout<<m.l<<" "<<m.h<<" "<<m.size()<<endl;}
}
