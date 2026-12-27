// SPDX-License-Identifier: Apache-2.0
// Local walk on Boolean products in the exterior square. A gate stores two
// possibly mixed 24-bit linear forms and a 24-bit output fanout. Linear terms
// from x_i*x_i are free and are recovered from the diagonal before replay.
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cassert>
#include <iomanip>
#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <array>
using namespace std;
using U=uint32_t;
using V=uint64_t;
struct Gate{U a,b,w; U get(int s) const {return s==0?a:s==1?b:a^b;}};
using Net=vector<Gate>;
V seed;
U rnd(){seed^=seed<<13;seed^=seed>>7;seed^=seed<<17;return U(seed>>16);}
int pick(int n){return (V(rnd())*n)>>32;}
U mul(U a,U b){U s=0;for(;b;b>>=1){if(b&1)s^=a;a<<=1;if(a&4096)a^=0x1053;}return s;}
U val(const Net& z,U x){
 U w=0;
 for(auto [a,b,c]:z)if(popcount(a&x)&popcount(b&x)&1)w^=c;
 return w;
}
bool replay(const Net& z,bool pair,bool full=false){
 U d[24];
 for(int i=0;i<24;i++)d[i]=val(z,1u<<i);
 for(int j=0;j<24;++j)for(int i=0;i<=j;i++){
   U w=val(z,(1u<<i)^(1u<<j))^d[i]^d[j];
   U want=0;
   if(i<12&&j>=12){U a=1u<<i,b=1u<<(j-12);want=mul(a,b);if(pair)want^=mul(a,mul(b,b))<<12;}
   if(w!=want)return false;
 }
 if(!full)return true;
 const int n=z.size();
 V A[4096]={},B[4096]={},C[4096]={},D[4096]={};
 U dx[4096]={},dy[4096]={};
 for(U i=0;i<4096;i++){
   for(int k=0;k<12;k++)if((i>>k)&1){dx[i]^=d[k];dy[i]^=d[k+12];}
   for(int k=0;k<n;k++){
    auto [a,b,c]=z[k];
    A[i]|=V(popcount(i&a)&1)<<k; B[i]|=V(popcount(i&b)&1)<<k;
    C[i]|=V(popcount((i<<12)&a)&1)<<k;D[i]|=V(popcount((i<<12)&b)&1)<<k;
   }
 }
 U table[8][256]={};
 for(int g=0;g<8;g++)for(int x=1;x<256;x++){
   int k=g*8+countr_zero(U(x));
   table[g][x]=table[g][x&(x-1)]^(k<n?z[k].w:0u);
 }
 for(U y=0;y<4096;y++){
   U ys=mul(y,y),want[12];
   for(int i=0;i<12;i++)want[i]=mul(1u<<i,y)^(pair?(mul(1u<<i,ys)<<12):0u);
   U ref[4096]={};
   for(U x=0;x<4096;x++){
    if(x)ref[x]=ref[x&(x-1)]^want[countr_zero(x)];
    V t=(A[x]^C[y])&(B[x]^D[y]);U q=dx[x]^dy[y];
    for(int k=0;k<8;k++,t>>=8)q^=table[k][t&255];
    if(q!=ref[x])return false;
   }
 }
 return true;
}
void canonical(Gate& g){
 if(g.a>g.b)swap(g.a,g.b);
 auto c=g.a^g.b;
 if(c<g.b)g.b=c;
 if(g.a>g.b)swap(g.a,g.b);
}
bool mixed(U x){return (x&4095)&&(x>>12);}
bool both(Gate p){return mixed(p.a)&&mixed(p.b)&&mixed(p.a^p.b);}
bool reduce(Net& z){
 bool changed=false;
 for(int i=0;i<int(z.size());i++){
  auto &g=z[i];canonical(g);
  if(!g.w||!g.a||!g.b||g.a==g.b){z[i--]=z.back();z.pop_back();changed=true;continue;}
  for(int j=0;j<i;j++){
   auto &h=z[j];
   if(g.a==h.a&&g.b==h.b){
    h.w^=g.w;z[i--]=z.back();z.pop_back();changed=true;break;
   }
   if(g.w!=h.w)continue;
   bool done=false;
   for(int u=0;u<3&&!done;u++)for(int v=0;v<3;v++)if(g.get(u)==h.get(v)){
    h={g.get(u),g.get((u+1)%3)^h.get((v+1)%3),h.w};canonical(h);
    z[i--]=z.back();z.pop_back();changed=done=true;break;
   }
   if(done)break;
  }
 }
 return changed;
}
struct Move{int i,j,u,v;};
void walk(Net initial,int steps,bool pair,const string& name){
 assert(replay(initial,pair,true));for(auto& t:initial)canonical(t);
 int best=initial.size();Net z=initial,champ=z;
 long long moves=0,jumps=0,rank2=0,resets=0,neutral=0,checks=0;
 int last=0;
 for(int step=1;step<=steps;++step){
  if(step-last>100){z=champ;last=step;resets++;}
  // Take a random plus move even in the rigid, all-distinct symmetric chart.
  Move chosen{};int ct=0;
  auto consider=[&](int i,int j,int k,int l){if(!pick(++ct))chosen={i,j,k,l};};
  int n=z.size();
  for(int i=0;i<n;++i)for(int j=0;j<i;++j){
   auto p=z[i],q=z[j];
   if(p.w==q.w)consider(i,j,-1,0);
   U t=p.a^p.b;
   for(int l=0;l<3;l++){U v=q.get(l);if(v==p.a)consider(i,j,0,l);else if(v==p.b)consider(i,j,1,l);else if(v==t)consider(i,j,2,l);}
  }
  if(!ct || (n<best+3 && pick(16)<3)){
    if(n>=best+3){z=champ;resets++;last=step;continue;}
    int i=pick(n),j=pick(n-1);if(j>=i)j++;
    auto g=z[i];int u=pick(3);U a=g.get(u),b=g.get((u+1)%3),c=z[j].get(pick(3));
    if(pick(2)){z[i]={a,b^c,g.w};z.push_back({a,c,g.w});}
    else{
      // Force one branch to have a shared fanout, permitting
      // symplectic changes across independent operand planes.
      z[i].w^=z[j].w;z.push_back({g.a,g.b,z[j].w});
      auto h=z[j];int v=pick(3);U x=h.get(v),y=h.get((v+1)%3);
      z.back()={a^x,b,h.w};z[j]={x,y^b,h.w};
    }
    jumps++;
  }else{
    auto [i,j,u,v]=chosen;
    if(u<0){
     u=pick(3);v=pick(3);auto g=z[i],h=z[j];
     U a=g.get(u),b=g.get((u+1)%3),x=h.get(v),y=h.get((v+1)%3);
     z[i]={a^x,b,g.w};z[j]={x,y^b,h.w};
    }else{
     if(pick(2)){swap(i,j);swap(u,v);}
     auto g=z[i],h=z[j];
     z[i]={g.get(u),g.get((u+1)%3)^h.get((v+1)%3),g.w};z[j].w^=g.w;
    }
    moves++;
  }
  while(reduce(z)){}
  if(any_of(z.begin(),z.end(),both))rank2++;
  if((step&16383)==0){assert(replay(z,pair));checks++;}
  if(int(z.size())==best){if(pick(5)==0)champ=z;neutral++;}
  if(int(z.size())<best){
   assert(replay(z,pair,true));champ=z;best=z.size();last=step;
   ofstream out(name+"-"+to_string(best)+".txt");
   for(auto g:z)out<<g.a<<" "<<g.b<<" "<<g.w<<"\n";
   cerr<<name<<" improved "<<best<<" after "<<step<<" steps\n";
  }
 }
 assert(replay(champ,pair,true));
 cout<<"{\"task\":\""<<name<<"\",\"seed_and\":"<<initial.size()<<",\"best_and\":"<<best<<",\"full_replay_pairs\":16777216,\"mismatches\":0,\"steps\":"<<steps<<",\"moves\":"<<moves<<",\"plus_moves\":"<<jumps<<",\"mixed_rank2_states\":"<<rank2<<",\"restarts\":"<<resets<<",\"at_best\":"<<neutral<<",\"polynomial_rechecks\":"<<checks<<"}"<<endl;
}
int main(int argc,char** argv){
 assert(argc==4);
 seed=stoull(argv[2]);
 ifstream f(argv[1]);
 for(int pair:{1,0}){
  int n;f>>n;assert(n==(pair?62:42));Net z(n);
  for(auto &g:z){f>>g.a>>g.b>>g.w;g.b<<=12;}
  walk(z,stoi(argv[3]),pair,pair?"wronskian":"multiplier");
 }
}
