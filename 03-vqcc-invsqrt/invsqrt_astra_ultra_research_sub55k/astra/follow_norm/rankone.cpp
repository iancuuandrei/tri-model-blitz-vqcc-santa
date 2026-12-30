// Reachable linear forms across all switches, and a bilinear subset test.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <array>
#include <iostream>
#include <algorithm>
#include <cassert>
#include <vector>
#include <string>
#include <ctime>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif
using namespace std;
struct Basis{
 // bit 0 is constant one
 uint32_t rows[29]={};
 bool add(uint32_t v){
  while(v){
   int i=31-__builtin_clz(v);
   if(!i)return false;
   if(!rows[i]){rows[i]=v;break;}
   v^=rows[i];
  }return true;
 }
 uint32_t sol(){
  uint32_t v=1;
  for(int i=1;i<=28;i++)if(__builtin_parity(rows[i]&v))v|=1u<<i;
  return v>>1;
 }
};
struct Net{
 int edges[17];
 uint32_t vec[10][11]={};
 void init(){
  for(int k=0;k<10;k++){
   int cur[11];int m=11-k;
   for(int i=0;i<11;i++){cur[i]=i<m?i:-1;vec[k][i]=1u<<(i+1);}
   for(int j=0;j<17;j++){
    int e=edges[j];
    if(!((e>>k)&1))continue;
    int a=e>>14,b=e>>10&15;
    assert(a<11&&b<11&&a!=b);
    swap(cur[a],cur[b]);
    for(int h:{a,b})if(cur[h]>=0)vec[k][cur[h]]^=1u<<(j+12);
   }
   for(int i=0;i<11;i++)assert(cur[i]==(i>=k?i-k:-1));
  }
 }
 bool set(Basis& B,int k,int targ){
  int m=11-k;
  for(int i=0;i<m;i++)if(!B.add(vec[k][i]^(targ&&i==m-1)))return false;
  return true;
 }
};
struct Result {unsigned x,y;int terms;};
bool pair_rec(Net&a,Net&b,Basis&p,Basis&q,int k,int lead,Result&res){
 if(k<0){
  res={p.sol(),q.sol(),lead};return true;
 }
 // Need a zero in one factor or both equal to the leading bit.
 Basis pp=p;
 if(a.set(pp,k,0)&&pair_rec(a,b,pp,q,k-1,lead,res))return true;
 Basis qq=q;
 if(b.set(qq,k,0)&&pair_rec(a,b,p,qq,k-1,lead,res))return true;
 pp=p;qq=q;
 return a.set(pp,k,1)&&b.set(qq,k,1)&&pair_rec(a,b,pp,qq,k-1,lead|(1<<k),res);
}
bool target(Net&a,Net&b,int t,Result&res){
 Basis p,q;
 for(int k=9;k>=t;k--)if(!a.set(p,k,k==t)||!b.set(q,k,k==t))return false;
 return pair_rec(a,b,p,q,t-1,1<<t,res);
}
int main(int argc,char**argv){
 ios::sync_with_stdio(false);cin.tie(nullptr);
 int count=0,tally[11]={},hits[256]={};int best=0;
 vector<Net> nets;
 while(cin){
   Net a;
   for(auto &x:a.edges)cin>>x;
   if(!cin)break;
   a.init();nets.push_back(a);
 }
 for(int id=0;id<(int)nets.size();id++){
   Net &a=nets[id];
   int score=0,mask=0;
   Result r[10];
   for(int t=1;t<=8;t++)if(target(a,a,t,r[t])){
      mask|=1<<(t-1);tally[t]++;score++;
   }
   if(score){
      cout<<id<<" "<<mask;
      for(int t=1;t<=8;t++)if(mask>>(t-1)&1)cout<<" "<<t<<","<<r[t].x<<","<<r[t].y<<","<<r[t].terms;
      cout<<"\n";
   }
   hits[mask]++;best=max(best,score);count++;
 }
 cerr<<"networks "<<count<<" best "<<best<<" seconds "<<clock()/double(CLOCKS_PER_SEC)<<"\n";
 for(int i=1;i<=8;i++)cerr<<i+1<<" hits "<<tally[i]<<"\n";
 for(int i=0;i<256;i++)if(hits[i])cerr<<"mask "<<i<<" count "<<hits[i]<<"\n";
#ifdef _WIN32
 PROCESS_MEMORY_COUNTERS p;GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof p);cerr<<"RSS "<<p.PeakWorkingSetSize<<"\n";
#endif
}
