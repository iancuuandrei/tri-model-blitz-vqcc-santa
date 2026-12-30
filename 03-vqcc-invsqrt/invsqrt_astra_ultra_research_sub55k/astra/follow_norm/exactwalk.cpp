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

// Move in the space of EXACT routed networks. A local subword has the
// same effect on every supported state, with a coupled k=1,8,9 solve.
#include <fstream>
#include <random>
#include <sstream>
#include <map>
#include <set>
#include <numeric>
using word=array<int,17>;
static mt19937 gen;
inline int randr(int n){return uint64_t(gen())*n>>32;}
inline int bit(int n){return 1<<n;}
inline unsigned endpoint(int edge){return bit(edge>>14)|bit((edge>>10)&15);}
inline int pairmask(int a,int b){return min(a,b)<<14 | max(a,b)<<10;}
inline int pick(unsigned v){
 int n=randr(__builtin_popcount(v));
 while(n--)v&=v-1;
 return __builtin_ctz(v);
}
inline bool fire(int e,int k){return e>>k&1;}
void commute(word &w) {
 for(int m=0;m<10;m++){
  int i=randr(16);
  if(!(endpoint(w[i])&endpoint(w[i+1])))swap(w[i],w[i+1]);
 }
}
using State=array<uint8_t,11>;
State before[10],after[10];int region[11],width=0;
inline void apply(State&s,int edge){swap(s[edge>>14],s[edge>>10&15]);}
inline int trans(int v,int edge){
 int a=edge>>14,b=edge>>10&15;
 return (v==a||v==b)?v^(a^b):v;
}
void setup(word&w,int i,int len){
 int subset=0;
 for(int u=i;u<i+len;u++)subset|=endpoint(w[u]);
 width=0;
 while(subset){region[width++]=__builtin_ctz(subset);subset&=subset-1;}
 for(int k=1;k<=9;k++){
   auto &st=before[k];
   for(int a=0;a<11;a++)st[a]=a<11-k?a:15;
   for(int j=0;j<i;j++)if(fire(w[j],k))apply(st,w[j]);
   after[k]=st;
   for(int j=i;j<i+len;j++)if(fire(w[j],k))apply(after[k],w[j]);
 }
}
inline bool valid(int k,const int*edges,int r,int v){
 auto cur=before[k];
 for(int j=0;j<r;j++)if(v>>j&1)apply(cur,edges[j]);
 return cur==after[k];
}
unsigned options(int k,const int*e,int r){
 if(before[k]==after[k]){
   bool empty=true;
   for(int a=0;a<width;a++)if(before[k][region[a]]!=15)empty=false;
   if(empty)return r==5?~0u:(1u<<(1<<r))-1;
 }
 unsigned res=0;
 // Enumerate the permutations of this short replacement using a Gray sweep.
 for(int i=0;i<1<<r;i++)if(valid(k,e,r,i))res|=1u<<i;
 return res;
}
bool fit(int*e,int r){
 unsigned o[10];
 for(int k=1;k<10;k++){o[k]=options(k,e,r);if(!o[k])return false;}
 int choice[10]={};
 int p=0;
 for(auto a=o[1];a;a&=a-1)for(auto b=o[8];b;b&=b-1){
   int v=__builtin_ctz(a),u=__builtin_ctz(b);
   if(o[9]>>(v^u)&1){
     if(!randr(++p)){choice[1]=v;choice[8]=u;choice[9]=v^u;}
   }
 }
 if(!p)return false;
 for(int k=2;k<8;k++)choice[k]=pick(o[k]);
 for(int j=0;j<r;j++)for(int k=1;k<=9;k++)if(choice[k]>>j&1)e[j]|=bit(k);
 return true;
}
bool alter(word&w){
 for(int it=0;it<10;it++){
   commute(w);
   int begin=randr(16),end=begin+1;
   while(end<17&&!(endpoint(w[begin])&endpoint(w[end])))end++;
   if(end==17)continue;
   if(end>begin+1)rotate(w.begin()+begin,w.begin()+begin+1,w.begin()+end);
   begin=end-1;
   int t=randr(10);
   int r=min(17-begin,t<5?2:(t<8?3:(t==8?4:5)));
   setup(w,begin,r);
   int combos[70],nb=0;
   for(int i=0;i<width;i++)for(int j=0;j<i;j++)combos[nb++]=pairmask(region[i],region[j]);
   int e[5];
   for(int cand=0;cand<(r==2?7:12);cand++){
     bool diff=false;
     for(int j=0;j<r;j++){
        e[j]=w[begin+j]&~1023;
        if(cand>=3&&randr(3)==0)e[j]=combos[randr(nb)];
     }
     if(cand<3){
        if(cand==0)swap(e[0],e[1]);
        else if(cand==1){
          int a=e[1]>>14,b=e[1]>>10&15;
          e[1]=pairmask(trans(a,e[0]),trans(b,e[0]));
          swap(e[0],e[1]);
        }else{
          int a=e[0]>>14,b=e[0]>>10&15;
          e[0]=pairmask(trans(a,e[1]),trans(b,e[1]));
          swap(e[0],e[1]);
        }
     }else{
       if(randr(3))swap(e[randr(r)],e[randr(r)]);
       int j=randr(r);
       e[j]=combos[randr(nb)];
     }
     for(int j=0;j<r;j++)diff|=e[j]!=(w[begin+j]&~1023);
     if(!diff||!fit(e,r))continue;
     for(int j=0;j<r;j++)w[begin+j]=e[j];
     return true;
   }
 }
 return false;
}
int eval(word &a,word&b,Result *r){
 Net p={},q={};copy(a.begin(),a.end(),p.edges);copy(b.begin(),b.end(),q.edges);p.init();q.init();
 int hits=0;
 for(int t=2;t<=8;t++)if(target(p,q,t,r[t]))hits|=1<<t;
 return hits;
}
void logres(int h,word&a,word&b,Result*r){
 cout<<"hits "<<h<<" ";
 for(auto &t:{a,b}){for(int j:t)cout<<j<<" "; cout<<"| ";}
 for(int t=1;t<=8;t++)if(h>>t&1)cout<<t<<","<<r[t].x<<","<<r[t].y<<","<<r[t].terms<<" ";
 cout<<"\n";cout.flush();
}
int main(int argc,char**argv){
 vector<word> bank;
 for(auto file:{"nets.txt","reverse.txt","novel.txt","novel_mirror.txt"}){
  ifstream f(file);word w;
  while(f>>w[0]){for(int j=1;j<17;j++)f>>w[j];bank.push_back(w);}
 }
 ifstream f("groups_pair.txt");
 int i,j,h;string rest;vector<pair<int,int>> seeds;
 while(f>>i>>j>>h){
   getline(f,rest);
   if(__builtin_popcount(h)>=3)seeds.emplace_back(i,j);
 }
 gen.seed(atoi(argv[1]));int seconds=atoi(argv[2]);
 int best=0;long long moves=0;int last=0;
 Result r[10];map<int,int> ct;
 for(int round=0;;round++){
    auto [x,y]=seeds[randr(seeds.size())];if(round%4==0){x=4925;y=37477;}
    auto a=bank[x],b=bank[y];
    int h=eval(a,b,r),score=__builtin_popcount(h);
    for(int k=0;k<700;k++){
        if((++moves&1023)==0){
           int t=clock()/CLOCKS_PER_SEC;
           if(t>last+20){cerr<<t<<"s "<<moves<<" best "<<best<<" masks "<<ct.size()<<"\n";last=t;}
           if(t>=seconds)goto done;
        }
        auto p=a,q=b;
        bool branch=randr(2);
        if(!alter(branch?p:q))continue;
        if(randr(8)==0)alter(branch?q:p);
        int hit=eval(p,q,r);
        int next=__builtin_popcount(hit);
        if(next>=4&&ct[hit]++<(next==4?8:80))logres(hit,p,q,r);
        if(next>best){best=next;cerr<<"improved "<<best<<" "<<moves<<"\n";}
        if(next>=6)goto done;
        if(next>=score||randr(k<200?14:90)==0){a=p;b=q;h=hit;score=next;}
    }
 }
 done:
 cerr<<"total "<<moves<<" seconds "<<clock()/double(CLOCKS_PER_SEC)<<" best "<<best<<"\n";
 for(auto [mask,t]:ct)cerr<<mask<<" "<<t<<"\n";
#ifdef _WIN32
 PROCESS_MEMORY_COUNTERS p;GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof p);cerr<<"RSS "<<p.PeakWorkingSetSize<<"\n";
#endif
}
