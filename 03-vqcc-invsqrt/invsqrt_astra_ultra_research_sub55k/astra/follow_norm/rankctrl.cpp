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

#include <map>
#include <set>
using bits=vector<uint64_t>;
void choices(Net&n,Basis&b,int k,int label,bits&out){
 if(k<0){out[label>>6]|=1ull<<(label&63);return;}
 Basis p=b,q=b;
 if(n.set(p,k,0))choices(n,p,k-1,label*3,out);
 choices(n,b,k-1,label*3+1,out);
 if(n.set(q,k,1))choices(n,q,k-1,label*3+2,out);
}
int n3(int k){int n=1;while(k--)n*=3;return n;}
bits signature(Net&n,int t){
 Basis b;
 for(int k=9;k>=t;k--)assert(n.set(b,k,k==t));
 bits v((n3(t)+63)>>6,0ull);
 choices(n,b,t-1,0,v);return v;
}
bits dual(const bits&v,int t){
 bits out(v.size(),0);
 for(int i=0;i<n3(t);i++)if(v[i>>6]>>(i&63)&1){
    int j=0;
    for(int k=0,m=i,z=1;k<t;k++,m/=3,z*=3)j+=z*(m%3==2?2:1-m%3);
    out[j>>6]|=1ull<<(j&63);
 }
 return out;
}
bool ok(const bits&a,const bits&b){
 for(int i=0;i<(int)a.size();i++)if(a[i]&b[i])return true;
 return false;
}
int main(){
 ios::sync_with_stdio(false);cin.tie(nullptr);
 vector<Net> nets;vector<int> allow;
 while(cin){
   Net a;
   for(auto &x:a.edges)cin>>x;
   if(!cin)break;
   int m;cin>>m;if(m){a.init();nets.push_back(a);allow.push_back(m);}
 }
 using Key=array<int,8>;
 map<Key,int> entries;map<int,map<Key,int>> cache;
 vector<Key> ids(nets.size());vector<uint8_t> good[8];int cnt[8]={};
 for(int t=1;t<=8;t++){
   map<bits,int> u;
   for(int i=0;i<(int)nets.size();i++){
       bits v=signature(nets[i],t);
       auto it=u.emplace(v,(int)u.size());
       ids[i][t-1]=it.first->second;
   }
   int n=u.size();cerr<<"t "<<t<<" distinct "<<n<<" s "<<clock()/double(CLOCKS_PER_SEC)<<"\n";
   cnt[t-1]=n;auto &g=good[t-1];
   if(n>10000)return 4;
   g.resize(n*n,0);
   for(auto&[v,i]:u){
      bits d=dual(v,t);
      for(auto&[w,j]:u)if(i<=j&&ok(w,d))g[i*n+j]=g[j*n+i]=1<<(t-1);
   }
 }
 for(int i=0;i<(int)nets.size();i++)for(int j=0;j<15;j++)if(allow[i]>>j&1)cache[j].emplace(ids[i],i);
for(auto &[relation,mp]:cache){
entries=mp;
 int best=0;map<int,int> hits;
 cerr<<"distinct all "<<entries.size()<<"\n";
 vector<pair<Key,int>> lst(entries.begin(),entries.end());
 for(auto&[x,i]:lst)for(auto&[y,j]:lst)if(i<=j){
   int mask=0;
   for(int h=0;h<8;h++)mask|=good[h][x[h]*cnt[h]+y[h]];
   hits[mask]++;int score=__builtin_popcount(mask);
   best=max(best,score);
   if(score>=2 && hits[mask]<8){
      cout<<relation<<" "<<i<<" "<<j<<" "<<mask;
      for(int t=1;t<=8;t++)if(mask>>(t-1)&1){
        Result r;assert(target(nets[i],nets[j],t,r));
        cout<<" "<<t<<","<<r.x<<","<<r.y<<","<<r.terms;
      }
      cout<<"\n";
   }
 }
 cerr<<"rel "<<relation<<" best "<<best<<" seconds "<<clock()/double(CLOCKS_PER_SEC)<<"\n";
 for(auto&[mask,t]:hits)if(__builtin_popcount(mask)>=2)cerr<<"mask "<<mask<<" count "<<t<<"\n";}
#ifdef _WIN32
 PROCESS_MEMORY_COUNTERS p;GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof p);cerr<<"RSS "<<p.PeakWorkingSetSize<<"\n";
#endif
}
