#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <chrono>
#include <stdexcept>
using namespace std;
using ll=int64_t;
using U=uint64_t;
constexpr int MAXD=384;
struct Rng {
 U x;
 Rng(U seed=20261227):x(seed?seed:13){}
 inline U rng(){x^=x<<13;x^=x>>7;x^=x<<17;return x;}
 inline int pick(int n){return (unsigned __int128)rng()*n>>64;}
 inline double unit(){return (rng()>>11)*0x1p-53;}
};
struct Edge{int a=-1,b=-1; char op='?'; bool operator==(const Edge&)const=default;};
inline ll eval(char op,ll x,ll y,ll L){
 switch(op){
 case '+':return x+y<=L?x+y:0;
 case '-':return x>y?x-y:0;
 case '*':{__int128 v=(__int128)x*y;return v<=L?(ll)v:0;}
 case '/':return y&&x%y==0?x/y:0;
 }return 0;
}
template<class F> inline void pair_ops(ll x,ll y,ll lim,F fn){
 if(x+y<=lim)fn(x+y,'+',false);
 if(x>y)fn(x-y,'-',false);
 if(x<y)fn(y-x,'-',true);
 if(x>1 && y>1 && (__int128)x*y<=lim)fn(x*y,'*',false);
 if(x>=y && y>1 && x%y==0)fn(x/y,'/',false);
 if(y>x && x>1 && y%x==0)fn(y/x,'/',true);
}
struct Dag {
 string id;
 int s=0,m=0,k=48,n=0;
 ll lim=0;
 array<ll,MAXD> v{};
 array<Edge,MAXD> e{};
 vector<ll> t;
 bitset<MAXD> target,enabled;
 vector<int> order;
 void read(string name, bool merge=true,string folder="data"){
   id=name; ifstream in(folder+"/"+name+".txt");int len=0;
   if(!(in>>s>>m>>len>>k>>lim)||len+s>MAXD)throw runtime_error("bad input "+name);
   n=s+len; t.resize(m); enabled.reset(); target.reset(); order.clear();
   unordered_map<ll,int> ix;int orig[MAXD];
   for(int i=0;i<s;i++){in>>v[i];ix[v[i]]=orig[i]=i;enabled[i]=true;}
   for(auto &z:t)in>>z;
   for(int i=s;i<n;i++){
     auto &[a,b,op]=e[i];in>>op>>a>>b>>v[i];
     if(!in || a>=i || b>=i || eval(op,v[a],v[b],lim)!=v[i])throw runtime_error("broken data");
     a=orig[a];b=orig[b];
     auto [it,ok]=ix.emplace(v[i],i);
     orig[i]=merge?it->second:i;
     if(orig[i]==i){order.push_back(i);enabled[i]=true;}
   }
   for(auto z:t)target.set(ix.at(z));
 }
 int length()const{return (int)order.size();}
 bool isroot(int a)const{return target[a]||a<s;}
 void trim(){
    auto need=target;
    for(int j=length()-1;j>=0;--j)if(need[order[j]]){auto [a,b,o]=e[order[j]];need[a]=need[b]=true;}
    for(int j=0;j<s;j++)need[j]=1;
    enabled=need;
    erase_if(order,[&](int i){return !need[i];});
 }
 int replay(string outpath="", int regcap=48)const{
    array<int,MAXD> last,reg;
    last.fill(-1);reg.fill(-1);
    for(int i=0;i<length();i++){auto [a,b,o]=e[order[i]];last[a]=last[b]=i;}
    U free=(U(1)<<regcap)-1;
    unordered_set<ll> present;
    for(int i=0;i<s;i++){reg[i]=i;if(last[i]>=0)free^=U(1)<<i;present.insert(v[i]);}
    int peak=s;
    string out="[";
    for(int i=0;i<length();i++){
       int u=order[i];auto [a,b,o]=e[u];
       if(reg[a]<0 || reg[b]<0 || !v[u] || eval(o,v[a],v[b],lim)!=v[u])throw runtime_error("invalid computation");
       const int x=reg[a],y=reg[b];
       if(last[a]==i){free|=U(1)<<x;reg[a]=-1;}
       if(last[b]==i){free|=U(1)<<y;reg[b]=-1;}
       if(!free)return regcap+1;
       int z=countr_zero(free);free^=U(1)<<z;reg[u]=z;
       peak=max(peak,regcap-popcount(free));
       if(last[u]<0){free|=U(1)<<z;reg[u]=-1;}
       present.insert(v[u]);
       if(!outpath.empty()){
         if(i)out+=",";
         out+="[\""+string(1,o)+"\","+to_string(x)+","+to_string(y)+","+to_string(z)+"]";
       }
    }
    for(ll a:t)if(!present.count(a))throw runtime_error("missing target");
    if(!outpath.empty()){ofstream f(outpath);if(!f)throw runtime_error("write");f<<out<<"]\n";}
    return peak;
 }
 vector<int> width()const{
    vector<int> w; array<int,MAXD> use{};
    for(int i:order){use[e[i].a]++;use[e[i].b]++;}
    int live=0;
    for(int i=0;i<s;i++)live+=(use[i]>0);
    for(int i:order){
       int before=live;
       if(!--use[e[i].a])live--;
       if(!--use[e[i].b])live--;
       w.push_back(max(before,live+1));
       live+=(use[i]>0);
    }
    return w;
 }
 vector<int> topo()const{
    vector<int> ans; bitset<MAXD> known;for(int u=0;u<s;u++)known[u]=true;
    while(1){
      int l=ans.size();
      for(int u:order)if(!known[u] && known[e[u].a] && known[e[u].b]){ans.push_back(u);known[u]=true;}
      if(l==(int)ans.size())break;
    }
    return ans;
 }
};
inline vector<string> names(string path="cohort.txt"){
 ifstream f(path);vector<string> v;string a;while(f>>a)v.push_back(a);return v;
}
inline double seconds(){return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();}

