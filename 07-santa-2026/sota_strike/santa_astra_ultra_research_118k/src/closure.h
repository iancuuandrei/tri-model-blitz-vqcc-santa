#pragma once
#include "dag.h"
using Set=bitset<MAXD>;
// Canonicalize operands by value only. 1 is also available by self-division.
struct Rule {int z,a,b;char op;};
// Inverse relations corresponding to a single definition. For x*x=z, the
// inverse z/x=x is tautological and is deliberately omitted.
template<class F> void triangle(int z,int a,int b,char op,F add){
    add(z,a,b,op);
    if(a==b)return;
    switch(op){
    case '+':add(a,z,b,'-');add(b,z,a,'-');break;
    case '-':add(a,z,b,'+');add(b,a,z,'-');break;
    case '*':add(a,z,b,'/');add(b,z,a,'/');break;
    case '/':add(a,z,b,'*');add(b,a,z,'/');break;
    }
}
struct Closure{
 const Dag &g;
 vector<Rule> r;
 unordered_map<ll,int> ix;
 vector<int> all,helpers;
 Set initial,allmask,hmask;
 array<Set,MAXD> reach,block;
 vector<Set> failure;
 Closure(const Dag& d):g(d){
   for(int i=0;i<g.n;i++)if(g.enabled[i]){all.push_back(i);allmask.set(i);ix[g.v[i]]=i;
       if(i<g.s)initial.set(i);
       else if(!g.target[i]){helpers.push_back(i);hmask.set(i);}}
   for(int ii=0;ii<all.size();ii++){
      int a=all[ii];
      for(int jj=0;jj<=ii;jj++){
        int b=all[jj];
        pair_ops(g.v[a],g.v[b],g.lim,[&](ll val,char op,bool sw){
           auto it=ix.find(val);if(it==ix.end() || it->second<g.s)return;
           if(it->second!=a && it->second!=b && (val!=1 || op!='/'))r.push_back({it->second,sw?b:a,sw?a:b,op});
        });
      }
   }
   if(ix.count(1) && ix[1]>=g.s)r.push_back({ix[1],0,0,'/'});
   for(int v:all)reach[v]=(v<g.s?hmask:Set{});
   bool change;
   do {
     change=false;
     for(auto [z,a,b,op]:r){
       Set can=(reach[a]&reach[b])&~reach[z];can.reset(z);
       if(can.any()){reach[z]|=can;change=true;}
     }
   }while(change);
   for(int u:all)block[u]=hmask&~reach[u];
 }
 Set locked()const{
    Set res;
    for(int u:all)if(g.target[u])res|=block[u];
    return res;
 }
 // Construct an exact topological witness using all free relations with optional
 // new vertices and forbidden originals. Prefer the reference equations.
 bool realize(Dag& h,const Set& omit,const vector<Rule>& add, bool early=false)const{
   Set known=initial;
   h.order.clear();
   auto take=[&](int z,int a,int b,char op){
      if(!known[z] && !omit[z] && known[a] && known[b]){
         h.e[z]={a,b,op};known.set(z);h.order.push_back(z);
      }
   };
   int prev=-1;
   while(prev!=h.length()){
      prev=h.length();
      if(early)for(auto [z,a,b,o]:add)take(z,a,b,o);
      for(int u:g.order){auto [a,b,o]=g.e[u];take(u,a,b,o);}
      if(!early)for(auto [z,a,b,o]:add)take(z,a,b,o);
      for(auto [z,a,b,o]:r)take(z,a,b,o);
      if((known&g.target)==g.target){
         h.trim();return true;
      }
   }
   return false;
 }
};
// Complete arithmetic links between a fresh helper and the old values.
struct Spoke {ll y;Edge e;};
struct Star {ll y;vector<Edge> pairs;vector<Rule> edges;Set source_mask,can_start,can_open;};
vector<Star> stars(const Closure &c){
 const Dag &g=c.g;
 vector<Spoke> src;src.reserve(g.n*g.n*2);
 for(int i:c.all)for(int j:c.all){
   if(i<j)continue;
   pair_ops(g.v[i],g.v[j],g.lim,[&](ll val,char op,bool sw){
     if(!c.ix.contains(val) && (val!=1 || op!='/'))src.push_back({val,{sw?j:i,sw?i:j,op}});
   });
 }
 if(!c.ix.contains(1))src.push_back({1,{0,0,'/'}});
 sort(src.begin(),src.end(),[](auto &a,auto &b){return a.y<b.y;});
 vector<Star> out;
 for(int i=0,n=src.size(),j;i<n;i=j){
    ll y=src[i].y;j=i+1;while(j<n&&src[j].y==y)j++;
    bool twice=c.ix.contains(y+y);
    bool square=(__int128)y*y<=g.lim && c.ix.contains(y*y);
    if(j-i<2 && !twice && !square)continue;
    Star s;s.y=y;
    int k=g.n;
    auto add=[&](int z,int x,int b,char o){if(z>=g.s && z!=x && z!=b)s.edges.push_back({z,x,b,o});};
    for(int l=i;l<j;l++){
        Edge e=src[l].e;
        s.pairs.push_back(e);
        s.source_mask.set(e.a);s.source_mask.set(e.b);
        s.can_start|=c.reach[e.a]&c.reach[e.b];
        triangle(k,e.a,e.b,e.op,add);
    }
    if(twice)add(c.ix.at(y+y),k,k,'+');
    if(square)add(c.ix.at(y*y),k,k,'*');
    for(auto [z,a,b,o]:s.edges)if(z!=k){
       Set potential=c.block[z];potential.reset(z);
       if(a!=k)potential &=c.reach[a];
       if(b!=k)potential &=c.reach[b];
       s.can_open|=potential;
    }
    if(s.can_open.any())out.push_back(move(s));
 }
 return out;
}
