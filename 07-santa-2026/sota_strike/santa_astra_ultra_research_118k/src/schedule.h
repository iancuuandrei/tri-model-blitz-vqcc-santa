#pragma once
#include "dag.h"
// A cut is an ideal. Its pressure is the number of earlier nodes with a later reader.
// The instantaneous write also needs a register when it is a sink with no last-use input.
struct Sched {
 using Set=bitset<MAXD>;
 int n=0,s=0,cap=0,required=0,states=0,limit=0,deepest=0;
 int width0=0,branches=0;
 const Dag *g=nullptr;
 array<vector<int>,MAXD> children;
 array<int,MAXD> lastuse_count{},unmet{},ord{},io{},rank{};
 int len=0,live=0;
 Set done,ready;
 unordered_set<Set> fail;
 bool aborted=false;
 void init(const Dag &d,int K,int maxstates){
   g=&d;s=d.s;n=d.n;cap=K;limit=maxstates;required=d.length();aborted=false;states=deepest=branches=0;
   for(int i=0;i<n;++i){children[i].clear();lastuse_count[i]=unmet[i]=0;rank[i]=i;}
   fail.clear();done.reset();ready.reset();
   int rank_id=0;
   for(int u:d.order){rank[u]=rank_id++;
     auto [a,b,o]=d.e[u];
     children[a].push_back(u); lastuse_count[a]++;
     if(b!=a){children[b].push_back(u); lastuse_count[b]++;}
     unmet[u]=(a>=s)+(b!=a && b>=s);ready[u]=!unmet[u];
   }
   len=live=0;
   for(int u=0;u<s;u++){done[u]=true;live+=(lastuse_count[u]>0);}
 }
 inline int free_n(int u)const{
   auto [a,b,o]=g->e[u];return (lastuse_count[a]==1)+(b!=a && lastuse_count[b]==1);
 }
 inline void fire(int u){
   auto [a,b,o]=g->e[u];
   live-=!--lastuse_count[a];
   if(b!=a)live-=!--lastuse_count[b];
   live+=!children[u].empty();
   done[u]=true;ready[u]=false;ord[len++]=u;
   for(int x:children[u])if(!--unmet[x])ready[x]=true;
 }
 inline void back(int mark){
   while(len>mark){
     int u=ord[--len];ready[u]=true;done[u]=false;
     auto [a,b,o]=g->e[u];
     live-=(int)!children[u].empty();
     if(!lastuse_count[a]++)live++;
     if(b!=a && !lastuse_count[b]++)live++;
     for(int x:children[u]){unmet[x]++;ready[x]=false;}
   }
 }
 void greed(){
   for(;;){
     int u=ready._Find_first();
     for(;u<n;u=ready._Find_next(u)){
       if(free_n(u)>0 || (children[u].empty() && live<cap))break;
     }
     if(u>=n)break;
     fire(u);
   }
   deepest=max(deepest,len);
 }
 // Complete state search above a chosen prefix. Pruning never treats a timeout as a proof.
 bool search(int bound=-1){
   if(len==required || live<=bound)return true;
   if(live>=cap)return false;
   if(fail.contains(done))return false;
   if(++states>limit){aborted=true;return false;}
   int old=len;
   for(int v=ready._Find_first();v<n;v=ready._Find_next(v)){
     branches++;fire(v);greed();
     if(search(bound))return true;
     back(old);
     if(aborted)return false;
   }
   fail.insert(done);
   return false;
 }
 bool solve(Dag& d,int prefix,int K=48,int maxstates=10000,bool returns=false){
    init(d,K,maxstates);
    for(int j=0;j<prefix;j++){
      int u=d.order[j];
      if(!ready[u] || live-free_n(u)>=K)return false;
      fire(u);
    }
    greed();width0=live;
    if(returns){
       while(len<required){
         int old=live, base=len;
         if(live>=cap)return false;
         if(!search(old-1))return false;
         if(base==len)throw runtime_error("loop");
       }
    }else if(!search())return false;
    d.order.assign(ord.begin(),ord.begin()+len);
    return true;
 }
};

