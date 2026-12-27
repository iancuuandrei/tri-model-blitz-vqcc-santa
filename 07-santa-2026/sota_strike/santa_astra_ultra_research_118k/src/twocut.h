#pragma once
#include "closure.h"
#include <sstream>
struct Flat {
 vector<ll> key;
 vector<int> val;
 U m;
 void init(size_t count){
   m=bit_ceil(U(4*count+4))-1;key.assign(m+1,0);val.assign(m+1,-1);
 }
 inline U hash(ll v)const{return (U(v)*11995408973635179863ULL)>>(64-countr_zero(m+1));}
 void put(ll v,int idx){
   U pos=hash(v);while(key[pos] && key[pos]!=v)pos=(pos+1)&m;
   key[pos]=v;val[pos]=idx;
 }
 inline int get(ll v)const{
   U pos=hash(v);while(key[pos]){
      if(key[pos]==v)return val[pos];
      pos=(pos+1)&m;
   }
   return -1;
 }
};
struct Choice {
 ll value=0;
 int start=0,end=0,rels=0;
 Set make,open;
};
// Pattern variable P for a single fresh value. Old indices are 0..n-1.
// A pair of new values shares zero or more inverse arithmetic relations.
struct Deck {
    const Dag& g;
    const Closure& c;
    Flat old,lookup;
    vector<Choice> card;
    vector<Rule> pool;
    vector<int> multi,direct;
    array<Set,MAXD> known0,grant;
    struct Arc{int other,z;};
    array<vector<Arc>,MAXD> arcs;
    int x,y;
    Deck(const Closure& input):g(input.g),c(input),x(g.n),y(g.n+1){
       assert(y<MAXD);old.init(g.n);
       for(int i:c.all)old.put(g.v[i],i);
       for(auto [z,a,b,o]:c.r){
         arcs[a].push_back({b,z});if(a!=b)arcs[b].push_back({a,z});
       }
       for(int d:c.helpers)for(int u:c.all)if(c.reach[u][d])known0[d].set(u);
       for(int q:c.all)if(q>=g.s){
         // If just one old output q is injected then only these omissions can possibly work.
         for(int d:c.helpers)if(d!=q && !known0[d][q]){
            Set allowed=known0[d];int todo[MAXD],n=0;
            allowed[q]=true;todo[n++]=q;
            while(n){
                int f=todo[--n];
                for(auto [b,z]:arcs[f])if(!allowed[z] && z!=d && allowed[b]){
                    allowed[z]=true;todo[n++]=z;
                }
            }
            if((allowed&g.target)==g.target)grant[q].set(d);
         }
       }
       vector<Spoke> src;
       src.reserve(g.n*g.n*2);
       for(int i:c.all)for(int j:c.all){
          if(i<j)continue;
          pair_ops(g.v[i],g.v[j],g.lim,[&](ll v,char op,bool sw){
             if(old.get(v)<0 && (v!=1 || op!='/'))src.push_back({v,{sw?j:i,sw?i:j,op}});
          });
       }
       if(old.get(1)<0)src.push_back({1,{0,0,'/'}});
       for(int i:c.all){
          ll a=g.v[i];
          if(a%2==0 && old.get(a/2)<0)src.push_back({a/2,{i,i,'D'}});
          ll q=ll(sqrt((long double)a)+0.5L);
          if(q*q==a && old.get(q)<0)src.push_back({q,{i,i,'S'}});
       }
       sort(src.begin(),src.end(),[](auto &a,auto &b){return a.y<b.y;});
       lookup.init(src.size());card.reserve(src.size());pool.reserve(src.size()*3);
       for(int i=0,n=src.size(),j;i<n;i=j){
          ll v=src[i].y;j=i+1;while(j<n && src[j].y==v)j++;
          Choice h;h.value=v;h.start=int(pool.size());h.rels=j-i;
          auto add=[&](int z,int a,int b,char o){
              if(z<g.s || z==a || z==b)return;
              pool.push_back({z,a,b,o});
              if(z==x)h.make|=c.reach[a]&c.reach[b];
              else{
                 Set mask=c.block[z];mask.reset(z);
                 if(a!=x)mask&=c.reach[a];
                 if(b!=x)mask&=c.reach[b];
                 h.open|=mask;
              }
          };
          for(int l=i;l<j;l++){
              auto [a,b,o]=src[l].e;
              if(o=='D')add(a,x,x,'+');
              else if(o=='S')add(a,x,x,'*');
              else triangle(x,a,b,o,add);
          }
          h.end=int(pool.size());
          int u=card.size();
          if(h.make.any())direct.push_back(u);
          if(h.rels>=2 && any_of(pool.begin()+h.start,pool.end(),[&](Rule r){return r.z==x;}))multi.push_back(u);
          lookup.put(v,u);card.push_back(h);
       }
    }
};
struct Cross {
  int rels=0,n=0;
  Rule rules[32];
  Set toX,toY,out;
  void join(const Deck& t,ll a,ll b){
     auto& c=t.c;int x=t.x,y=t.y;
     auto add=[&](int z,int u,int v,char op){
        if(z<t.g.s || z==u || z==v)return;
        rules[n++]={z,u,v,op};
        if(z==x)toX|=(u==y && v==y)?c.hmask:c.reach[u==y?v:u];
        else if(z==y)toY|=(u==x && v==x)?c.hmask:c.reach[u==x?v:u];
        else {Set q=c.block[z];q.reset(z);out|=q;}
     };
     pair_ops(a,b,t.g.lim,[&](ll v,char op,bool sw){
        int i=t.old.get(v);
        if(i>=0){rels++;triangle(i,sw?y:x,sw?x:y,op,add);}
     });
     if(a+a==b){rels++;add(y,x,x,'+');}
     if(b+b==a){rels++;add(x,y,y,'+');}
     if((__int128)a*a==b){rels++;add(y,x,x,'*');}
     if((__int128)b*b==a){rels++;add(x,y,y,'*');}
  }
};
struct Counts {
   long long unlinked=0,linked=0,orphan=0,tests=0,passes=0,singles=0,triples=0,relaxed=0,legal=0;
};
struct Two {
 const Dag& g;
 Closure c;
 Deck t;
 Counts cnt;
 int k;
 vector<Rule> ex;
 string tag;
 ofstream near;
 int repeatLimit=20000;
 set<tuple<ll,ll,int,int>> saved;
 int best;
 Two(const Dag& input,int req=3,string name="two"):g(input),c(g),t(c),k(req),tag(name),best(g.length()+3){
    if(c.locked()!=c.hmask)throw runtime_error("base graph not irreducible");
    ex.reserve(100);
    if(k==2)near.open("results/"+g.id+"_"+tag+".txt");
 }
 inline bool single(int d)const{
    Set have=t.known0[d];
    int stack[MAXD],n=0;
    for(;;){
      bool changed=false;
      for(auto [z,a,b,o]:ex)if(!have[z] && have[a] && have[b] && z!=d){
         have[z]=true;changed=true;
         if(z<g.n)stack[n++]=z;
      }
      if(!changed)break;
      while(n){
         int a=stack[--n];
         for(auto [b,z]:t.arcs[a])if(!have[z] && have[b] && z!=d){
            have[z]=true;stack[n++]=z;
         }
      }
      if((have&g.target)==g.target)return true;
    }
    return false;
 }
 void admit(const Choice &a,const Choice &b,const Set& omit){
    cnt.triples++;Dag h=g;h.v[h.n++]=a.value;h.v[h.n++]=b.value;
    if(!c.realize(h,omit,ex))return;
    if(k==2 && !saved.insert({a.value,b.value,(int)omit._Find_first(),(int)omit._Find_next(omit._Find_first())}).second)return;
    cnt.relaxed++;
#ifdef ORACLE_TEST
    test_emit(a.value,b.value,omit);
    return;
#endif
    best=min(best,h.length());
    if(k==2){
       if(saved.size()<=size_t(repeatLimit))near<<a.value<<" "<<b.value<<" "<<omit._Find_first()<<" "<<omit._Find_next(omit._Find_first())<<"\n";
       return;
    }
    string stem="results/"+g.id+"_"+tag+"_"+to_string(cnt.relaxed);
    ofstream f(stem+".witness");f<<a.value<<" "<<b.value<<"\n";
    for(int u:c.helpers)if(omit[u])f<<u<<" ";
    f<<"\n";
    for(int u:h.order){auto [x,y,o]=h.e[u];f<<u<<" "<<o<<" "<<x<<" "<<y<<" "<<h.v[u]<<"\n";}
    if(h.replay(stem+".json")<=48)cnt.legal++;
 }
 void test(const Choice &a,const Choice &b,Set F,const Cross *cr){
    if(F.count()<size_t(k))return;
    cnt.tests++;
    ex.clear();
    for(int i=a.start;i<a.end;i++)ex.push_back(t.pool[i]);
    for(int i=b.start;i<b.end;i++){
       auto [z,x,y,o]=t.pool[i];
       ex.push_back({z+(z==t.x),x+(x==t.x),y+(y==t.x),o});
    }
    if(cr)for(int i=0;i<cr->n;i++)ex.push_back(cr->rules[i]);
    int ok[MAXD],n=0,remaining=F.count();
    for(int d=F._Find_first();d<g.n;d=F._Find_next(d)){
        cnt.singles++;remaining--;
        if(single(d))ok[n++]=d;
        if(n+remaining<k)return;
    }
    if(n<k)return;
    cnt.passes++;
    for(int i=0;i<n;i++)for(int j=0;j<i;j++){
       Set omit;omit.set(ok[i]);omit.set(ok[j]);
       if(k==2)admit(a,b,omit);
       else for(int l=0;l<j;l++){omit.set(ok[l]);admit(a,b,omit);omit.reset(ok[l]);}
    }
 }
 void independent(){
    for(int i=0;i<t.multi.size();i++){
       const auto &a=t.card[t.multi[i]];Set A=a.make&a.open;
       for(int j=0;j<i;j++){
         const auto &b=t.card[t.multi[j]];
         cnt.unlinked++;Set F=A|(b.make&b.open);
         if(F.count()>=size_t(k))test(a,b,F,nullptr);
       }
    }
 }
 void pair(const Choice &a,const Choice &b,bool missing){
    Cross cr;cr.join(t,a.value,b.value);
    int nr=cr.rels+a.rels+b.rels;
    if(!cr.rels || nr<3 || (missing && cr.rels<2))return;
    if(missing)cnt.orphan++;else cnt.linked++;
    Set ax=a.make|(b.make&cr.toX),by=b.make|(a.make&cr.toY);
    Set F=(ax&a.open)|(by&b.open)|(ax&by&cr.out);
    if(F.count()<size_t(k))return;
    // At most one newly produced old output if there are only three relations:
    // two have to produce the two fresh values, and no relation can produce two
    // different vertices in a duplicate-free topological construction.
    if(nr==3){
       Set possible;
       auto grant=[&](int z){if(z<g.n)possible|=t.grant[z];};
       for(int j=a.start;j<a.end;j++)grant(t.pool[j].z);
       for(int j=b.start;j<b.end;j++)grant(t.pool[j].z);
       for(int j=0;j<cr.n;j++)grant(cr.rules[j].z);
       F&=possible;
       if(F.count()<size_t(k))return;
    }
    test(a,b,F,&cr);
 }
 // Complete linked-pair enumeration. If the second value has no anchor in
 // the old set, it must be made from x and an old value or from x twice.
 // It must then produce an old result using x, otherwise it would be anchored.
 void connected(){
    for(int i=0;i<t.card.size();i++){
       const Choice &a=t.card[i];ll x=a.value;
       bool source=a.make.any();
       auto check=[&](ll y){
          if(x==y || !y)return;
          int j=t.lookup.get(y);
          if(j>=0){
             if(j>i)pair(a,t.card[j],false);
          }else if(source && t.old.get(y)<0){
             int hits=0;
             pair_ops(x,y,g.lim,[&](ll z,char,bool){hits+=t.old.get(z)>=0;});
             if(hits>=2 || (hits && (x+x==y || (__int128)x*x==y))){
               Choice b;b.value=y;pair(a,b,true);
             }
          }
       };
       for(int q:c.all){
          ll v=g.v[q];
          pair_ops(x,v,g.lim,[&](ll y,char,bool){check(y);});
       }
       if(x+x<=g.lim)check(x+x);
       if((__int128)x*x<=g.lim)check(x*x);
    }
 }
};

