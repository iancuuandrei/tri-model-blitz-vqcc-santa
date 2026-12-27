#pragma once
#include "pressure.h"
#include "closure.h"
#include <sstream>
// Whole-DAG reconstruction. A state is a set of values. Its active operands,
// derivations, producer orientation, order, and register numbers are not fixed.
constexpr int REL=768;
using Layer=bitset<REL>;
struct Link{int a,b;char op;};
struct Column{
    ll value=0;
    int index=0,base=0,end=0,twice=-1,square=-1;
};
struct Event {int x,y,d,e;};
struct Domino {
 Dag ref;
 int n=0,s=0,root_count=0,archive_size=0;
 vector<ll> v;
 unordered_map<ll,int> ix;
 vector<Rule> rules,active;
 vector<Column> candidates;
 vector<Link> links;
 vector<Event> exchange;
 Layer T,I,V,D,refset;
 array<Layer,REL> got,unseen,known;
 vector<array<int,2>> adj[REL];
 array<vector<int>,REL> prod;
 vector<int> help,outputs;
 long long tries=0,offers=0,activated=0,two=0,bonus=0,direct_drop=0,graphs=0,impossible=0,winning=0;
 set<vector<ll>> distinct;
 string prefix;
 int id_for(ll x)const{auto it=ix.find(x);return it==ix.end()?-1:it->second;}
 int put(ll x){if(int z=id_for(x);z>=0)return z;ix[x]=n;v.push_back(x);return n++;}
 void setup(string pid,string tag){
    prefix=tag;ref.read(pid);ref.trim();s=ref.s;
    for(int u=0;u<ref.n;u++)if(ref.enabled[u]){
       int a=put(ref.v[u]);refset.set(a);if(u<s)I.set(a);if(ref.target[u]&&u>=s){T.set(a);root_count++;}
    }
    archive_size=n;
    ifstream f("results/"+pid+"_neutral.txt");ll x,y;int i,j;
    while(f>>x>>y>>i>>j){
       int a=put(x),b=put(y);exchange.push_back({a,b,id_for(ref.v[i]),id_for(ref.v[j])});
    }
    if(n>=REL-1)throw runtime_error("universe capacity");
    prepare();
 }
 void prepare(){
    vector<Spoke> src;src.reserve(n*n*2);
    for(int i=0;i<n;i++)for(int j=0;j<=i;j++){
       pair_ops(v[i],v[j],ref.lim,[&](ll z,char op,bool sw){
           if(z==1 && op=='/')return;
           int x=sw?j:i,y=sw?i:j;
           src.push_back({z,{x,y,op}});
       });
    }
    src.push_back({1,{0,0,'/'}});
    sort(src.begin(),src.end(),[](auto& a,auto& b){return a.y<b.y;});
    for(int k=0,j;k<src.size();k=j){
       ll val=src[k].y;j=k+1;while(j<src.size() && src[j].y==val)j++;
       int z=id_for(val);
       if(z>=s){
          for(int l=k;l<j;l++){
             auto [a,b,o]=src[l].e;
             if(z!=a && z!=b)rules.push_back({z,a,b,o});
          }
       }
       if(z>=0&&I[z])continue;
       if(z>=0&&T[z])continue;
       int du=id_for(2*val),sq=((__int128)val*val<=ref.lim)?id_for(val*val):-1;
       if(j-k<2 && du<0 && sq<0)continue;
       Column w{val,z,int(links.size()),0,du,sq};
       for(int l=k;l<j;l++){auto [a,b,o]=src[l].e;links.push_back({a,b,o});}
       w.end=links.size();candidates.push_back(w);
    }
    sort(rules.begin(),rules.end(),[](Rule x,Rule y){return x.z<y.z;});
 }
 inline bool init(const Layer& values){
    V=values;D=V&~(I|T);help.clear();outputs.clear();
    for(int u=0;u<n;u++){
       got[u]=u<s?D:Layer{};
       if(V[u]){
          adj[u].clear();prod[u].clear();
          if(D[u])help.push_back(u);
       }
    }
    active.clear();
    for(auto r:rules)if(V[r.z] && V[r.a] && V[r.b]){
       active.push_back(r);adj[r.a].push_back({r.b,r.z});
       if(r.a!=r.b)adj[r.b].push_back({r.a,r.z});
    }
    if(help.size()<=1)return false;
    bool changed;
    // Control bit n signifies 'nothing omitted'.
    for(int u=0;u<s;u++)got[u].set(n);
    do{
       changed=false;
       for(auto [z,a,b,o]:active){
          Layer add=got[a]&got[b]&~got[z];add.reset(z);
          if(add.any()){changed=true;got[z]|=add;}
       }
    }while(changed);
    for(int x=T._Find_first();x<n;x=T._Find_next(x)){
        if(!got[x][n])return false;
        outputs.push_back(x);
    }
    for(int d:help)known[d].reset();
    for(int u=V._Find_first();u<n;u=V._Find_next(u)){
       got[u].reset(n);unseen[u]=D&~got[u];
       // Bit-matrix transposition is only needed for surviving single-checks.
    }
    return true;
 }
 inline bool bridge(int d,const Column& h){
    if(known[d].none()){
       for(int v=V._Find_first();v<n;v=V._Find_next(v))if(got[v][d])known[d].set(v);
    }
    Layer cur=known[d];int stack[REL],t=0;
    auto insert=[&](int a){if(a>=s && a!=d && V[a] && !cur[a]){stack[t++]=a;cur.set(a);}};
    insert(h.twice);insert(h.square);
    for(;;){
      for(int l=h.base;l<h.end;l++){
          auto [a,b,o]=links[l];if(a==b)continue;
          if(cur[a])insert(b);
          if(cur[b])insert(a);
      }
      if(!t)return false;
      while(t){
          int u=stack[--t];
          for(auto [a,b]:adj[u])if(cur[a])insert(b);
      }
      if((cur&T)==T)return true;
    }
 }
 inline vector<Rule> recipe(const Column& h)const{
    vector<Rule> ext;
    auto add=[&](int z,int a,int b,char op){
       if(z>=s && z!=a && z!=b)ext.push_back({z,a,b,op});
    };
    for(int j=h.base;j<h.end;j++){
        auto [a,b,o]=links[j];triangle(n,a,b,o,add);
    }
    if(h.twice>=0)add(h.twice,n,n,'+');
    if(h.square>=0)add(h.square,n,n,'*');
    return ext;
 }
 bool construct(Layer sel,const Column* h,Dag& r,bool prefer_ref=true)const{
    int mapto[REL+1];fill(mapto,mapto+n+1,-1);
    vector<Rule> chosen;
    for(int i=0;i<s;i++)mapto[i]=i;
    vector<Rule> ext;
    if(h){sel[n]=1;ext=recipe(*h);}
    int remaining=root_count;
    auto use=[&](int z,int a,int b,char op){
       if(sel[z] && mapto[z]<0 && mapto[a]>=0 && mapto[b]>=0){
          mapto[z]=s+int(chosen.size());chosen.push_back({z,a,b,op});
          if(T[z])remaining--;
       }
    };
    int last=-1;
    while(remaining && last!=int(chosen.size())){
      last=chosen.size();
      if(prefer_ref)for(int j:ref.order){
          auto [x,y,op]=ref.e[j];
          use(id_for(ref.v[j]),id_for(ref.v[x]),id_for(ref.v[y]),op);
      }
      for(auto [z,a,b,o]:ext)use(z,a,b,o);
      for(auto [z,a,b,o]:active)use(z,a,b,o);
    }
    if(remaining)return false;
    r=ref;r.n=s;r.order.clear();r.target.reset();
    for(auto [z,a,b,o]:chosen){
       int j=r.n++;assert(j<MAXD && j==mapto[z]);r.order.push_back(j);r.e[j]={mapto[a],mapto[b],o};
       r.v[j]=z==n?h->value:v[z];r.target[j]=T[z];
    }
    r.trim();
    return true;
 }
 void admit(Dag& h){
    if(h.length()>=ref.length())return;
    vector<ll> vv;for(int u:h.order)vv.push_back(h.v[u]);sort(vv.begin(),vv.end());
    bonus++;
    if(!distinct.insert(vv).second)return;
    string name="results/"+ref.id+"_"+prefix+"_"+to_string(distinct.size());
    ofstream f(name+".dag");
    f<<h.s<<" "<<h.m<<" "<<h.length()<<" "<<h.k<<" "<<h.lim<<"\n";
    for(int u=0;u<s;u++)f<<h.v[u]<<" ";
    f<<"\n";
    for(ll a:h.t)f<<a<<" ";
    f<<"\n";
    vector<int> ids(h.n);iota(ids.begin(),ids.end(),0);
    int j=s;
    for(int u:h.order){auto [a,b,o]=h.e[u];ids[u]=j++;f<<o<<" "<<ids[a]<<" "<<ids[b]<<" "<<h.v[u]<<"\n";}
    if(h.replay(name+".json")<=48){winning++;return;}
    Sched sc;
    if(sc.solve(h,0,48,1200) && h.replay(name+".json")<=48){winning++;return;}
    auto rec=pack(h,48,2,15000,1130011);
    if(rec.excess==0 && h.replay(name+".json")<=48)winning++;
 }
 // The heading is a legal old universe of the same distinct cost. Include all
 // cross-column terms, with unrestricted global reorientation and reordering.
 void test(const Layer& set,bool outside=true){
    if(!init(set)){impossible++;return;}
    graphs++;
    Layer unforced=D;
    for(int i:outputs)unforced&=got[i];
    for(int d=unforced._Find_first();d<n;d=unforced._Find_next(d)){
        direct_drop++;Dag h;Layer sel=set;sel.reset(d);
        if(construct(sel,nullptr,h))admit(h);
    }
    for(const auto& w:candidates){
       if(w.index>=0 && (outside || V[w.index]))continue;
       Layer possible,first;
       for(int j=w.base;j<w.end;j++){
           auto [a,b,o]=links[j];if(!V[a]||!V[b])continue;
           possible|=got[a]&got[b];
           Layer z=got[a]^got[b];z.reset(a);z.reset(b);first|=z;
       }
       if(w.twice>=0 && V[w.twice]){auto z=unseen[w.twice];z.reset(w.twice);first|=z;}
       if(w.square>=0 && V[w.square]){auto z=unseen[w.square];z.reset(w.square);first|=z;}
       Layer F=possible&(first|unforced);
       if(F.count()<2)continue;
       offers++;
       int yes[REL],l=0;
       for(int d=F._Find_first();d<n;d=F._Find_next(d)){
           tries++;
           if(!bridge(d,w) && !unforced[d])continue;
           activated++;
           for(int y=0;y<l;y++){
              two++;Layer sel=set;sel.reset(d);sel.reset(yes[y]);Dag h;
              if(construct(sel,&w,h,false))admit(h);
           }
           yes[l++]=d;
       }
    }
 }
};

