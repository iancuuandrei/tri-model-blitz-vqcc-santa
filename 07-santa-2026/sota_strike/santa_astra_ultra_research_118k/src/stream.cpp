// Joint-group compiler. Dynamic low-level arithmetic is identical in each arm.
// Coverage is cumulative. Every generated constant, eviction recovery and
// correction is real; no value is imported into a register from a table.
#include "dag.h"
#include <sstream>
struct Plan { ll v;vector<ll> coeff,r,t; };
struct Ins {char op;int a,b,d;ll v;};
struct Piece {ll val,a,b;char op;};
struct Live {
  static constexpr int TAB=16384;
  int key[TAB]{};vector<Piece> ops;int live=0;
  static int hash(ll a){return (U(a)*11995408973635179863ULL)>>(64-14);}
  int at(ll v)const{
    int p=hash(v);
    while(key[p]){if(ops[key[p]-1].val==v)return key[p]-1;p=(p+1)&(TAB-1);}
    return -1;
  }
  void put(ll v,ll a,ll b,char op){
    int p=hash(v);
    while(key[p]){if(ops[key[p]-1].val==v)return;p=(p+1)&(TAB-1);}
    ops.push_back({v,a,b,op});key[p]=int(ops.size());
  }
  void init(ll *r,int k,ll lim){
     memset(key,0,sizeof(key));ops.clear();ops.reserve(4096);
     for(int i=0;i<k;i++)if(r[i])put(r[i],0,0,' ');
     live=ops.size();
     for(int i=0;i<live;i++)for(int j=0;j<=i;j++){
       ll a=ops[i].val,b=ops[j].val;
       pair_ops(a,b,lim,[&](ll v,char o,bool s){put(v,s?b:a,s?a:b,o);});
     }
  }
  bool match(ll x,int count,Piece& a,Piece& b)const{
     for(int j=0;j<count;j++){
        ll v=ops[j].val;
        auto found=[&](ll z){int k=at(z);if(k<0)return false;a=ops[j];b=ops[k];return true;};
        if(x>v && found(x-v))return true;
        if(v>x && found(v-x))return true;
        if(found(v+x))return true;
        if(v>1 && x%v==0 && found(x/v))return true;
        if(v>x && v%x==0 && found(v/x))return true;
        if(x>1 && (__int128)x*v<=1000000000000000000LL && found(x*v))return true;
     }
     return false;
  }
  int shallow(ll x)const{
      if(!x)return 0;
      int k=at(x);return k<0?-1:(k<live?0:1);
  }
  double price(ll x,bool deep)const{
     int k=shallow(x);if(k>=0)return k;
     int bits=64-countl_zero(U(x));
     if(deep){Piece a,b;if(match(x,live,a,b))return 2;return max(3.,.15+bits/6.6);}
     return max(2.07,.23+bits/6.5);
  }
};
struct Compiler {
   const Dag &p;
   vector<Ins> prog;
   int pin[48]{},stamp[48]{},k=48,clock=0,repeated=0;
   ll mem[48]{};
   unordered_set<ll> must,achieved,known;
   unordered_map<ll,int> future;
   Rng rnd;
   int variant;
   Compiler(const Dag &d,int ver,U seed):p(d),rnd(seed),variant(ver){
      for(int i=0;i<p.s;i++){mem[i]=p.v[i];achieved.insert(mem[i]);known.insert(mem[i]);}
      for(ll t:p.t)must.insert(t);
   }
   int find(ll v)const{for(int j=0;j<k;j++)if(mem[j]==v)return j;return -1;}
   void hold(ll z,int step){
      int a=find(z);if(a<0)throw runtime_error("pin missing "+to_string(z));
      pin[a]+=step;if(pin[a]<0)throw runtime_error("negative pin");
   }
   int emit(char o,ll x,ll y){
      int a=find(x),b=find(y);if(a<0||b<0)throw runtime_error("bad premise");
      ll v=eval(o,x,y,p.lim);if(!v)throw runtime_error("value outside limit");
      auto found=find(v);if(found>=0)return found;
      stamp[a]=stamp[b]=++clock;
      int r=-1;double cost=1e15;
      for(int j=0;j<k;j++)if(!pin[j]){
        auto z=mem[j];
        if(!z){r=j;break;}
        auto need=future.find(z);
        double h=stamp[j]+((need!=future.end()&&need->second>0)?150:0);
        h+=(z==1?1e6:0);
        if(variant%3==0)h+=(z<4096?35:0)+(z<=65536 && has_single_bit(U(z))?21:0);
        if(variant%3==1)h+=(z<65536?21:0)+(z<1024?28:0)+rnd.unit()*24;
        if(variant%3==2)h+=25*(z<1000000)+12*rnd.unit();
        if(h<cost){r=j;cost=h;}
      }
      if(r<0)throw runtime_error("exhausted registers");
      mem[r]=v;stamp[r]=clock;prog.push_back({o,a,b,r,v});achieved.insert(v);
      repeated+=!known.insert(v).second;
      return r;
   }
   void basic(){
      if(find(1)<0)emit('/',mem[0],mem[0]);
      int cnt=variant%4;
      if(cnt==0)return;
      ll z=1;
      for(int i=1;i<=((cnt==1)?4:8);i++){
          if(2*z>p.lim)break;
          if(i==2 || i==4 || i==8){ll t=ll(1)<<(i/2);emit('*',t,t);}
          else emit('+',z,z);
          z*=2;
      }
      if(cnt>=2){
        if(p.lim>=65536)emit('*',256,256);
        emit('-',256,1);
        emit('-',16,1);
      }
      if(cnt==3){
        if(p.lim>=257)emit('+',256,1);
        emit('+',256,16);
        emit('-',256,16);
      }
   }
   void combine(ll val,ll a,ll b){
      if(a+b==val)emit('+',a,b);
      else if(a-b==val)emit('-',a,b);
      else if(b-a==val)emit('-',b,a);
      else if((__int128)a*b==val)emit('*',a,b);
      else if((__int128)a*val==b)emit('/',b,a);
      else if((__int128)b*val==a)emit('/',a,b);
      else throw runtime_error("invalid combine");
   }
   void pieces(ll z,Piece a,Piece b){
      auto lock=[&](Piece v,int k){if(v.op==' ')hold(v.val,k);else{hold(v.a,k);hold(v.b,k);}};
      lock(a,1);lock(b,1);
      if(a.op!=' ')emit(a.op,a.a,a.b);
      lock(a,-1);hold(a.val,1);
      if(b.op!=' ')emit(b.op,b.a,b.b);
      lock(b,-1);hold(a.val,-1);
      combine(z,a.val,b.val);
   }
   void binary(ll x){
      ll y=1;
      for(int k=62-countl_zero(U(x));k>=0;k--){
         emit('+',y,y);y*=2;
         if(x>>k&1){emit('+',y,1);y++;}
      }
      if(x!=y)throw runtime_error("binary");
   }
   struct Cut{ll a,q,r;double price;};
   Cut choose(ll x,const Live &l){
       vector<Cut> top;
       double worst=1e10;
       auto add=[&](ll a,ll q,ll r,int ca){
           if(!q||a<=1||q>=x||abs(r)>=x||a>=x)return;
           if((__int128)a*q>p.lim)return;
           int join=(q!=1)+(r!=0);
           double score=ca+join+l.price(q,false)+l.price(abs(r),false);
           if(score>worst)return;
           if(q==a)score-=ca;
           top.push_back({a,q,r,score});
           int lim=14;
           if(top.size()>=2*lim){
              nth_element(top.begin(),top.begin()+lim,top.end(),[](auto a,auto b){return a.price<b.price;});
              worst=top[lim].price;top.resize(lim);
           }
       };
       for(int j=0;j<l.ops.size();j++){
          ll a=l.ops[j].val;if(a<2||a>=x)continue;
          ll q=x/a,r=x%a;
          int cost=j>=l.live;
          add(a,q,r,cost);
          if(r)add(a,q+1,r-a,cost);
       }
       if(top.empty())return {0,0,0,1e30};
       for(auto& c:top){
           c.price=l.price(c.a,true)+(c.q!=1)+(c.r!=0);
           if(c.q!=c.a)c.price+=l.price(c.q,true);
           if(abs(c.r)!=c.q && abs(c.r)!=c.a)c.price+=l.price(abs(c.r),true);
           auto improve=[&](ll a){
               if(!a)return 0.;
               auto it=future.find(a);return (it!=future.end()&&it->second>0 && find(a)<0)?.3:0.;
           };
           c.price-=improve(c.a)+improve(c.q)+improve(abs(c.r));
           c.price+=.025*rnd.unit()+max(c.q,abs(c.r))*0.02/double(x);
       }
       return *min_element(top.begin(),top.end(),[](auto a,auto b){return a.price<b.price;});
   }
   void ensure(ll x,int depth=0){
      if(find(x)>=0)return;
      if(depth>=6){binary(x);return;}
      Piece a,b;Cut cut;
      {
         Live l;l.init(mem,k,p.lim);
         int best=l.at(x);
         if(best>=0){auto v=l.ops[best];emit(v.op,v.a,v.b);return;}
         if(l.match(x,l.ops.size(),a,b)){
            if(l.match(x,l.live,a,b)){} // prefer a two-step witness
            pieces(x,a,b);return;
         }
         cut=choose(x,l);
      }
      if(cut.a==0){binary(x);return;}
      ll A=cut.a,Q=cut.q,R=abs(cut.r);
      vector<ll> need={A,Q};if(R)need.push_back(R);
      sort(need.begin(),need.end());need.erase(unique(need.begin(),need.end()),need.end());
      vector<ll> todo;
      for(ll z:need){if(find(z)>=0)hold(z,1);else todo.push_back(z);}
      sort(todo.begin(),todo.end(),greater<ll>());
      for(ll z:todo){ensure(z,depth+1);hold(z,1);}
      for(ll z:need)hold(z,-1);
      if(R)hold(R,1);
      if(Q!=1)emit('*',A,Q);
      if(R){hold(R,-1);emit(cut.r>0?'+':'-',A*Q,R);}
      if(find(x)<0)throw runtime_error("no result");
   }
   void group(const Plan& g){
      bool alive=false;for(ll t:g.t)alive|=!achieved.count(t);
      if(!alive)return;
      if(!g.v){ensure(g.t.front());return;}
      ensure(g.v);hold(g.v,1);
      future[g.v]--;
      for(int j=0;j<g.t.size();j++){
         if(achieved.count(g.t[j]))continue;
         ll u=g.coeff[j],r=g.r[j],v=g.v;
         ensure(u);future[u]--;
         if(u!=1)emit('*',u,v);
         ll prod=u*v;
         if(r){
            hold(prod,1);ensure(abs(r));hold(prod,-1);future[abs(r)]--;
            emit(r>0?'+':'-',prod,abs(r));
         }
         if(!achieved.count(g.t[j]))throw runtime_error("bad target");
      }
      hold(g.v,-1);
   }
   vector<Ins> trim()const{
      array<int,48> r;r.fill(-1);
      unordered_set<ll> have;
      for(int i=0;i<p.s;i++)have.insert(p.v[i]);
      vector<array<int,2>> src;
      vector<char> keep(prog.size(),0);
      for(int i=0;i<prog.size();i++){
         auto [o,a,b,d,v]=prog[i];src.push_back({r[a],r[b]});r[d]=i;
         if(have.insert(v).second && must.count(v))keep[i]=1;
      }
      for(auto x:must)if(!have.count(x))throw runtime_error("missing output");
      for(int i=int(prog.size())-1;i>=0;i--)if(keep[i])for(int j:src[i])if(j>=0)keep[j]=1;
      vector<Ins> ans;for(int i=0;i<prog.size();i++)if(keep[i])ans.push_back(prog[i]);return ans;
   }
   vector<Ins> solve(vector<Plan> G,int order){
      for(auto &g:G)if(g.v){
         future[g.v]++;for(auto x:g.coeff)future[x]++;for(auto r:g.r)if(r)future[abs(r)]++;
      }
      basic();
      if(order==0)reverse(G.begin(),G.end());
      else if(order>=2)for(int j=1;j<G.size();j++)swap(G[j],G[rnd.pick(j+1)]);
      for(auto &g:G)group(g);
      return trim();
   }
};
void write(const vector<Ins>& p,string path){
    ofstream f(path);f<<"[";
    for(int j=0;j<p.size();j++){
        auto [o,a,b,d,v]=p[j];if(j)f<<",";f<<"[\""<<o<<"\","<<a<<","<<b<<","<<d<<"]";
    }
    f<<"]\n";
}
int main(int argc,char**argv){
   int trials=argc>1?atoi(argv[1]):8;string tag=argc>2?argv[2]:"stream";
   cout<<"id,arm,trial,raw,trimmed,repeated,seconds\n";
   for(auto id:names("cohort.txt")){
       Dag d;d.read(id,false);
       ifstream f("data/"+id+"_groups.txt");int count=0;if(!(f>>count))throw runtime_error("missing groups");
       for(int i=-1;i<count;i++){
          string arm="solo";vector<Plan> G;
          if(i<0){for(auto t:d.t)G.push_back({0,{},{},{t}});}
          else{
             int n;f>>arm>>n;
             while(n--){
                int k;ll x;f>>k>>x;Plan p{x,{},{},{}};
                while(k--){ll a,r,t;f>>a>>r>>t;p.coeff.push_back(a);p.r.push_back(r);p.t.push_back(t);}
                G.push_back(p);
             }
          }
          vector<Ins> best;
          for(int rep=0;rep<trials;rep++){
             double t=seconds();Compiler engine(d,rep,13434071ULL+rep*214013+stoull(id.substr(7)));
             auto v=engine.solve(G,rep/4);
             cout<<id<<","<<arm<<","<<rep<<","<<engine.prog.size()<<","<<v.size()<<","<<engine.repeated<<","<<seconds()-t<<endl;
             if(best.empty()||v.size()<best.size())best=v;
             write(v,"results/"+id+"_"+tag+"_"+arm+"_"+to_string(rep)+".json");
          }
          write(best,"results/"+id+"_"+tag+"_"+arm+".json");
       }
   }
}
