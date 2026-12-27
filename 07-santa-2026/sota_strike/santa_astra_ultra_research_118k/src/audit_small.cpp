// Deliberately separate direct oracle over small [1,L]. Any combination of
// small values may be used, independent of incidences or first crossings.
#define ORACLE_TEST
#include "closure.h"
using Hit=tuple<int,int,U>;
set<Hit> actual;
void test_emit(ll a,ll b,const Set &drop){
  U mask=0;for(int u=0;u<60;u++)if(drop[u])mask|=1ULL<<u;
  actual.emplace(min(a,b),max(a,b),mask);
}
#include "twocut.h"
static int lim;
inline U bit(int x){return 1ULL<<(x-1);}
U pairbits[64][64];
void init(int L){
    lim=L;
    for(int a=1;a<=lim;a++)for(int b=1;b<=lim;b++){
        U z=0;
        if(a+b<=lim)z|=bit(a+b);
        if(a!=b)z|=bit(abs(a-b));
        if(a*b<=lim)z|=bit(a*b);
        if(a%b==0)z|=bit(a/b);
        if(b%a==0)z|=bit(b/a);
        pairbits[a][b]=z;
    }
}
U closure(U starts,U domain){
    U reached=starts,pending=starts;
    while(pending){
        int x=countr_zero(pending)+1;pending&=pending-1;
        U r=0;
        for(U j=reached;j;j&=j-1)r|=pairbits[x][countr_zero(j)+1];
        U more=(r&domain)&~reached;
        pending|=more;reached|=more;
    }
    return reached;
}
struct Record {
  long long bases=0,ones=0,one_hits=0,twos=0,two_hits=0,irreducible=0,exceptions=0;
} stats;
void check(U S,U V,U T){
    if(closure(S,V)!=V)return;
    if(popcount(V&~(S|T))<3)return;
    for(U q=V&~(S|T);q;q&=q-1)if((closure(S,V&~(q&-q))&T)==T)return;
    Dag d;d.lim=lim;
    auto put=[&](U a){while(a){
       int v=countr_zero(a)+1;a&=a-1;
       d.v[d.n]=v;d.enabled.set(d.n);if(T&bit(v)){d.target.set(d.n);d.t.push_back(v);}
       d.n++;
    }};
    put(S);d.s=d.n;put(V&~S);d.m=popcount(T);
    // Construct one real reference order without using the optimized graph templates.
    U active=S;
    while(active!=V){
      bool changed=false;
      for(int u=d.s;u<d.n;u++){
         if(active&bit(d.v[u]))continue;
         bool yes=false;
         for(int a=0;a<d.n&&!yes;a++)if(active&bit(d.v[a]))
         for(int b=0;b<d.n&&!yes;b++)if(active&bit(d.v[b]))
         for(char o:string("+-*/"))if(eval(o,d.v[a],d.v[b],lim)==d.v[u]){d.e[u]={a,b,o};yes=true;break;}
         if(yes){active|=bit(d.v[u]);d.order.push_back(u);changed=true;}
      }
      assert(changed);
    }
    stats.bases++;
    Two q(d,3);
    auto st=stars(q.c);
    actual.clear();q.independent();q.connected();
    set<pair<int,int>> one;
    for(auto &a:st){
       Set F=a.can_open&a.can_start;
       for(int u=q.c.hmask._Find_first();u<d.n;u=q.c.hmask._Find_next(u)){
          if(!F[u])continue;
          Dag h=d;h.v[h.n++]=a.y;Set omit;omit.set(u);
          if(q.c.realize(h,omit,a.edges))one.emplace(a.y,u);
       }
    }
    vector<int> alt;
    for(int x=1;x<=lim;x++)if(!(V&bit(x)))alt.push_back(x);
    for(int u:q.c.helpers)for(int x:alt){
       bool y=(closure(S,(V&~bit(d.v[u]))|bit(x))&T)==T;
       stats.ones++;stats.one_hits+=y;
       if(y!=one.contains({x,u}))throw runtime_error("single mismatch");
    }
    for(int i:q.c.helpers)for(int j:q.c.helpers)if(j<i)for(int k:q.c.helpers)if(k<j){
       U keep=V&~(bit(d.v[i])|bit(d.v[j])|bit(d.v[k]));
       U drop=(1ULL<<i)|(1ULL<<j)|(1ULL<<k);
       U solo=0;
       for(int x:alt)if((closure(S,keep|bit(x))&T)==T)solo|=bit(x);
       for(int x:alt)for(int y:alt)if(x<y){
          stats.twos++;
          bool ok=(closure(S,keep|bit(x)|bit(y))&T)==T;
          bool found=actual.contains({x,y,drop});
          stats.two_hits+=ok;
          if(ok && (solo&(bit(x)|bit(y)))){stats.exceptions++;continue;}
          stats.irreducible+=ok;
          if(ok!=found){
             cerr<<"error L "<<lim<<" inputs "<<S<<" all "<<V<<" target "<<T<<" x "<<x<<" y "<<y<<" keep "<<keep<<" expected "<<ok<<" got "<<found<<endl;
             throw runtime_error("pair mismatch");
          }
       }
    }
}
void report(){
 cout<<"{\"bases\":"<<stats.bases<<",\"single_checks\":"<<stats.ones<<",\"single_positive\":"<<stats.one_hits<<",\"pair_checks\":"<<stats.twos<<",\"pair_positive\":"<<stats.two_hits<<",\"both_needed\":"<<stats.irreducible<<",\"could_use_one\":"<<stats.exceptions<<",\"mismatches\":0}"<<endl;
}
int main(int argc,char**argv){
   Rng gen(1335627);
   init(argc>=2?atoi(argv[1]):10);
   for(U S=1;S<(1ULL<<lim);S++)if(popcount(S)<=2){
      for(U V=1;V<(1ULL<<lim);V++)if((V&S)==S&&popcount(V)>=4+popcount(S)&&popcount(V)<=lim-2){
          if(closure(S,V)!=V)continue;
          U h=V&~S;
          for(U T=h;T;T=(T-1)&h)if(popcount(T)<=3)check(S,V,T);
      }
   }
   report();
   int tries=argc>2?atoi(argv[2]):20000;
   for(int L:{13,20,30,44}){
       init(L);
       for(int rep=0;rep<tries;rep++){
           U S=bit(1+gen.pick(lim));
           if(gen.pick(2))S|=bit(1+gen.pick(lim));
           U V=S,T=0,avail=0;
           int n=4+gen.pick(5);
           for(int j=0;j<n;j++){
              U z=0;
              for(U a=V;a;a&=a-1)for(U b=V;b;b&=b-1)z|=pairbits[countr_zero(a)+1][countr_zero(b)+1];
              avail=z&~V;
              if(!avail)break;
              int r=gen.pick(popcount(avail));
              while(r-->0)avail&=avail-1;
              U v=avail&-avail;
              V|=v;
              if(j==n-1||gen.pick(7)==1)T|=v;
           }
           if(!T||popcount(V)>L-2)continue;
           check(S,V,T);
       }
       report();
   }
}
