// Joint, whole-program inverse generation. Each round proposes fresh symbols
// that remove a genuine all-target blocking condition in the current universe.
// No old equation, instruction order or vertex choice is protected.
#include "closure.h"
constexpr int NW=1300;
using Large=bitset<NW>;
struct Pool {
 Dag g;
 vector<ll> val;
 unordered_map<ll,int> ix;
 vector<Rule> edges;
 vector<vector<pair<int,int>>> out;
 Large roots;
 vector<Large> initial;
 vector<Set> reach,block;
 Set needed,locked;
 int n=0,base=0;
 Pool(string name,bool around){
    g.read(name);n=g.n;base=g.n;
    val.assign(g.v.begin(),g.v.begin()+g.n);
    for(int i=0;i<g.n;i++)if(g.enabled[i]){
        ix[val[i]]=i;
        if(g.target[i])roots.set(i);
        else if(i>=g.s)needed.set(i);
    }
    if(around){
       ifstream f("results/"+name+"_neutral.txt");
       ll a,b;int i,j;
       while(f>>a>>b>>i>>j){insert(a);insert(b);}
    }
 }
 void insert(ll x){if(!ix.contains(x)){ix[x]=n++;val.push_back(x);}}
 int prepare(vector<Spoke>& src){
    assert(n<NW-1);
    edges.clear();out.clear();out.resize(n);
    auto add=[&](int z,int a,int b,char o){
       if(z<g.s || z==a||z==b)return;
       edges.push_back({z,a,b,o});
       out[a].emplace_back(b,z);if(a!=b)out[b].emplace_back(a,z);
    };
    src.clear();src.reserve(2*n*n);
    for(int i=0;i<n;i++)if(i>=base || g.enabled[i])
      for(int j=0;j<=i;j++)if(j>=base || g.enabled[j]){
        pair_ops(val[i],val[j],g.lim,[&](ll v,char op,bool sw){
          if(v==1 && op=='/')return;
          int a=sw?j:i,b=sw?i:j;
          auto it=ix.find(v);
          if(it==ix.end())src.push_back({v,{a,b,op}});
          else add(it->second,a,b,op);
        });
      }
    if(ix.contains(1)){if(ix[1]>=g.s)add(ix[1],0,0,'/');}
    else src.push_back({1,{0,0,'/'}});
    reach.assign(n,{});block.assign(n,{});
    for(int i=0;i<g.s;i++)reach[i]=needed;
    bool ok;
    do{
       ok=false;
       for(auto [z,a,b,o]:edges){
          Set v=reach[a]&reach[b]&~reach[z];if(z<base)v.reset(z);
          if(v.any()){reach[z]|=v;ok=true;}
       }
    }while(ok);
    locked.reset();
    for(int z=0;z<n;z++){
       block[z]=needed&~reach[z];
       if(roots[z])locked|=block[z];
    }
    initial.assign(base,{});
    for(int d=locked._Find_first();d<base;d=locked._Find_next(d))
        for(int z=0;z<n;z++)if(reach[z][d])initial[d].set(z);
    return locked.count();
 }
 bool releases(int d,const vector<Rule>& alt)const{
    Large have=initial[d];int pending[NW],k=0;
    have.set(n);
    for(;;){
      for(auto [z,a,b,o]:alt)if(z<n&&z!=d&&!have[z]&&have[a]&&have[b]){
         pending[k++]=z;have.set(z);
      }
      if(!k)return false;
      while(k){
        for(auto [b,z]:out[pending[--k]])if(!have[z]&&z!=d&&have[b]){
            pending[k++]=z;have.set(z);
        }
      }
      if((have&roots)==roots)return true;
    }
 }
 vector<ll> step(int wave,int room,ofstream* details){
    double t0=seconds();
    vector<Spoke> src;int compulsory=prepare(src);
    sort(src.begin(),src.end(),[](auto &a,auto&b){return a.y<b.y;});
    vector<Rule> es;
    vector<tuple<int,int,ll>> accept;
    int pairs=0,tries=0,num=0;
    for(int i=0,j;i<src.size();i=j){
       ll v=src[i].y;j=i+1;while(j<src.size() && src[j].y==v)j++;
       if(j==i+1 && !ix.contains(v+v) && !((__int128)v*v<=g.lim&&ix.contains(v*v)))continue;
       pairs++;
       es.clear();
       Set make,open;
       auto link=[&](int z,int a,int b,char op){
           if(z==a||z==b||z<g.s)return;
           if(z==n){make|=reach[a]&reach[b];return;}
           es.push_back({z,a,b,op});
           Set m=block[z];if(z<base)m.reset(z);
           if(a!=n)m&=reach[a];
           if(b!=n)m&=reach[b];
           open|=m;
       };
       for(int l=i;l<j;l++){
          auto [a,b,o]=src[l].e;triangle(n,a,b,o,link);
       }
       if(ix.contains(v+v))link(ix[v+v],n,n,'+');
       if((__int128)v*v<=g.lim&&ix.contains(v*v))link(ix[v*v],n,n,'*');
       Set test=make&open&locked;
       int wins=0;
       for(int d=test._Find_first();d<base;d=test._Find_next(d)){
           tries++;
           if(releases(d,es)){
              wins++;num++;
              if(details)*details<<wave<<" "<<v<<" "<<d<<" "<<val[d]<<"\n";
           }
       }
       if(wins)accept.emplace_back(-wins,-int(es.size()),v);
    }
    sort(accept.begin(),accept.end());vector<ll> added;
    for(auto [a,b,x]:accept)if(added.size()<room)added.push_back(x);
    cout<<g.id<<","<<wave<<","<<ix.size()<<","<<compulsory<<","<<edges.size()<<","<<pairs<<","<<tries<<","<<num<<","<<accept.size()<<","<<added.size()<<","<<seconds()-t0<<endl;
    return added;
 }
};
int main(int argc,char**argv){
 string file=argc>1?argv[1]:"cohort.txt";int waves=argc>2?atoi(argv[2]):5,limit=argc>3?atoi(argv[3]):700;
 string tag=argc>4?argv[4]:"saturated";
 assert(limit<=NW-2);
 cout<<"id,wave,pool,locked,rules,columns,trials,releases,accepted,kept,seconds\n";
 for(string id:names(file)){
    Pool p(id,true);int start=p.n;ofstream detail;
    if(file=="cohort.txt")detail.open("results/"+id+"_"+tag+".edges");
    for(int w=1;w<=waves && p.n<=limit;w++){
       auto added=p.step(w,limit-p.n,&detail);if(added.empty())break;
       for(ll x:added)p.insert(x);
    }
    ofstream profile("results/"+id+"_"+tag+".pool");
    for(int j=start;j<p.n;j++)profile<<p.val[j]<<"\n";
 }
}
