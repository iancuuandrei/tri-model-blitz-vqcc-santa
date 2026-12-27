// Compare identical selected value graphs at relaxed width and during
// restoration of the physical cap, including explicit, fully charged copies.
#include "pressure.h"
#include "closure.h"
struct Quality{
 int peak=0,over=0;
 long long soft=0;
 Quality(const Dag& g,int K){
    for(int w:g.width()){
       peak=max(peak,w);over+=max(0,w-K);
       soft+=1LL<<clamp(w-K+9,0,27);
    }
 }
 auto key()const{return tuple(peak,over,soft);}
};
void align(Dag& h,const Dag& d,bool latest){
 unordered_map<ll,int> ix;unordered_map<ll,int> ord;
 for(int u:h.order)ix[h.v[u]]=u;
 int j=0;for(int u:d.order)ord[d.v[u]]=j++;
 if(latest){
   bitset<MAXD> seen;vector<int> seq;
   for(int i=0;i<d.s;i++)seen[i]=1;
   function<void(int)> take=[&](int i){
       if(seen[i])return;
       take(h.e[i].a);take(h.e[i].b);seq.push_back(i);seen[i]=1;
   };
   for(int i:d.order)if(ix.count(d.v[i]))take(ix[d.v[i]]);
   for(int i:h.order)take(i);
   h.order=seq;
 }else{
   array<int,MAXD> key{};
   for(int j=h.length()-1;j>=0;j--){
      int u=h.order[j];
      if(ord.count(h.v[u]))key[u]=ord[h.v[u]];
      else key[u]=10000;
   }
   for(int j=h.length()-1;j>=0;j--){
      int u=h.order[j];auto [a,b,o]=h.e[u];key[a]=min(key[a],key[u]);key[b]=min(key[b],key[u]);
   }
   bitset<MAXD> known;for(int i=0;i<h.s;i++)known[i]=1;
   vector<int> seq;
   for(int step=0;step<h.length();step++){
      int best=-1;
      for(int u:h.order)if(!known[u] && known[h.e[u].a] && known[h.e[u].b] && (best<0 || key[u]<key[best]))best=u;
      if(best<0)throw runtime_error("cycle");
      known[best]=1;seq.push_back(best);
   }
   h.order=seq;
 }
}
bool split_best(Dag &d,int K){
   if(d.n+1>=MAXD)return false;
   vector<int> w=d.width();Quality best(d,K);Dag out;
   if(best.peak<=K)return false;
   bool found=false;
   vector<vector<int>> calls(d.n);vector<vector<Edge>> options(d.n);
   vector<int> rank(d.n,-1);
   unordered_map<ll,vector<int>> ix;
   for(int i=0;i<d.s;i++)ix[d.v[i]].push_back(i);
   int high=0;
   vector<int> problem(d.length()+1);
   for(int j=0;j<d.length();j++){
      int z=d.order[j];auto [a,b,o]=d.e[z];
      calls[a].push_back(j);if(b!=a)calls[b].push_back(j);
      rank[z]=j;ix[d.v[z]].push_back(z);
      high+=w[j]>K;problem[j+1]=high;
   }
   for(auto &[x,vx]:ix)for(auto &[y,vy]:ix)if(x<=y)pair_ops(x,y,d.lim,[&](ll z,char o,bool rev){
       auto u=ix.find(z);if(u==ix.end() || z==x||z==y)return;
       for(int v:u->second)if(calls[v].size()>1)for(int a:vx)for(int b:vy)
          options[v].push_back({rev?b:a,rev?a:b,o});
   });
   for(int v=0;v<d.n;v++){
      if(calls[v].size()<=1)continue;
      auto &us=calls[v];
      for(int p=1;p<us.size();p++){
         int j=us[p];
         if(problem[j]==problem[us[p-1]+1])continue;
         for(auto e:options[v]){
            if(rank[e.a]>=j||rank[e.b]>=j)continue;
            Dag h=d;int r=h.n++;h.v[r]=h.v[v];h.e[r]=e;h.enabled.set(r);
            for(int q=p;q<us.size();q++){
               int u=h.order[us[q]];
               if(h.e[u].a==v)h.e[u].a=r;
               if(h.e[u].b==v)h.e[u].b=r;
            }
            h.order.insert(h.order.begin()+j,r);
            Quality z(h,K);
            if(z.key()<best.key()){best=z;out=move(h);found=true;}
         }
      }
   }
   if(found)d=move(out);
   return found;
}
int main(int argc,char**argv){
   string model=argc>1?argv[1]:"A2_rc2";int effort=argc>2?atoi(argv[2]):80000;
   int count=argc>3?atoi(argv[3]):3;
   cout<<"id,seed,base,distinct,changed,initial_peak,aligned_peak,arm,after_order,excess,length,final_peak,legal,copies,seconds\n";
   for(auto i:names()){
      Dag d,h;d.read(i,false);h.read(i+"_"+model,false,"results");
      auto raw=Quality(h,48);
      unordered_set<ll> original(d.v.begin(),d.v.begin()+d.n);
      int nov=0;for(int u:h.order)nov+=!original.count(h.v[u]);
      for(int seed=0;seed<count;seed++){
         Dag a=h;align(a,d,seed%2);int before=Quality(a,48).peak;
         for(int arm=0;arm<3;arm++){
           double start=seconds();Dag q=a;int inc=0;
           U key=U(seed+1)*770113+stoull(i.substr(7));
           if(arm==0)pack(q,48,4,effort,key);
           else {
             for(int K:{64,56,52,48})pack(q,K,1,effort,key++);
           }
           Quality just(q,48);
           if(arm==2 && just.peak>48){
               for(int j=0;j<8;j++){
                  if(!split_best(q,48))break;
                  inc++;if(Quality(q,48).peak<=48)break;
                  pack(q,48,1,effort/5,key++);
               }
           }
           Quality fin(q,48);
           string path="results/"+i+"_recover_"+to_string(seed)+"_"+to_string(arm)+".json";
           bool legal=q.replay(path)<=48;
           cout<<i<<","<<seed<<","<<d.length()<<","<<h.length()<<","<<nov<<","<<raw.peak<<","<<before<<","<<arm<<","<<just.peak<<","<<just.over<<","<<q.length()<<","<<fin.peak<<","<<int(legal)<<","<<inc<<","<<seconds()-start<<endl;
         }
      }
   }
}
