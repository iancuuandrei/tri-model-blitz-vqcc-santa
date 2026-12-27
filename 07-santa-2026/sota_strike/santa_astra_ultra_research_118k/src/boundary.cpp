// Exact minimization of the exposed protected boundary, a necessary
// condition on unrestricted new programs. No assumption on their topology.
#include "dag.h"
using Bits=bitset<MAXD>;
struct Flow{
 static constexpr int N=MAXD*2+2;
 struct Arc{int to,cap,back;};
 vector<Arc> e[N];
 int s,t,level[N],ptr[N];
 Flow(int a,int b):s(a),t(b){}
 void clear(){for(int i=0;i<=t;i++)e[i].clear();}
 void link(int a,int b,int c){
   if(!c || a==b)return;
   e[a].push_back({b,c,(int)e[b].size()});e[b].push_back({a,0,(int)e[a].size()-1});
 }
 bool bfs(){
   fill(level,level+t+1,-1);level[s]=0;
   int q[N],lo=0,hi=0;q[hi++]=s;
   while(lo<hi){
      int a=q[lo++];
      for(auto x:e[a])if(x.cap && level[x.to]<0){
         level[x.to]=level[a]+1;q[hi++]=x.to;
      }
   }
   return level[t]>=0;
 }
 int dfs(int u,int z){
    if(u==t)return z;
    for(int &i=ptr[u];i<e[u].size();i++){
       auto &a=e[u][i];
       if(a.cap && level[a.to]==level[u]+1){
         int x=dfs(a.to,min(z,a.cap));
         if(x){a.cap-=x;e[a.to][a.back].cap+=x;return x;}
       }
    }
    return 0;
 }
 int run(){
   int w=0;
   while(bfs()){
      fill(ptr,ptr+t+1,0);
      while(int x=dfs(s,100000000))w+=x;
   }
   return w;
 }
};
struct Cut{Bits del;int d=0,g=0;};
struct Boundary {
  int n,s,len,lb,need,baseN,counts=0,nodes=0,cap=0,unresolved=0,rootLB=0;
  int a[MAXD],b[MAXD],central[MAXD]{};
  ll value[MAXD];
  Bits targ,protected_,opt;
  Flow net{0,1};
  Cut best;
  int bestlimit;
  string id;
  vector<int> proof;
  Boundary(string pid):id(pid){
    ifstream f("data/cut_"+pid+".txt");f>>n>>s>>len>>lb;assert(f&&n<=MAXD);
    for(int i=s;i<n;i++){
      int tar,ok;f>>a[i]>>b[i]>>tar>>ok>>value[i];
      if(tar)targ.set(i);else opt.set(i);
      if(ok)protected_.set(i);
    }
    baseN=n-s;
    net.s=2*n;net.t=net.s+1;
    array<Bits,MAXD> up,down;
    for(int i=s;i<n;i++){
       up[i].set(i);
       if(protected_[i])up[i]|=up[a[i]]|up[b[i]];
    }
    for(int i=n-1;i>=s;i--){
       down[i].set(i); if(protected_[i]){down[a[i]]|=down[i];down[b[i]]|=down[i];}
    }
    for(int i=s;i<n;i++)central[i]=int(up[i].count()*down[i].count());
  }
  Bits exposed(const Bits& D)const{
    Bits r;
    for(int i=s;i<n;i++)if(protected_[i] && !D[i] && (D[a[i]] || D[b[i]]))r[i]=1;
    return r;
  }
  Cut calc(Bits D)const{return {D,int(D.count()),int(exposed(D).count())};}
  Cut mincut(int p,int q,const Bits& inc,const Bits& exc){
     counts++;
     constexpr int inf=10000000;
     net.clear();
     for(int i=s;i<n;i++){
        if(opt[i])net.link(net.s,i,p);
        if(inc[i])net.link(net.s,i,inf);
        if(exc[i]||targ[i])net.link(i,net.t,inf);
        if(protected_[i]){
           if(opt[a[i]])net.link(a[i],i+n,inf);
           if(a[i]!=b[i] && opt[b[i]])net.link(b[i],i+n,inf);
           net.link(i+n,i,q);
        }
     }
     int v=net.run();
     Bits D;for(int i=s;i<n;i++)if(net.level[i]>=0)D.set(i);
     Cut r=calc(D);assert(v==p*((int)opt.count()-r.d)+q*r.g);
     return r;
  }
  // With the paid boundary fixed, prune everything that cannot reach a
  // protected demand before the next paid site.
  Cut drop(Bits grant,Bits exc)const{
      Bits seen=exc|targ;
      for(int i=n-1;i>=s;i--)if(seen[i] && protected_[i] && !grant[i]){seen.set(a[i]);seen.set(b[i]);}
      return calc(opt&~seen);
  }
  void admit(const Cut& r){
      if(r.d>=need && (r.g<best.g || (r.g==best.g&&r.d>best.d)))best=r;
  }
  void greedy(Cut A,const Bits& inc,const Bits& exc){
      auto orig=exposed(A.del);A=drop(orig,exc);
      assert((A.del&inc)==inc);
      while(A.d<need && A.g<best.g){
        Cut next=A;Bits grant=exposed(A.del);
        double merit=-1;
        for(int i=s;i<n;i++)if(protected_[i] && !A.del[i] && !grant[i]){
           grant.set(i);Cut r=drop(grant,exc);grant.reset(i);
           if(r.d<=A.d)continue;
           double val=double(r.d-A.d+0.001*central[i])/(max(0,r.g-A.g)+0.01);
           if(val>merit){next=r;merit=val;}
        }
        if(next.d==A.d)break;
        A=next;
      }
      admit(A);
  }
  int branch(Bits inc,Bits exc,int depth,int oldlb){
      if(nodes++>=cap){unresolved++;return oldlb;}
      Cut B=calc(opt&~exc);if(B.d<need)return 999;
      admit(B);
      Cut A=inc.none()?Cut{}:mincut(0,1,inc,exc);
      admit(A);
      if(depth<3 || (depth<12 && best.g>oldlb+1))greedy(A,inc,exc);
      int lower=max(oldlb,A.g);
      if(lower>=best.g || A.d>=need)return lower;
      for(;;){
        assert(B.d>=need && A.d<need && B.g>=A.g);
        int p=B.g-A.g,q=B.d-A.d;
        if(!p)return A.g;
        Cut M=mincut(p,q,inc,exc);admit(M);
        int z=q*M.g+p*(need-M.d);
        lower=max(lower,(z+q-1)/q);
        if(!depth)rootLB=lower;
        if(lower>=best.g)return lower;
        if(M.g*q-M.d*p==A.g*q-A.d*p)break;
        if(M.d>=need)B=M;else A=M;
      }
      Bits delta=B.del&~A.del;
      int pick=-1;
      for(int u=delta._Find_first();u<n;u=delta._Find_next(u))if(pick<0 || central[u]>central[pick])pick=u;
      if(pick<0)throw runtime_error("undistinguished cut");
      inc.set(pick);
      int l=branch(inc,exc,depth+1,lower);
      if(best.g<=lower)return lower;
      inc.reset(pick);exc.set(pick);
      int r=branch(inc,exc,depth+1,lower);
      return max(lower,min(l,r));
  }
  void solve(int d,int budget,string goal){
     counts=nodes=rootLB=unresolved=0;cap=budget;need=d;
     best=calc(opt);
     if(need>best.d)return;
     double start=seconds();
     int lbFinal=min(branch({},{},0,0),best.g);
     cout<<id<<","<<goal<<","<<len<<","<<baseN<<","<<lb<<","<<need<<","<<protected_.count()<<","<<rootLB<<","<<lbFinal<<","<<best.g<<","<<best.d<<","<<nodes<<","<<counts<<","<<unresolved<<","<<seconds()-start<<",";
     for(int u=0;u<n;u++)if(best.del[u])cout<<value[u]<<" ";
     cout<<",";
     auto f=exposed(best.del);for(int u=0;u<n;u++)if(f[u])cout<<value[u]<<" ";
     cout<<endl;
  }
};
int main(int argc,char**argv){
 vector<string> ids;
 if(argc>1 && string(argv[1]).ends_with(".txt"))ids=names(argv[1]);
 else if(argc>1)ids.push_back(argv[1]);
 else ids=names();
 int nodes=argc>2?atoi(argv[2]):10000;
 cout<<"id,goal,reference,distinct,LB48,min_deletions,protected,root_bound,lower,upper,deleted,nodes,flows,open,time_s,deletion_values,exposed_values\n";
 for(auto &id:ids){
    Boundary m(id);
    if(argc>3){
       for(int j=3;j<argc;j++)m.solve(atoi(argv[j]),nodes,"manual");
    }else{
       if(m.lb)m.solve(m.baseN-(m.lb*29)/20+3,nodes,"rho145");
       m.solve(m.baseN-(m.len-10)+3,nodes,"minus10");
    }
 }
}
