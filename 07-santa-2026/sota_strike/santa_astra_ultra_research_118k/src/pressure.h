#pragma once
#include "schedule.h"
struct Pressure{
 using Bits=bitset<MAXD>;
 int n=0,s=0,m=0,K=48,seq[MAXD],pos[MAXD],cand[MAXD],buf[MAXD];
 int mom[MAXD],dad[MAXD],pnow[MAXD],tempW[MAXD],part[MAXD],idx[MAXD];
 Bits suffix[MAXD+1],sw[MAXD+1];
 array<vector<int>,MAXD> children;
 int overload=0,peak=0;Rng rng;
 double weight[MAXD+3]{},score=0;
 Pressure(U seed=20261227):rng(seed){}
 void init(const Dag& d,int k=48){
   n=d.n;s=d.s;K=k;m=d.length();assert(n<MAXD);
   for(int i=0;i<n;++i){children[i].clear();pos[i]=-1;}
   for(int i=0;i<m;i++){
      int u=seq[i]=d.order[i];pos[u]=i;
      auto [a,b,o]=d.e[u];assert(pos[a]<i&&pos[b]<i);
      mom[u]=a;dad[u]=b;children[a].push_back(u);
      if(a!=b)children[b].push_back(u);
   }
   suffix[m].reset();
   for(int i=m-1;i>=0;i--){
      int u=seq[i];auto bits=suffix[i+1];
      pnow[i]=int(bits.count())+!bits[u];
      bits.reset(u);bits.set(mom[u]);bits.set(dad[u]);suffix[i]=bits;
   }
   model(2.6,.15);
 }
 void model(double scale,double pres){
   for(int i=0;i<n+2;i++){
      weight[i]=(i>K? (i-K)*(i-K):0)+pres*pow(scale,clamp(i-K,-12,6));
   }
   score=0;peak=0;overload=0;
   for(int i=0;i<m;i++){
     peak=max(peak,pnow[i]);overload+=max(0,pnow[i]-K);score+=weight[pnow[i]];
   }
 }
 void export_order(Dag& d){d.order.assign(seq,seq+m);}
 int through(int t){
    // Select a live value that crosses the requested cut.
    int count=suffix[t].count();if(!count)return -1;
    int j=rng.pick(count),v=suffix[t]._Find_first();
    while(j--)v=suffix[t]._Find_next(v);
    return v;
 }
 bool move(double T,bool bias=true){
    if(m<2)return false;
    int x=rng.pick(m),y=rng.pick(m),q=rng.pick(100),l=0,r=0;
    bool push=y>x;
    if(bias && q>=60){
       int b=rng.pick(m);
       for(int j=0;j<12;j++){int t=rng.pick(m);if(pnow[t]>pnow[b])b=t;}
       int u=through(b);
       if(u<0)return false;
       if(q<78 && pos[u]>=0){x=pos[u];y=min(m-1,b+rng.pick(16));push=true;}
       else {
          int after=b;
          for(int v:children[u])after=max(pos[v],after);
          x=after;y=max(0,b-rng.pick(16));push=false;
          if(x>=m)return false;
       }
    }
    int u=seq[x];
    if(q<45){
       int low=max(pos[mom[u]],pos[dad[u]])+1;
       int high=m-1;for(int a:children[u])high=min(high,pos[a]-1);
       if(high<=low)return false;
       switch(rng.pick(5)){case 0:y=low;break;case 1:y=high;break;default:y=low+rng.pick(high-low+1);}
       if(x==y)return false;
       l=min(x,y);r=max(x,y);
       if(x<y){copy(seq+x+1,seq+y+1,cand+x);cand[y]=u;}
       else{copy(seq+y,seq+x,cand+y+1);cand[y]=u;}
    }else{
       // Move a node across an arbitrary interval together with exactly the
       // ancestor or descendant closure needed to preserve topological order.
       if(x==y)return false;
       l=min(x,y);r=max(x,y);
       Bits moved;moved.set(u);
       if(push){
          for(int j=l+1;j<=r;j++){
            int v=seq[j];if(moved[mom[v]]||moved[dad[v]])moved.set(v);
          }
       }else{
          for(int j=r;j>=l;j--){
            int v=seq[j];if(moved[v]){moved.set(mom[v]);moved.set(dad[v]);}
          }
       }
       int a=l,b=0;
       for(int j=l;j<=r;j++){
          int v=seq[j];
          if(moved[v]!=push)cand[a++]=v;else buf[b++]=v;
       }
       copy(buf,buf+b,cand+a);
       while(l<=r && seq[l]==cand[l])l++;
       while(l<=r && seq[r]==cand[r])r--;
       if(l>=r)return false;
    }
    auto bits=suffix[r+1];int count=bits.count(),diff=0;
    double delta=0;
    for(int j=r;j>=l;j--){
       int v=cand[j],a=mom[v],b=dad[v];
       int w=tempW[j]=count+!bits[v];
       delta+=weight[w]-weight[pnow[j]];
       diff+=max(0,w-K)-max(0,pnow[j]-K);
       count-=int(bits[v]);bits.reset(v);
       count+=!bits[a];bits.set(a);count+=!bits[b];bits.set(b);
       sw[j]=bits;
    }
    assert(bits==suffix[l]);
    if(delta>0 && (delta>48*T || rng.unit()>=exp(-delta/T)))return false;
    for(int j=l;j<=r;j++){
       seq[j]=cand[j];pos[seq[j]]=j;pnow[j]=tempW[j];suffix[j]=sw[j];
    }
    score+=delta;overload+=diff;
    return true;
 }
};
struct PSResult {int excess=99999,peak=99999; long long tried=0,accepted=0;};
inline PSResult pack(Dag &d,int cap,int rounds,int steps,U seed=7119973){
  Pressure opt(seed);opt.init(d,cap);
  PSResult rec;rec.excess=opt.overload;rec.peak=opt.peak;
  if(!rec.excess)return rec;
  Dag orig=d;
  for(int round=0;round<rounds && rec.excess>0;round++){
    opt.init(round%3==2 ? orig:d,cap);
    double logt=log(0.001),T0=(round%4==0?.23:round%4==1?1.8:round%4==2?.4:5.);
    for(int t=0;t<steps && rec.excess>0;++t){
       double phase=double(t)/steps;
       if((t&1023)==0)opt.model(1.7+4.*phase,.16-.151*phase);
       double T=T0*exp(logt*phase);
       rec.tried++;
       if(!opt.move(T))continue;
       rec.accepted++;
       if(opt.overload<rec.excess){
          opt.export_order(d);rec.excess=opt.overload;rec.peak=*max_element(opt.pnow,opt.pnow+opt.m);
       }
    }
  }
  return rec;
}
