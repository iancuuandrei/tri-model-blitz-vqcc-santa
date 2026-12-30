// #81 adapts #79 for 6 lanes. Incremental nearest-rounding search over binary Givens split trees.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>
#include <numeric>
using namespace std;
namespace {
constexpr int N=76,K=75,V=151;
using Graph=array<array<int,2>,K>;
constexpr double pi=3.14159265358979323846;
struct Search {
  int n; const double* w; double lambda;
  Graph t;
  array<int,V> parent, sig;
  array<vector<double>, V> mass;
  array<vector<double>, K> old;
  array<double,K> price,bak;
  mt19937 gen;
  double ub[33],cs[33],sn[33];
  double score(int j) {
    auto &[p,c]=t[j];
    auto &l=mass[p],&r=mass[c],&u=mass[j];
    double acc=0;
    for(int i=0;i<n;++i) {
      double a=l[i],b=r[i],z=a+b;
      double x=sqrt(a),y=sqrt(b);
      int k=0;
      // Exact cell boundaries, then squared chord for the closest angle.
      for(int d=32;d;d>>=1) if(k+d<=32 && b>ub[k+d]*a) k+=d;
      double dx=x*sn[k]-y*cs[k];
      u[i]=z;
      acc+=w[i]*(lambda<0 ? (j<12 ? 0. : z) : dx*dx+lambda*z);
    }
    return acc;
  }
  void run(const double* u,const int* e,int* out,int steps,int seed,int constrained) {
    gen.seed(seed);
    for(int i=0;i<=32;i++) {
      sn[i]=sin(i*pi/64);cs[i]=cos(i*pi/64);
      double x=tan((i-.5)*pi/64); ub[i]=x*x;
    }
    for(auto &a:mass)a.resize(n);
    for(auto &a:old)a.resize(n);
    sig.fill(0);
    int rep[N];
    for(int i=0;i<N;i++){
      rep[i]=K+i;
      for(int k=0;k<n;k++){double x=u[k*N+i];mass[K+i][k]=x*x;}
    }
    double cost=0;
    for(int j=K-1;j>=0;j--){
      int a=e[j*2],b=e[j*2+1];t[j]={rep[a],rep[b]};
      parent[rep[a]]=parent[rep[b]]=j;
      if(constrained) {
        if(sig[rep[a]]!=sig[rep[b]])abort();
        sig[j]=sig[rep[a]]^(1<<(j%6));
      }
      rep[a]=j; cost+=(price[j]=score(j));
    }
    parent[0]=-1;
    Graph best=t;
    double opt=cost,scale=cost/K;
    int tick=0;
    for(int it=0;it<steps;++it){
      int a,b,i,j;
      do {
        a=1+gen()%(V-1);b=1+gen()%(V-1); i=parent[a];j=parent[b];
      } while(i==j||a<=j||b<=i||sig[a]!=sig[b]);
      int ia=(t[i][1]==a),ib=(t[j][1]==b);
      swap(t[i][ia],t[j][ib]);
      // Descending internal ids below their LCA, plus that LCA only.
      int list[K],m=0,x=i,y=j;
      do {
        if(x==y){list[m++]=x;break;}
        if(x>y){list[m++]=x;x=parent[x];} else {list[m++]=y;y=parent[y];}
      }while(1);
      double delta=0;
      for(int k=0;k<m;++k){
        int p=list[k]; swap(mass[p],old[p]);bak[p]=price[p];price[p]=score(p);
        delta+=price[p]-bak[p];
      }
      const double temp=.065*scale*exp(-6.0*it/steps);
      if(delta<0 || generate_canonical<double,32>(gen)<exp(-delta/temp)){
        swap(parent[a],parent[b]);cost+=delta;
        if(cost<opt){opt=cost;best=t;}
      } else {
        for(int k=0;k<m;k++){int p=list[k];swap(mass[p],old[p]);price[p]=bak[p];}
        swap(t[i][ia],t[j][ib]);
      }
    }
    int wire[V];for(int i=0;i<N;i++)wire[i+K]=i;
    for(int j=K-1;j>=0;j--){
      int a=wire[best[j][0]],b=wire[best[j][1]];
      if(a>b)swap(a,b);
      wire[j]=a;out[2*j]=a;out[2*j+1]=b;
    }
  }
};
}
extern "C" __declspec(dllexport) void improve(int n,const double *u,const double *w,const int *e,int *out,int steps,int seed,int constrained,double penalty){
  Search s; s.n=n;s.w=w;s.lambda=penalty;
  s.run(u,e,out,steps,seed,constrained);
}

