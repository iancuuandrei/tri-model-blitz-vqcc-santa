// SPDX-License-Identifier: Apache-2.0
// Shortest suffix dependency at each endpoint. Each pivot owns a distinct start.
// Scheduling in right endpoint order solves the interval cardinality problem.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>
using namespace std;
using U=uint64_t;
struct Col { U a[21]; };
Col H[4096],b[1344];
int F[8190],L[4096];
const int n=4095;
struct Interval {int l,r;};
using Vec=vector<int>;
using Schedule=vector<Interval>;
void columns(int shift=0){
  int x=1;
  for(int i=0;i<n;++i){F[i]=F[i+n]=x;L[x]=i;x*=2;if(x>=4096)x^=0x1053;}
  assert(x==1);
  Vec powers,seen(n);
  for(int i=0;i<=105;i++){
    int j=(i+shift+n)%n;
    if(!seen[j]){
      powers.push_back(j);
      for(int k=0;k<12;k++,j=(j*2)%n)seen[j]=1;
    }
  }
  assert(powers.size()*12<=1344);
  for(int x=1;x<4096;x++){
    H[x]={};
    int j=0;
    for(int e:powers){
      U v=F[L[x]*e%n];
      H[x].a[j/64]|=v<<(j%64);
      if(j%64>52)H[x].a[j/64+1]|=v>>(64-j%64);
      j+=12;
    }
  }
}
Schedule spans(const Vec& xs){
  int start[1344]={};
  Schedule out;
  for(int i=0;i<int(xs.size());i++) {
    int t=i+1;
    Col v=H[xs[i]];
    int j=20;
    while(true){
      while(j>=0&&!v.a[j])--j;
      if(j<0){out.push_back({t-1,i});break;}
      int k=j*64+63-__builtin_clzll(v.a[j]);
      if(!start[k]){b[k]=v; start[k]=t;break;}
      if(start[k]<t){swap(start[k],t);swap(v,b[k]);}
      for(int r=0;r<=j;r++)v.a[r]^=b[k].a[r];
    }
  }
  return out;
}
int countplan(const Schedule& s,int w,int overlap=0){
  int end[32];fill_n(end,w,-1);int cnt=0;
  for(auto [l,r]:s){
    if(end[0]>=l+overlap)continue;
    int j=0;
    while(j+1<w&&end[j+1]<l+overlap)j++;
    for(;j+1<w;j++)end[j]=end[j+1];
    end[w-1]=r;cnt++;
  }
  return cnt;
}
int emit(string name,const Vec& x,int shift=0){
  Schedule s=spans(x);
  int length=4096,small=0;
  for(auto [l,r]:s){length=min(length,r-l+1);small+=r-l<256;}
  cout<<name<<","<<shift<<","<<x.size()<<","<<x.size()-s.size()<<","<<length<<","<<small;
  for(int o:{0,1})for(int w:{14,20,25})cout<<","<<countplan(s,w,o);
  cout<<endl;
  return countplan(s,14);
}
Vec power(int m,int step=1){
  Vec x;
  for(int i=0;i<n/m;i++)for(int j=0;j<m;j++){
    int v=F[((i+j*(n/m))*step)%n];if(v>=70)x.push_back(v);
  }
  return x;
}
int mul(int x,int y){return x&&y?F[L[x]+L[y]]:0;}
Vec flat(int k){
  int step=n/((1<<k)-1);
  int r=1; Vec order{0};
  for(int j=0;j<12;j++){
    int u=mul(r,F[step*(j%k)%n]);
    int m=order.size();for(int i=0;i<m;i++)order.push_back(order[i]^u);
    if((j+1)%k==0)r=mul(r,2);
  }
  Vec seen(4096);
  for(int x:order)assert(!seen[x]++);
  order.erase(remove_if(order.begin(),order.end(),[](int a){return a<70;}),order.end());
  return order;
}
Vec expand(const Vec& order,int d){
  Vec xs;for(auto u:order)for(int j=0;j<d;j++)if(u*d+j>=70)xs.push_back(u*d+j);
  return xs;
}
int main(int argc,char**argv){
  columns();
  cout<<"family,shift,points,rank,shortest,span_le_256,W14,W20,W25,shared14,shared20,shared25"<<endl;
  for(int d:{1,2,3,4,6})emit("additive"+to_string(d),flat(d));
  for(int m:{4095,117,195,273,315,455,585,819,1365})emit("multiplicative"+to_string(m),power(m));
  for(auto [m,s]:vector<pair<int,int>>{{117,1},{195,131},{273,177},{315,211},{455,357},{585,481},{819,765},{1365,1265},{4095,1}}){
    columns(s); emit("weighted"+to_string(m),power(m),s);
  }
  columns();
  mt19937 gen(121435);
  int best=-1;
  auto save=[&](int val,const Vec& x){
    if(val<=best)return;
    best=val;
    ofstream o("receipts/order.txt");
    for(int i:x)o<<i<<" ";
    o<<"\n";cerr<<"best "<<best<<endl;
  };
  for(int d:{32,64,16,8,4,2,1}){
    Vec u(4096/d);iota(u.begin(),u.end(),0);
    int val=countplan(spans(expand(u,d)),14);
    save(val,expand(u,d));
    int trials=argc==1?30:atoi(argv[1]);
    for(int t=0;t<trials;t++){
      Vec v=u;
      int sz=1<<(gen()%(1+__builtin_ctz(128/d)));
      int i=gen()%(v.size()/sz),j=gen()%(v.size()/sz);
      if(i==j)continue;
      if(gen()%4){int f=512/d/sz; j=i/f*f+gen()%f;}
      if(i==j)continue;
      for(int k=0;k<sz;k++)swap(v[i*sz+k],v[j*sz+k]);
      auto xs=expand(v,d);
      int a=countplan(spans(xs),14);
      save(a,xs);
      double temp=1.1*(1.-t*1./trials)+0.04;
      if(a>=val || (gen()+0.5)/4294967296.<exp((a-val)/temp)){val=a;u=v;}
    }
    emit("anneal"+to_string(d),expand(u,d));
  }
  return 0;
}
