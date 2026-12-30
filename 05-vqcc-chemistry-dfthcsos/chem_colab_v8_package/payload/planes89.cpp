// Colab V8 portable exports
#ifndef _WIN32
#define __declspec(x)
#endif
#include <cstdint>
#include <cmath>
#include <array>
// SPDX-License-Identifier: Apache-2.0
// Astra 86. Rebuilt from Astra 84 for the Windows x64 release.
// Arbitrary-fanout paired-plane search, L=3..8. One native worker. Packed row-space
// constraints, canonical quotient coordinates, and an exact incidence FWHT.
// All masks are GF(2). No restriction on the weight of an output subset.
#include <cstdint>
#include <bit>
#include <vector>
#include <algorithm>
#include <random>
#include <array>
#include <unordered_set>
using namespace std;
using U=uint32_t;
using V=uint64_t;
struct Atom{ U s,y,z; };
struct Node{ vector<Atom> atoms; vector<V> masks; };
struct Child{ int survivor,parent; V mask,hash; };
int parity(V x){return popcount(x)&1;}
template<class T> bool add(T* b,T x){
 while(x){int i=countr_zero(x); if(!b[i]){b[i]=x;return true;} x^=b[i];}
 return false;
}
V canon(array<V,64> b){
 V h=0x1878427a8637a21dULL;
 for(int k=63;k>=0;k--) if(b[k]){
   for(int j=0;j<k;j++) if(b[j]>>k&1)b[j]^=b[k];
   h^=b[k];h*=0x100000001b3ULL;
 }
 return h;
}
vector<U> kernel(array<U,32> b,int m){
 vector<U> r;
 for(int j=0;j<m;j++)if(!b[j]){
  U x=1u<<j;
  for(int i=j-1;i>=0;i--)if(parity(x&b[i]))x^=1u<<i;
  r.push_back(x);
 }
 return r;
}
using Col=array<V,4>;
struct Cover{
 array<Col,256> piv{};
 int pivot(U s,U y,int m) {
    Col c{};
    while(y){int i=countr_zero(y)*m; y&=y-1;c[i>>6]^=V(s)<<(i&63);
      if((i&63)+m>64)c[1+(i>>6)]^=V(s)>>(64-(i&63));}
    for(int k=0;k<4;k++)while(c[k]){
      int i=k*64+countr_zero(c[k]);
      if(!piv[i][k]){piv[i]=c;return i;}
      for(int l=k;l<4;l++)c[l]^=piv[i][l];
    }
    return -1;
 }
};
bool extract(vector<Atom> atoms,int m,int need,int odd,mt19937_64& rng,U* out) {
 if((int)atoms.size()<need)return false;
 Cover b;int rank=0;
 for(auto a:atoms){rank+=b.pivot(a.s,a.y,m)>=0;rank+=b.pivot(a.s,a.z,m)>=0;}
 if(rank<2*need+odd)return false;
 for(int t=0;t<100;t++){
  Cover c;int j=0;shuffle(atoms.begin(),atoms.end(),rng);
  for(auto a:atoms){
   int i=c.pivot(a.s,a.y,m);if(i<0)continue;
   if(c.pivot(a.s,a.z,m)<0){c.piv[i]={};continue;}
   out[j++]=a.s;out[j++]=a.y;out[j++]=a.z;
   if(j==3*need)return true;
  }
 }
 return false;
}
extern "C" __declspec(dllexport) int plane84(int m,int L,int d,int target,int bw,int seed,int tries,const U* constraints,U* out,int* log) {
 if(m<2||m>30||L<3||L>8||d>63||target>d||target<1||bw>64)return -1;
 mt19937_64 rng(seed);
 int N=1<<L, need=(m*L-target)/2;
 vector<array<U,256>> rows(d);
 for(int i=0;i<d;i++)for(int x=1;x<N;x++)
    rows[i][x]=rows[i][x&(x-1)]^constraints[i*L+countr_zero((U)x)];
 auto expand=[&](V a){array<U,256> r{};while(a){
  auto& v=rows[countr_zero(a)];a&=a-1;
  for(int j=1;j<N;j++)r[j]^=v[j];}return r;};
 auto fresh=[&](auto& b){
   V v;do{v=rng()&((1ULL<<d)-1);}while(!add(b.data(),v));return v;};
 vector<int> hist(1<<16);
 for(int t=0;t<tries;t++){
   int init=min(target,max(1,(m-3)/2));Node root;
   array<V,64> B{};vector<array<U,256>> c;
   for(int i=0;i<init;i++){V v=fresh(B);root.masks.push_back(v);c.push_back(expand(v));}
   // One canonical basis for each binary plane. For each, the entire kernel
   // of the two evaluations gives all admissible fanout vectors.
   for(int y=1;y<N;y++)for(int z=y+1;z<N;z++)if((y^z)>z){
     array<U,32> b{};for(auto& r:c){add(b.data(),r[y]);add(b.data(),r[z]);}
     auto K=kernel(b,m);U s=0;
     int lim=min(12,(int)K.size());
     for(U i=1;i<(1u<<lim);i++){s^=K[countr_zero(i)];root.atoms.push_back({s,U(y),U(z)});}
   }
   if(root.atoms.size()>600000)return -2;
   vector<Node> beam;beam.push_back(move(root));
   for(int step=init;step<=target;step++){
     if(beam.empty())break;
     log[step]=max(log[step],int(beam.front().atoms.size()));
     if(step==target){
       for(auto& n:beam)if(extract(n.atoms,m,need,(m*L-target)&1,rng,out))return need;
       break;
     }
     vector<Child> cand;unordered_set<V> seen;
     int K=min(d-step,(step==init||target-step<=2)?16:13);
     for(int p=0;p<(int)beam.size();p++){
       auto& parent=beam[p];auto& a=parent.atoms;
       array<V,64> b{};for(V v:parent.masks)add(b.data(),v);
       auto basis=b;
       V tab[16];array<U,256> f[16];
       for(int j=0;j<K;j++){tab[j]=fresh(b);f[j]=expand(tab[j]);}
       int size=1<<K;fill_n(hist.data(),size,0);
       for(auto w:a){
          int x=0,y=0;
          for(int i=0;i<K;i++){
             x|=parity(f[i][w.y]&w.s)<<i;y|=parity(f[i][w.z]&w.s)<<i;
          }
          ++hist[x];++hist[y];++hist[x^y];
       }
       for(int l=1;l<size;l*=2)for(int j=0;j<size;j+=l*2)for(int k=j;k<j+l;k++){
         int x=hist[k],y=hist[k+l];hist[k]=x+y;hist[k+l]=x-y;
       }
       vector<pair<int,int>> good;
       for(int i=1;i<size;i++){int q=(hist[i]+int(a.size()))/4;if(q>=need)good.emplace_back(q,i);}
       int keep=min((int)good.size(),step==init?bw:12);
       partial_sort(good.begin(),good.begin()+keep,good.end(),greater<>());
       for(int i=0;i<keep;i++){
         auto [q,u]=good[i];V v=0;
         while(u){v^=tab[countr_zero((U)u)];u&=u-1;}
         auto bb=basis;add(bb.data(),v);V h=canon(bb);
         if(seen.insert(h).second)cand.push_back({q,p,v,h});
       }
     }
     sort(cand.begin(),cand.end(),[](auto& a,auto& b){return a.survivor!=b.survivor?a.survivor>b.survivor:a.hash<b.hash;});
     vector<Node> next;
     for(auto& q:cand){
       auto& parent=beam[q.parent];auto f=expand(q.mask);
       Node n;n.masks=parent.masks;n.masks.push_back(q.mask);n.atoms.reserve(q.survivor);
       for(auto w:parent.atoms)if(!parity(f[w.y]&w.s)&&!parity(f[w.z]&w.s))n.atoms.push_back(w);
       if((int)n.atoms.size()!=q.survivor)return -3;
       next.push_back(move(n));if((int)next.size()==bw)break;
     }
     beam.swap(next);
   }
 }
 return 0;
}
