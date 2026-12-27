// SPDX-License-Identifier: Apache-2.0
// Truth-table search for a final layer of <=8 products after a fixed
// six-product norm and three-product GF(8) inverse. Quotient out the
// 15 available signals and six desired outputs. At most two independent
// off-target directions may remain. Exhaust the low-dimensional cosets.
#include <bit>
#include <cstdint>
#include <iostream>
#include <vector>
#include <array>
#include <cassert>
#include <algorithm>
#include <fstream>
using namespace std;
using U=uint64_t;
struct Bin {
 U r[64]{},tag[64]{};
 U reduce(U a)const{
   U h=0,o=0;
   while(a){
    int i=countr_zero(a);
    if(!r[i]){o^=U(1)<<i;a&=a-1;continue;}
    a^=r[i];h^=tag[i];
   }
   U out=h;
   int t=6;for(int i=0;i<64;i++)if(!r[i]){out|=((o>>i)&1)<<t;t++;}
   return out;
 }
 bool put(U a,U w=0){
  while(a){
    int i=countr_zero(a);
    if(!r[i]){r[i]=a;tag[i]=w;return true;}
    a^=r[i];w^=tag[i];
  }return false;
 }
};
struct Basis {
 unsigned char c[6]{};
 int rank()const{int n=0;for(auto u:c)n+=!!u;return n;}
 void add(unsigned x){while(x){int i=countr_zero(x);if(!c[i]){c[i]=x;return;}x^=c[i];}}
 void merge(const Basis& d){for(auto x:d.c)add(x);}
};
struct Group {U residue;unsigned start;Basis basis;};
unsigned f8(unsigned a,unsigned b){unsigned r=0;for(;b;b>>=1){if(b&1)r^=a;a<<=1;if(a&8)a^=11;}return r;}
unsigned inv(unsigned n){n=f8(n,n);return f8(n,f8(n,n));}
int main(int argc,char**argv){
 int d=argc==1?15:atoi(argv[1]);assert(d>=9&&d<=15);
 U x[15]={},y[6]={};
 int L[6]={6,2,7,1,4,5},R[6]={5,4,6,3,1,2};
 for(unsigned a=0;a<8;a++)for(unsigned b=0;b<8;b++){
   unsigned u=a|(b<<3);U t=U(1)<<u;
   unsigned n=f8(a,a)^f8(a,b)^f8(5,f8(b,b)),w=inv(n);
   unsigned out=f8(a^b,w)|(f8(b,w)<<3);
   for(int j=0;j<6;j++){
     if(u>>j&1)x[j]^=t;
     if(out>>j&1)y[j]^=t;
     if(popcount(unsigned(L[j])&a)&popcount(unsigned(R[j])&b)&1)x[j+9]^=t;
   }
   for(int j=0;j<3;j++)if(w>>j&1)x[j+6]^=t;
 }
 Bin s;for(auto t:x)assert(s.put(t));for(int j=0;j<6;j++)assert(s.put(y[j],1<<j));
 U tab[8][256];for(int i=0;i<8;i++)for(int j=0;j<256;j++)tab[i][j]=s.reduce(U(j)<<(8*i));
 U len=U(1)<<d;
 vector<U> vs(len);
 for(U i=1;i<len;i++)vs[i]=vs[i&(i-1)]^x[countr_zero(i)];
 vector<U> keys;keys.reserve((len-1)*(len-2)/6);
 for(U a=1;a<len;a++)for(U b=a+1;b<len;b++)if((a^b)>b){
   U v=vs[a]&vs[b],w=0;
   for(int i=0;i<8;i++,v>>=8)w^=tab[i][v&255];
   keys.push_back(w);
 }
 assert(keys.size()==(len-1)*(len-2)/6);
 sort(keys.begin(),keys.end());
 vector<Group> groups;long long hist[7]{};Basis base;U top=0;
 for(size_t i=0;i<keys.size();){
   U r=keys[i]>>6;unsigned o=keys[i]&63;
   Basis b;size_t j=i;
   while(j<keys.size()&&(keys[j]>>6)==r)b.add(o^(keys[j++]&63));
   if(!r){b.add(o);base=b;}
   else{hist[b.rank()]++;if(b.rank())groups.push_back({r,o,b});}
   top=max(top,U(j-i));i=j;
 }
 cout<<"{\"signals_as_controls\":"<<d<<",\"and_planes\":"<<keys.size()<<",\"zero_class_rank\":"<<base.rank()<<",\"max_class_size\":"<<top<<",\"nonzero_class_ranks\":[";
 for(int i=0;i<7;i++)cout<<(i?",":"")<<hist[i];
 cout<<"],\"nontrivial_groups\":"<<groups.size()<<flush;
 auto highest=[&](int count){int r=base.rank();for(int i=6;i>0&&count;i--){int k=min<long long>(hist[i],count);r+=i*k;count-=k;}return r;};
 int bound=highest(3)+1;
 U count=0,good=0;
 // The common 3-space W consists of output masks (v,v).
 // A triad can add at most one more output beyond its within-class
 // differences. Thus two dimensions outside W must already be present.
 Basis w;w.add(9);w.add(18);w.add(36);
 vector<int> singles,doubles;
 bound=0;
 constexpr U H=1<<21;
 vector<int> hash(H,-1);
 auto look=[&](U key){
   U i=(key*0x9E3779B97F4A7C15ULL)>>(64-21);
   while(hash[i]>=0 && groups[hash[i]].residue!=key)i=(i+1)&(H-1);
   return i;
 };
 for(int i=0;i<int(groups.size());i++){
  auto &g=groups[i];hash[look(g.residue)]=i; Basis t=w;t.merge(g.basis);
  if(t.rank()==4)singles.push_back(i);else if(t.rank()==5)doubles.push_back(i);else assert(t.rank()==3);
 }
 U triangles=0,spanning=0,probes=0;
 auto probe=[&](int i,int j,bool full){
   if(i==j)return;
   count++;auto &a=groups[i],&b=groups[j];
   U key=a.residue^b.residue;
   int t=hash[look(key)];
   if(t<0 && !full)return;
   Basis v=a.basis;v.merge(b.basis);
   if(t>=0){
    auto &c=groups[t];
    v.merge(c.basis);triangles++;
    if(v.rank()<5)return;
    spanning++;v.add(a.start^b.start^c.start);
   }else if(v.rank()>=5){
    probes++;
    auto f=lower_bound(keys.begin(),keys.end(),key<<6);
    if(f!=keys.end()&&(*f>>6)==key)v.add(a.start^b.start^(*f&63));
   }
   bound=max(bound,v.rank());
   if(v.rank()==6){
    if(!good)cerr<<"candidate residues "<<a.residue<<" "<<b.residue<<" "<<key<<endl;
    good++;
   }
 };
 for(int i:doubles)for(int j=0;j<int(groups.size());j++)probe(i,j,true);
 for(int i=0;i<int(singles.size());i++)for(int j=0;j<i;j++)probe(singles[i],singles[j],false);
 bound=max(bound,5);
 cout<<",\"outside_one\":"<<singles.size()<<",\"outside_two\":"<<doubles.size()<<",\"triangle_visits\":"<<triangles<<",\"rank5_visits\":"<<spanning<<",\"singleton_lookups\":"<<probes;
 cout<<",\"group_pairs\":"<<count<<",\"covers\":"<<good<<",\"target_dimension_upper_bound\":"<<min(bound,6)<<",\"excluded_17_in_fixed_family\":"<<(bound<6?"true":"false")<<"}"<<endl;
}
