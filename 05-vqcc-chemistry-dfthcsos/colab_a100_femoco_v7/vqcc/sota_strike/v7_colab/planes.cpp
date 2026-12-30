// SPDX-License-Identifier: Apache-2.0
// Modified #80: extend maximum Hn from 120 to 127 using the same unsigned 128-bit storage.
// #79. Constructive contraction of L=15/31 mixed columns, with a pool
// of earlier planes and optional holes. No external bit matrices or plans.
#include <cstdint>
#include <array>
#include <bit>
#include <vector>
#include <algorithm>
#include <random>
#include <cassert>
#include <cstring>
using namespace std;
using H=__uint128_t;
using U=uint32_t;
struct Term { H f,g; U y,z,mask; };
constexpr int MAX=1024, NW=MAX/64;
struct Row{
  uint64_t a[NW];
  int first(int n)const{for(int j=0;j<n;j++)if(a[j])return 64*j+countr_zero(a[j]);return -1;}
  void flip(int k){a[k>>6]^=1ull<<(k&63);}
  bool has(int k)const{return a[k>>6]>>(k&63)&1;}
  void operator^=(const Row& x){for(int j=0;j<NW;j++)a[j]^=x.a[j];}
};
struct Equation{Row x;bool rhs;};
struct System{
  array<int,MAX> ids;
  vector<Equation> eq;
  int limbs;
  System(int n):limbs((n+63)>>6){ids.fill(-1);}
  void undo(int size){while((int)eq.size()>size){ids[eq.back().x.first(limbs)]=-1;eq.pop_back();}}
  bool add(Equation E){
    while(1){
      int k=E.x.first(limbs);
      if(k<0)return !E.rhs;
      if(ids[k]<0){ids[k]=(int)eq.size();eq.push_back(E);return true;}
      auto& a=eq[ids[k]];E.x^=a.x;E.rhs^=a.rhs;
    }
  }
  Row solve(){
    Row sol{};
    for(int k=MAX-1;k>=0;k--)if(ids[k]>=0){
      auto& e=eq[ids[k]];U z=e.rhs;
      for(int j=0;j<limbs;j++)z^=__builtin_parityll(e.x.a[j]&sol.a[j]);
      if(z)sol.flip(k);
    }
    return sol;
  }
};
inline bool independent(U x, const array<U,32>& base, U& residue){
  while(x&&base[countr_zero(x)])x^=base[countr_zero(x)];
  residue=x;return !!x;
}
struct Factor{ H f; U y; };
using Factors=vector<Factor>;
Factors reduce(vector<U> rows,int Hn){
  array<U,32> basis{};array<H,32> cols{};
  for(int h=1;h<Hn;h++){
    U a=rows[h];
    while(a){
      int i=countr_zero(a);
      if(!basis[i])basis[i]=a;
      cols[i]^=H(1)<<h;
      a^=basis[i];
    }
  }
  Factors r;
  for(int i=0;i<32;i++)if(basis[i])r.push_back({cols[i],basis[i]});
  return r;
}
inline int tz(H x){return uint64_t(x)?countr_zero(uint64_t(x)):64+countr_zero(uint64_t(x>>64));}
void toggle(vector<U>&x,const Term&t){
  for(H b=t.f;b;b&=b-1)x[tz(b)]^=t.y;
  for(H b=t.g;b;b&=b-1)x[tz(b)]^=t.z;
}
Factors contract(vector<U>&x,const vector<Term>&pool,vector<pair<int,int>>&holes,int L,int Hn,U mask,vector<Term>&writes,U* edits,mt19937&g,int tries){
  int np=pool.size(),n=np+holes.size();
  if(n>=MAX)return {};
  System s(n);array<U,32> base{};
  auto plain=reduce(x,Hn);
  // Start with exact existing low nullspace (it may be planted).
  array<U,32> bypivot{};
  for(auto a:plain)bypivot[countr_zero(a.y)]=a.y;
  vector<U> fixed;
  for(int j=0;j<L;j++)if(!bypivot[j]){
    U v=1u<<j;
    for(int k=L-1;k>=0;--k)if(bypivot[k]&&__builtin_parity(bypivot[k]&v))v|=1u<<k;
    fixed.push_back(v);
  }
  vector<Equation> eq(Hn);
  auto force=[&](U v){
    memset(eq.data(),0,sizeof(Equation)*Hn);
    for(int i=0;i<np;i++){
      const auto &p=pool[i];
      H a=(__builtin_parity(p.y&v)?p.f:0)^(__builtin_parity(p.z&v)?p.g:0);
      for(;a;a&=a-1)eq[tz(a)].x.flip(i);
    }
    for(int j=0;j<(int)holes.size();j++)if((v>>holes[j].second)&1)eq[holes[j].first].x.flip(np+j);
    int size=s.eq.size();
    for(int h=1;h<Hn;h++){
      eq[h].rhs=__builtin_parity(x[h]&v);
      if(!s.add(eq[h])){s.undo(size);return false;}
    }
    return true;
  };
  for(U v:fixed){U t;independent(v,base,t);base[countr_zero(t)]=t;bool ok=force(v);assert(ok);}
  for(int j=fixed.size();j<L;j++){
    if(int(n-s.eq.size())<Hn-18)break;
    bool ok=false;
    for(int it=0;it<tries;it++){
      U all=(1u<<L)-1, v=(it==0?all:((it%2?g()|g():g())&all)),t;
      if(!independent(v,base,t))continue;
      if(force(v)){base[countr_zero(t)]=t;ok=true;break;}
    }
    if(!ok)break;
  }
  Row sol=s.solve();
  for(int i=0;i<np;i++)if(sol.has(i)){writes[i].mask^=mask;toggle(x,pool[i]);}
  for(int j=0;j<(int)holes.size();j++)if(sol.has(np+j)){
    auto [h,l]=holes[j];x[h]^=1u<<l;edits[h*(L+1)+l+1]^=mask;
  }
  return reduce(x,Hn);
}
#ifdef _WIN32
#define PLANES_EXPORT extern "C" __declspec(dllexport)
#else
#define PLANES_EXPORT extern "C" __attribute__((visibility("default")))
#endif
PLANES_EXPORT int planes(int Hn,int L,int m,int seed,int tries,const U* mixed,const U* freebits,U* edits,uint64_t* out){
  if(Hn>127||L>31||m>31)return -1;
  mt19937 gen(seed);
  vector<Term> writes;int M=L+1;
  vector<pair<int,Factors>> pending;
  for(int b=0;b<m;b++){
    vector<U>x(Hn);vector<pair<int,int>> holes;
    U mask=1u<<b;
    for(int h=1;h<Hn;h++)for(int l=1;l<M;l++){
      if(mixed[h*M+l]&mask)x[h]|=1u<<(l-1);
      if(freebits[h*M+l]&mask)holes.emplace_back(h,l-1);
    }
    if(writes.size()+holes.size()>=MAX)return -2;
    auto r=contract(x,writes,holes,L,Hn,mask,writes,edits,gen,tries);
    // Each two rank-one factors give one CCX. Two odd output ranks can
    // share one product by changing both low bases on their common terms.
    if(r.size()%2)pending.emplace_back(b,r);
    else for(int i=0;i<(int)r.size();i+=2)writes.push_back({r[i].f,r[i+1].f,r[i].y,r[i+1].y,mask});
    if(pending.size()==2||b==m-1){
      if(pending.size()==2){
        auto &[xid,a]=pending[0];auto &[yid,d]=pending[1];
        // Need low u in span(a) \ span(d except dropped), and v vice versa.
        // For each matrix include both u,v in its extended basis. We can
        // change its dropped term by freely adding the other low direction
        // to the retained span if this direction is in that span.
        array<U,32> A{},B{};
        auto ins=[](array<U,32>&t,U x){U z;if(independent(x,t,z))t[countr_zero(z)]=z;};
        auto expand=[&](const Factors& c){vector<U> y(Hn);for(auto t:c)toggle(y,{t.f,0,t.y,0,0});return y;};
        auto xa=expand(a),xd=expand(d);
        // Take different pivot functionals alpha, beta on low space.
        // Shared contribution is (xa alpha) u + (xd beta) v with
        // alpha(u)=beta(v)=1 and alpha(v)=beta(u)=0. Alpha must be a
        // pivot of xa and beta one of xd. This makes both remainders rank-1
        // smaller if u,v are in BOTH row spaces.
        for(auto t:a)ins(A,t.y);
        for(auto t:d)ins(B,t.y);
        vector<U> common;
        // Kernel of the concatenation of the two bases.
        array<U,32> pv{},rep{};
        for(int j=0;j<2;j++)for(auto t:(j?d:a)){
          U x=t.y,y=j?0:x;
          while(x&&pv[countr_zero(x)]){int k=countr_zero(x);x^=pv[k];y^=rep[k];}
          if(!x)common.push_back(y);
          else{int k=countr_zero(x);pv[k]=x;rep[k]=y;}
        }
        if(common.size()>=2){
          U u=common[0],v=common[1];int ui=countr_zero(u);
          if((v>>ui)&1)v^=u;
          int vi=countr_zero(v);if((u>>vi)&1)u^=v;
          H f=0,g=0;
          for(int h=1;h<Hn;h++){if(xa[h]>>ui&1)f|=H(1)<<h;if(xd[h]>>vi&1)g|=H(1)<<h;}
          Term shared{f,g,u,v,(1u<<xid)|(1u<<yid)};
          toggle(xa,shared);toggle(xd,shared);
          auto ca=reduce(xa,Hn),cd=reduce(xd,Hn);
          if(ca.size()+1==a.size()&&cd.size()+1==d.size()){
            a=ca;d=cd;writes.push_back(shared);
          }
        }
      }
      for(auto &[idx,z]:pending){
        if(z.size()%2)z.push_back({0,0});
        for(int j=0;j<(int)z.size();j+=2)writes.push_back({z[j].f,z[j+1].f,z[j].y,z[j+1].y,1u<<idx});
      }
      pending.clear();
    }
  }
  for(auto t:writes){
    *out++=t.mask; *out++=t.y; *out++=t.z;
    *out++=uint64_t(t.f);*out++=uint64_t(t.f>>64);
    *out++=uint64_t(t.g);*out++=uint64_t(t.g>>64);
  }
  return writes.size();
}

