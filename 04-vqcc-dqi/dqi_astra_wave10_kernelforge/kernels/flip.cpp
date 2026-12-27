// SPDX-License-Identifier: Apache-2.0
// Asymmetric search on rank-one tensors or alternating tensors with 24 inputs.
// Each accepted rewrite is an identity, audited against long division.
#include <immintrin.h>
#include <bit>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cassert>
#include <cstdlib>
#include <algorithm>
using namespace std;
using U=uint32_t;
using L=uint64_t;
struct RNG {
 L x;
 U operator()(U m){x^=x<<13;x^=x>>7;x^=x<<17;return U((L(U(x>>17))*m)>>32);}
};
static U mul(U a,U b){
 U z=0;for(;b;b>>=1){if(b&1)z^=a;a<<=1;if(a&4096)a^=0x1053;}
 return z;
}
struct Term { U a,b,c; };
struct System {
 Term a[96];int n=0;
 void put(Term t,bool wedge){if(t.a&&t.b&&t.c&&(!wedge||t.a!=t.b))a[n++]=t;}
 void rm(int i){a[i]=a[--n];}
 void audit(bool wr,bool wedge)const{
  U M[24][24]{};
  for(int k=0;k<n;k++){
   auto [a,b,c]=this->a[k];if(!wedge)b<<=12;
   assert(a&&b&&c&&a!=b&&a<1<<24&&b<1<<24);
   for(U x=a;x;x&=x-1)for(U y=b;y;y&=y-1){
    int i=countr_zero(x),j=countr_zero(y);
    if(i!=j)M[min(i,j)][max(i,j)]^=c; // diagonal terms are Clifford
   }
  }
  for(int i=0;i<24;i++)for(int j=i+1;j<24;j++){
    U z=i<12&&j>=12?mul(1u<<i,1u<<(j-12)):0;
    if(wr&&z)z|=mul(z,1u<<(j-12))<<12;
    assert(M[i][j]==z);
  }
 }
};
struct Hits{
 L lo=0,hi=0;
 void add(int k,U mask){if(k<64)lo|=L(mask)<<k;else hi|=mask;}
 void erase(int i){if(i<64)lo&=~(1ull<<i);else hi&=~(1ull<<(i-64));}
 int pick(RNG&r)const{
  U nl=popcount(lo),n=nl+popcount(hi);if(!n)return -1;
  U k=r(n);
  return k<nl?countr_zero(_pdep_u64(1ull<<k,lo)):64+countr_zero(_pdep_u64(1ull<<(k-nl),hi));
 }
};
// Gather all fields into structure-of-arrays form, including the third
// projective point of a decomposable bivector.
struct alignas(64) Index {
 U a[96]{},b[96]{},c[96]{},d[96]{};
 void set(int i,Term v){a[i]=v.a;b[i]=v.b;c[i]=v.c;d[i]=v.a^v.b;}
 template<bool exterior>int around(const System&S,int i,RNG&r,int&dup){
  auto p=_mm512_set1_epi32(a[i]),q=_mm512_set1_epi32(b[i]),w=_mm512_set1_epi32(c[i]),t=_mm512_xor_si512(p,q);
  Hits h,prefer;dup=-1;
  for(int k=0;k<S.n;k+=16){
    auto l=_mm512_load_si512(a+k),v=_mm512_load_si512(b+k),o=_mm512_load_si512(c+k);
    U valid=(S.n-k>=16?65535u:(1u<<(S.n-k))-1);
    U m=_mm512_cmpeq_epi32_mask(l,p),n=_mm512_cmpeq_epi32_mask(v,q),z=_mm512_cmpeq_epi32_mask(o,w);
    if(exterior){
     auto e=_mm512_load_si512(d+k);
     auto meets=[&](__m512i f){return U(_mm512_cmpeq_epi32_mask(f,l)|_mm512_cmpeq_epi32_mask(f,v)|_mm512_cmpeq_epi32_mask(f,e));};
     m=meets(p);n=meets(q);U g=meets(t);
     h.add(k,valid&(m|n|g|z));prefer.add(k,valid&((m&n)|(z&(m|n|g))));
    }else{
     h.add(k,valid&(m|n|z));prefer.add(k,valid&((m&n)|(z&(m|n))));
    }
  }
  h.erase(i);prefer.erase(i);dup=prefer.pick(r);return dup<0?h.pick(r):dup;
 }
};
struct Stats{L steps=0,plus=0,flip=0,merge=0,restarts=0,verify=0,mixed=0,atbase=0,lateral=0;};
void rotate(Term&t){t={t.b,t.c,t.a};}
inline void orient(Term&x,U u){if(x.a==u)return;if(x.b==u)swap(x.a,x.b);else {assert((x.a^x.b)==u);x.a=u;}}
inline void roll(Term&x,RNG&r){U k=r(6);if(k&1)swap(x.a,x.b);if(k>=4)x.a^=x.b;else if(k>=2)x.b^=x.a;}
template<bool exterior>void run(const char *file,L steps,L s){
 RNG r{s};bool wr=strstr(file,"wr")!=nullptr;
 System init;FILE*f=fopen(file,"r");assert(f);
 Term t;while(fscanf(f,"%u%u%u",&t.a,&t.b,&t.c)==3){
  if(exterior)t.b<<=12;
  init.put(t,exterior);
 }
 fclose(f);init.audit(wr,exterior);
 int best=init.n;System S=init;Stats st;
 Index ind;
 int cap=0,cold=0,dead=0;const int limit=wr?62:42;
 auto reset=[&](){S=init;for(int i=0;i<S.n;i++)ind.set(i,S.a[i]);cold=0;cap=init.n+1+r(5);st.restarts++;dead=0;};
 reset();
 for(L it=0;it<steps;it++){
  if(cold++>=6000||dead>100)reset();
  if((it&16383)==0){S.audit(wr,exterior);st.verify++;}
  int i=r(S.n),dup=-1,j=ind.around<exterior>(S,i,r,dup);
  bool force=dup<0&&S.n<cap&&(j<0||r(10)==0);
  if(force){j=r(S.n-1);j+=j>=i;}
  if(j<0){dead++;continue;}
  if(i==j)abort();
  auto x=S.a[i],y=S.a[j];int old=S.n;
  Term extra{};int rev=0;
  if constexpr (!exterior){
    if(dup>=0){for(;x.a!=y.a||x.b!=y.b;){rotate(x);rotate(y);if(++rev>3)abort();}
      x.c^=y.c;y={};
    }else{
      if(force){rev=r(3);for(int k=0;k<rev;k++){rotate(x);rotate(y);}}
      else while(x.a!=y.a){rotate(x);rotate(y);if(++rev>3)abort();}
      if(r(2)){swap(x.b,x.c);swap(y.b,y.c);
        extra={x.a^y.a,y.b,x.c};x.b^=y.b;y.c^=x.c;
        swap(x.b,x.c);swap(y.b,y.c);swap(extra.b,extra.c);
      }else{
        extra={x.a^y.a,y.b,x.c};x.b^=y.b;y.c^=x.c;
      }
    }
    for(int k=rev;k<3;k++){rotate(x);rotate(y);rotate(extra);}
  }else{
    roll(x,r);roll(y,r);
    U common=0;
    if(!force)for(U u:{x.a,x.b,x.a^x.b})if(u==y.a||u==y.b||u==(y.a^y.b)){common=u;break;}
    if(common){
      orient(x,common);orient(y,common);
      if(r(2))x.b^=common;
      if(r(2))y.b^=common;
      x.b^=y.b;y.c^=x.c;
    }else{
      if(x.c==y.c)st.lateral++;
      extra={x.a,y.b,x.c^y.c};x.b^=y.b;y.a^=x.a;
    }
  }
  if(j<i)swap(i,j);
  S.rm(j);if(j<S.n)ind.set(j,S.a[j]);
  S.rm(i);if(i<S.n)ind.set(i,S.a[i]);
  int m=S.n;S.put(x,exterior);S.put(y,exterior);S.put(extra,exterior);
  for(int k=m;k<S.n;k++){
    ind.set(k,S.a[k]);
    if(exterior){auto [a,b,c]=S.a[k];if((a&4095)&&(b&4095)&&((a^b)&4095))st.mixed++;}
  }
  assert(S.n<=cap);
  st.steps++;if(S.n>old)st.plus++;else if(S.n==old)st.flip++;else st.merge++;
  if(S.n<=best)st.atbase++;
  if(S.n<best){
    S.audit(wr,exterior);best=S.n;
    if(best<limit){
      char buf[500];snprintf(buf,sizeof buf,"receipts/winner-%s-%s-%d-%llu.dat",wr?"pair":"mul",exterior?"ext":"bil",best,(unsigned long long)s);
      FILE *out=fopen(buf,"wb");assert(out);for(int k=0;k<best;k++){auto [a,b,w]=S.a[k];fprintf(out,"%u %u %u\n",a,b,w);}fclose(out);break;
    }
  }
 }
 S.audit(wr,exterior);st.verify++;
 printf("%s %s %llu %d %d %llu %llu %llu %llu %llu %llu %llu %llu %llu\n",
  exterior?"ext":"bil",file,(unsigned long long)s,init.n,best,st.steps,st.flip,st.plus,st.merge,st.restarts,st.verify,st.mixed,st.atbase,st.lateral);
 fflush(stdout);
}
int main(int argc,char**argv){
 assert(argc>=5);L steps=strtoull(argv[2],0,10),s=strtoull(argv[3],0,10);
 for(int j=4;j<argc;j++){
   if(*argv[1]=='e')run<true>(argv[j],steps,s+j);
   else run<false>(argv[j],steps,s+j);
 }
}