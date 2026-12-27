// SPDX-License-Identifier: Apache-2.0
// Additive FFT using the binary polynomial basis and exact affine mask search.
// Native, no KMB input and no simulator state.
#include <cstdint>
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>
#include <algorithm>
#include <array>
using namespace std;
constexpr unsigned Q=4096, MOD=0x1053;
using fe=uint16_t;
using poly=vector<fe>;
static fe lg[Q],ex[2*Q+2],xval[4095];
inline fe mul(unsigned a,unsigned b){return a&&b?ex[lg[a]+lg[b]]:0;}
static fe powf2(fe a,int n){return !n?1:a?ex[(lg[a]*n)%4095]:0;}
fe eval(const poly& p,fe x) {
  fe r=0;for(auto a=p.rbegin();a!=p.rend();a++)r=mul(r,x)^*a;return r;
}
static poly sub[13];
static long long scale,add,depth[13];
void build(){
  unsigned x=1;bool seen[4096]={};
  for(unsigned j=0;j<4095;++j){assert(!seen[x]&&x);seen[x]=true;
    lg[x]=j;xval[j]=ex[j]=ex[j+4095]=x;
    x=(x<<1)^((x&2048)?MOD:0);
  }
  assert(x==1);
  sub[0]={0,1};
  for(int d=0;d<12;d++){
    const auto& q=sub[d];
    fe k=eval(q,1<<d);assert(k);
    poly f(2*q.size()-1);
    for(size_t j=0;j<q.size();++j){f[2*j]^=mul(q[j],q[j]);f[j]^=mul(q[j],k);}
    sub[d+1]=f;
    for(int z=0;z<(1<<(d+1));z++)assert(eval(f,z)==0);
  }
}
void fft(const poly& p,int d,int t,fe* out) {
  if(!d){out[t]=p[0];return;}
  const auto& q=sub[d-1];int m=1<<(d-1);
  if((int)p.size()<=m){
    fft(p,d-1,t,out);fft(p,d-1,t+m,out);return;
  }
  depth[d]++;
  // Divide by the monic constant linearized polynomial S_(d-1).
  // Both residue updates are linear over GF(2), even at a nonzero offset.
  poly buf=p,div(p.size()-m);
  for(int j=p.size()-1;j>=m;--j){
    div[j-m]=buf[j];
    for(int h=1;h<m;h*=2){buf[h+j-m]^=mul(buf[j],q[h]);scale++;add++;}
  }
  buf.resize(m);
  for(int off:{t,t+m}){
    poly r=buf;fe w=eval(q,off);
    if(w)for(size_t j=0;j<div.size();j++){r[j]^=mul(w,div[j]);scale++;add++;}
    fft(r,d-1,off,out);
  }
}
int main(int argc,char** argv){
 build();mt19937 gen(781231);int trials=argc==2?atoi(argv[1]):128;
 fe out[4096]={};
 for(int it=0;it<32;++it){
   poly p(35+it%2);for(auto& x:p)x=gen()%4096;
   scale=add=0;fft(p,12,0,out);
   for(int j=0;j<4096;++j)assert(out[j]==eval(p,j));
   if(it<2)fprintf(stderr,"degree=%d constant_muls=%lld adds=%lld full_fft_extra_qubits_if_materialized=%d\n",int(p.size()-1),scale,add,12*(4096-int(p.size())));
 }
 // Fix 68 independent masks. On the other 4027 positions the two remaining
 // syndromic directions are denoted by 1,x after dividing by x*prod(x+a).
 // Normalize one point to 0 so slope-only lines through the origin are a
 // nested 69-fixed, one-parameter family. Random shifts preserve uniformity.
 puts("trial,one_matches,two_matches,one_T,two_T,difference_T");
 long long save=0,one=0,two=0;int best=0;
 array<fe,4027> x,b;
 for(int k=0;k<4027;k++)x[k]=xval[k+68]^xval[68];
 for(int j=0;j<trials;j++){
    for(auto& val:b)val=gen()%4096;
    int opt=0,anchor=0;array<uint16_t,4096> hist;
    for(int a=0;a<4096;a++){
      hist.fill(0);
      if(!a){for(int k=0;k<4027;k++)++hist[b[k]];}
      else {auto tbl=ex+lg[a];++hist[b[0]];for(int k=1;k<4027;k++)++hist[tbl[lg[x[k]]]^b[k]];}
      int h=*max_element(hist.begin(),hist.end());opt=max(opt,h);
      anchor=max(anchor,int(hist[b[0]]));
    }
    assert(opt>=anchor);int dt=11*(opt-anchor);
    printf("%d,%d,%d,%d,%d,%d\n",j,anchor,opt,11*(4027-anchor),11*(4027-opt),dt);
    save+=dt;one+=11*(4027-anchor);two+=11*(4027-opt);best=max(best,dt);
 }
 fprintf(stderr,"samples=%d one=%.5f two=%.5f saving=%.5f largest_observed_saving=%d\n",trials,one/double(trials),two/double(trials),save/double(trials),best);
}