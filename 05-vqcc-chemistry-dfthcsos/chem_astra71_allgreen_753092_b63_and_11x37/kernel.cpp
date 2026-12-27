// SPDX-License-Identifier: Apache-2.0
// Astra 71. Fixed-width GF(2) kernels for paired product synthesis.
#include <cstdint>
#include <bit>
#include <algorithm>
#include <vector>
#include <array>
#include <numeric>
#include <cstring>
#include <immintrin.h>
#ifdef _WIN32
#define EX extern "C" __declspec(dllexport)
#else
#define EX extern "C"
#endif
using U = uint64_t;
using I = __uint128_t;
struct Random {
 U s;
 U next() {
   U t = (s += 0x9e3779b97f4a7c15ULL);
   t = (t ^ (t>>30))*0xbf58476d1ce4e5b9ULL;
   t = (t ^ (t>>27))*0x94d049bb133111ebULL;
   return t ^ (t>>31);
 }
};
int lo(I x){return U(x)?std::countr_zero(U(x)):64+std::countr_zero(U(x>>64));}
struct Vec {
 U e[4];
 int top()const {
    for(int k=3;k>=0;k--) if(e[k])return k*64+63-std::countl_zero(e[k]);
    return -1;
 }
 Vec operator^(const Vec&b) const {return {e[0]^b.e[0],e[1]^b.e[1],e[2]^b.e[2],e[3]^b.e[3]};}
 Vec operator&(const Vec&b) const {return {e[0]&b.e[0],e[1]&b.e[1],e[2]&b.e[2],e[3]&b.e[3]};}
 static Vec bit(int j){ Vec v{};v.e[j/64]=U(1)<<(j%64);return v;}
};
struct Span {
 Vec v[256]{};
 int add(Vec x){
    for(int p=x.top();p>=0;p=x.top()){
       if(!v[p].e[p/64]){v[p]=x;return p;}
       x=x^v[p];
    }
    return -1;
 }
};
// Test whether the projected multiplication by a fixed u has a kernel, after
// removing the two tautological null vectors 1,u.
static inline bool dependent(const I* col,int n,int omit){
#if defined(__AVX512F__)
 alignas(64) U a[128],b[128];
 int cnt=0;
 for(int k=1;k<n;k++) if(k!=omit){a[cnt]=col[k];b[cnt]=col[k]>>64;cnt++;}
 for(int j=cnt;j%8;j++)a[j]=b[j]=0;
 for(int base=0;base<cnt;base+=8){
    const int stop=std::min(base+8,cnt);
    for(int k=base;k<stop;k++){
       U x=a[k],y=b[k]; if(!(x|y))return true;
       U m=x?(x&-x):(y&-y);
       for(int j=k+1;j<stop;j++) if(m&(x?a[j]:b[j])){a[j]^=x;b[j]^=y;}
    }
    for(int j=stop;j<cnt;j+=8){
       auto x=_mm512_load_si512(a+j), y=_mm512_load_si512(b+j);
       for(int t=base;t<stop;t++){
          U z=a[t]?a[t]:b[t];
          auto p=_mm512_test_epi64_mask(a[t]?x:y,_mm512_set1_epi64(z&-z));
          x=_mm512_mask_xor_epi64(x,p,x,_mm512_set1_epi64(a[t]));
          y=_mm512_mask_xor_epi64(y,p,y,_mm512_set1_epi64(b[t]));
       }
       _mm512_store_si512(a+j,x);_mm512_store_si512(b+j,y);
    }
 }
 return false;
#else
 I r[128]{};
 for(int j=1;j<n;j++)if(j!=omit){
    I a=col[j];
    while(a){int p=lo(a); if(!r[p]){r[p]=a;break;}a^=r[p];}
    if(!a)return true;
 }
 return false;
#endif
}
// Build the quotient map once. A Gray walk changes a single input wire.
// A solution must vanish in H/(C+T) and stay nonzero in H/C.
EX int grow(int H,int d,int n,int budget,U seed,const Vec *data,U *ans){
 if(H>256||d<3||d>119||n<1)return -1;
 Span sp;
 for(int i=0;i<d;i++)if(sp.add(data[i])<0)return -2;
 int g=0;
 for(int i=d;i<d+n;i++)g+=(sp.add(data[i])>=0);
 int codim=H-d-g;
 if(g<=0||codim>127)return -3;
 I basis[256]{};int free=0;
 for(int j=0;j<H;j++){
   Vec x=sp.v[j];
   if(x.top()<0)basis[j]=I(1)<<free++;
   else{
     x=x^Vec::bit(j);
     for(int k=x.top();k>=0;k=x.top()){basis[j]^=basis[k];x=x^Vec::bit(k);}
   }
 }
 I lut[32][256];
 for(int j=0;j<(H+7)/8;j++){
    lut[j][0]=0;
    for(unsigned a=1;a<256;a++)lut[j][a]=lut[j][a&(a-1)]^basis[8*j+std::countr_zero(a)];
 }
 auto image=[&](Vec x){
    I y=0;
    for(int k=0;k<(H+7)/8;k++)y^=lut[k][(x.e[k/8]>>((k%8)*8))&255];
    return y;
 };
 Random rng{seed};
 int ord[128];
 std::iota(ord,ord+d-1,1);
 for(int j=d-2;j;j--)std::swap(ord[j],ord[rng.next()%(j+1)]);
 I u=(((I(rng.next())<<64)|rng.next())&((I(1)<<d)-1))&~I(1);
 if(!u)u=2;
 auto value=[&](I x){Vec a{};while(x){a=a^data[lo(x)];x&=x-1;}return a;};
 Vec uv=value(u);
 alignas(64) I col[128]{},flip[26][128];
 int have=0;
 for(int j=1;j<d;j++)col[j]=image(uv&data[j]);
 for(int tr=0;tr<budget;tr++){
    if(tr){
      int a=std::countr_zero(unsigned(tr));
      if(a>=d-1||a>=26)return 0;
      int k=ord[a];u^=I(1)<<k;
      if(a>=have){
        for(int j=1;j<d;j++)flip[a][j]=image(data[k]&data[j]);
        have=a+1;
      }
      for(int j=1;j<d;j++)col[j]^=flip[a][j];
    }
    if(!u)continue;
    int omit=lo(u);
    if(codim>=d-2&&!dependent(col,d,omit))continue;
    I t[128]{},w[128]{};
    for(int j=1;j<d;j++)if(j!=omit){
      I a=col[j],b=I(1)<<j;
      while(a){int p=lo(a);if(!t[p]){t[p]=a;w[p]=b;break;}a^=t[p];b^=w[p];}
      if(!a){
        Span s;
        for(int k=0;k<d;k++)s.add(data[k]);
        if(s.add(value(u)&value(b))>=0){
          ans[0]=u;ans[1]=u>>64;ans[2]=b;ans[3]=b>>64;
          return tr+1;
        }
      }
    }
 }
 return 0;
}
// Exchange packed two-column blocks to maximize dependence of the suffix.
// The nullspace representation turns suffix rank minimization into a small
// matroid problem on the dropped pairs. Each trial greedily removes pivots.
EX int arrange(int N,int k,int r,int trials,U seed,const Vec* cols,int* out){
 if(N>200||r>256||k>N)return -1;
 Random rng{seed};
 int best=9999;
 for(int iter=0;iter<trials;iter++){
   int ord[200];std::iota(ord,ord+N,0);
   for(int i=N-1;i;i--)std::swap(ord[i],ord[rng.next()%(i+1)]);
   Vec q[400];std::copy(cols,cols+2*N,q);
   int rank=0;
   for(int i=0;i<k;i++){
      int pick=i,score=3;
      for(int j=i;j<N;j++){
        Vec a=q[2*ord[j]],b=q[2*ord[j]+1];
        int delta=(a.top()>=0)+(b.top()>=0)-((a^b).top()<0&&a.top()>=0);
        if(delta<score){pick=j;score=delta;if(!score)break;}
      }
      std::swap(ord[pick],ord[i]); rank+=score;
      if(rank>=best)break;
      for(int side=0;side<2;side++){
         Vec a=q[2*ord[i]+side];int p=a.top();if(p<0)continue;
         for(int j=0;j<2*N;j++)if((q[j].e[p/64]>>(p%64))&1)q[j]=q[j]^a;
      }
   }
   if(rank<best){best=rank;std::copy(ord,ord+N,out);}
 }
 return best;
}
// Conditional phase after a measurement: express the removed vector in
// degree <= 2 in the remaining live columns. -1 denotes no solution.
EX int repair(int H,int d,const Vec *data,U *out){
 Span sp;Vec witness[256]{};
 int m=0;
 auto add=[&](Vec x,int i,int j){
   Vec tag=Vec::bit(m);
   for(int p=x.top();p>=0;p=x.top()){
      if(sp.v[p].top()<0){
        sp.v[p]=x;witness[p]=tag;out[m++]=i*256+j;return;
      }
      x=x^sp.v[p];tag=tag^witness[p];
   }
 };
 for(int i=0;i<d&&m<H;i++)add(data[i],0,i);
 for(int i=1;i<d&&m<H;i++)for(int j=1;j<i&&m<H;j++)add(data[i]&data[j],i,j);
 Vec y=data[d],tag{};
 for(int p=y.top();p>=0;p=y.top()){
   if(sp.v[p].top()<0)return -1;
   tag=tag^witness[p];y=y^sp.v[p];
 }
 int count=0;
 for(int j=0;j<m;j++)if((tag.e[j/64]>>(j%64))&1)out[count++]=out[j];
 return count;
}
struct Plane{unsigned fan,y,z;};

static unsigned dot(unsigned a,unsigned b){return std::popcount(a&b)&1;}
struct Pattern{unsigned u,v;int id;};
static int seek(std::vector<Pattern> const& p,int bits,int left,int limit,int need,std::vector<Pattern>&best){
    int n=1<<bits;
    std::vector<int> a(n),ids(n-1);
    std::iota(ids.begin(),ids.end(),1);
    for(auto x:p){a[x.u]++;a[x.v]++;a[x.u^x.v]++;}
    for(int k=1;k<n;k*=2)for(int j=0;j<n;j+=k+k)for(int i=j;i<j+k;i++){
       int x=a[i],y=a[i+k];a[i]=x+y;a[i+k]=x-y;
    }
    int w=left==1?1:(left==2?10:20);
    w=std::min(w,n-1);
    auto cmp=[&](int i,int j){return a[i]!=a[j]?a[i]>a[j]:i<j;};
    std::partial_sort(ids.begin(),ids.begin()+w,ids.end(),cmp);
    for(int i=0;i<w;i++){
       unsigned mask=ids[i];
       if(a[mask]+int(p.size())<4*std::max(need,int(best.size())+1))break;
       unsigned b=mask&-mask;
       auto squeeze=[&](unsigned x){return (x&(b-1))|((x>>1)&~(b-1));};
       std::vector<Pattern> q;
       for(auto x:p)if(!dot(x.u,mask)&&!dot(x.v,mask))q.push_back({squeeze(x.u),squeeze(x.v),x.id});
       if(left==1){if(q.size()>best.size())best=q;}
       else seek(q,bits-1,left-1,limit,need,best);
       if(int(best.size())>=limit)return best.size();
    }
    return best.size();
}
// Enumerate all simple planes in the 7/8/9 low-coordinate space. Score
// candidate further annihilator checks by exact Walsh counts over a slice.
EX int cover(int m,int L,int d,int target,int tries,U seed,const unsigned *constraints,unsigned *out){
 if(m>31||L>9||target>d||d>=32||target<1)return -1;
 int start=std::min(target,(m-3)/2);
 int need=(m*L-target+1)/2;
 int M=1<<L;
 Random rng{seed};
 std::vector<unsigned> c(size_t(d)*M);
 for(int it=0;it<tries;it++){
   unsigned masks[32]{};
   for(int j=0;j<d;j++)masks[j]=1u<<j;
   for(int k=0;k<d*7;k++){int i=rng.next()%d,j=rng.next()%d;if(i!=j)masks[i]^=masks[j];}
   for(int j=0;j<d;j++){
     unsigned a[10]{};
     for(unsigned v=masks[j];v;v&=v-1)for(int l=0;l<L;l++)a[l]^=constraints[std::countr_zero(v)*L+l];
     for(unsigned v=1;v<unsigned(M);v++)c[j*M+v]=c[j*M+(v&(v-1))]^a[std::countr_zero(v)];
   }
   std::vector<Plane> pool;
   for(int y=1;y<M;y++)for(int z=y+1;z<M;z++)if((y^z)>z){
     unsigned piv[32]{};
     for(int j=0;j<start;j++)for(int t:{y,z}){
       unsigned x=c[j*M+t];
       while(x){int k=std::countr_zero(x);if(!piv[k]){piv[k]=x;break;}x^=piv[k];}
     }
     unsigned gen[16];int n=0;
     for(int k=0;k<m&&n<12;k++)if(!piv[k]){
        unsigned x=1u<<k;
        for(int j=k-1;j>=0;j--)if(dot(piv[j],x))x|=1u<<j;
        gen[n++]=x;
     }
     unsigned a=0;
     for(int j=1;j<(1<<n);j++){a^=gen[std::countr_zero(unsigned(j))];pool.push_back({a,unsigned(y),unsigned(z)});}
   }
   // Track a complementary coordinate list. The pool already obeys all previous checks.
   std::vector<int> free(d-start);std::iota(free.begin(),free.end(),start);
   for(int t=start;t<target;t++){
     int b=std::min(16,int(free.size())),n=1<<b;
     if(L==7&&target==18&&target-t==3&&int(free.size())<=15){
        std::vector<Pattern> pat,best;
        for(int j=0;j<int(pool.size());j++){
           auto p=pool[j];
           unsigned y=0,z=0;
           for(int i=0;i<b;i++){y|=dot(c[free[i]*M+p.y],p.fan)<<i;z|=dot(c[free[i]*M+p.z],p.fan)<<i;}
           pat.push_back({y,z,j});
        }
        seek(pat,b,3,need+9,need,best);
        std::vector<Plane> next;
        for(auto x:best)next.push_back(pool[x.id]);
        pool.swap(next); break;
     }
     std::vector<int> a(n);
     std::vector<unsigned> words;words.reserve(pool.size());
     for(auto p:pool){
       unsigned y=0,z=0;
       for(int i=0;i<b;i++){y|=dot(c[free[i]*M+p.y],p.fan)<<i;z|=dot(c[free[i]*M+p.z],p.fan)<<i;}
       a[y]++;a[z]++;a[y^z]++;words.push_back(y|(z<<16));
     }
     for(int k=1;k<n;k*=2)for(int j=0;j<n;j+=k+k)for(int i=j;i<j+k;i++){
        int x=a[i],y=a[i+k];a[i]=x+y;a[i+k]=x-y;
     }
     unsigned mask=std::max_element(a.begin()+1,a.end())-a.begin();
     int alive=0;
     for(size_t j=0;j<pool.size();j++)if(!dot(mask,words[j])&&!dot(mask,words[j]>>16))pool[alive++]=pool[j];
     pool.resize(alive);
     if(alive<need)break;
     free.erase(free.begin()+std::countr_zero(mask));
   }
   if(int(pool.size())>=need){
      if(L==7&&target==18){
         Span chk;int rank=0;
         for(auto v:pool)for(unsigned a:{v.y,v.z}){
           Vec z{};for(unsigned y=a;y;y&=y-1)for(unsigned u=v.fan;u;u&=u-1)z=z^Vec::bit(m*std::countr_zero(y)+std::countr_zero(u));
           rank+=(chk.add(z)>=0);
         }
         if(rank!=m*L-target)continue;
      }
      int n=std::min<int>(pool.size(),4096);
      for(int j=0;j<n;j++){out[3*j]=pool[j].fan;out[3*j+1]=pool[j].y;out[3*j+2]=pool[j].z;}
      return n;
   }
 }
 return 0;
}
