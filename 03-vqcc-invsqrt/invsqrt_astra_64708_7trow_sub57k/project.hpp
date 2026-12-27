// SPDX-License-Identifier: Apache-2.0
// Compile small classifiers on up to 255 examples by exact Gaussian
// elimination over GF(2). The first 32 columns of a solution are affine.
#include <cstdint>
#include <random>
#include <array>
#include <utility>
namespace proj {
using u=uint32_t;
using w=uint64_t;
struct Col {
  w a[4]{};
  Col operator &(const Col& b)const{
    Col p;for(int j=0;j<4;++j)p.a[j]=a[j]&b.a[j];return p;
  }
  void add(const Col &b){for(int j=0;j<4;++j)a[j]^=b.a[j];}
  int low()const{for(int j=0;j<4;++j)if(a[j])return 64*j+__builtin_ctzll(a[j]);return -1;}
};
struct Row { Col data; w vals[8]{}; };
static int rank(u *m,int n){
  u basis[32]{};int r=0;
  for(int i=0;i<n;++i){
    u a=m[i];while(a){int j=__builtin_ctz(a);if(!basis[j]){++r;basis[j]=a;break;}a^=basis[j];}
  }
  return r/2;
}
}
EXPORT int project_fit(const uint32_t* rows, int n, int count,int h,int tries,uint32_t* out){
  using namespace proj;
  if(n>30||count>255||n<2)return -1;
  int N=n+h;
  Col ones{},x[32]{},goal{};
  std::mt19937 gen(95129);
  for(int i=0;i<count;++i){
    w b=w(1)<<(i&63);int j=i>>6;
    ones.a[j]|=b;
    if(rows[i]>>31)goal.a[j]|=b;
    for(int k=0;k<n;++k)if(rows[i]>>k&1)x[k].a[j]|=b;
  }
  int best=99,eff=999;
  for(int it=0;it<tries;++it){
    u axes[2]{};
    if(h){
      Col a[2]{};
      for(int k=0;k<2;k++){
        u mask=gen()&((1u<<n)-1);axes[k]=mask;
        while(mask){a[k].add(x[__builtin_ctz(mask)]);mask&=mask-1;}
      }
      if(!axes[0]||!axes[1]||axes[0]==axes[1])continue;
      x[n]=a[0]&a[1];
    }
    int order[32];
    for(int j=0;j<N;++j){int k=gen()%(j+1);if(k!=j)order[j]=order[k];order[k]=j;}
    Row base[256];bool ok[256]{};
    auto reduce=[&](Row& t){
      int j;
      while((j=t.data.low())>=0&&ok[j]){
        auto &s=base[j];t.data.add(s.data);
        for(int p=0;p<8;++p)t.vals[p]^=s.vals[p];
      }
      return j;
    };
    auto put=[&](Col col,int index){
      Row r{};r.data=col;r.vals[index>>6]=w(1)<<(index&63);
      int k=reduce(r);if(k>=0){ok[k]=true;base[k]=r;}
    };
    put(ones,0);
    for(int j=0;j<N;++j)put(x[j],1+j);
    for(int j=0;j<N;++j)for(int i=j+1;i<N;++i){
      int a=order[i],b=order[j];
      if(a<b)std::swap(a,b);
      put(x[a]&x[b],32+a*(a-1)/2+b);
    }
    Row r{};r.data=goal;if(reduce(r)>=0)continue;
    u mat[32]{};
    int wt=0;
    for(int a=1;a<N;++a)for(int b=0;b<a;++b){
      int k=32+a*(a-1)/2+b;
      if(r.vals[k>>6]>>(k&63)&1){mat[a]|=1u<<b;mat[b]|=1u<<a;++wt;}
    }
    int score=rank(mat,N);
    if(score<best||(score==best&&wt<eff)){
      best=score;eff=wt;
      out[0]=axes[0];out[1]=axes[1];out[2]=(u)r.vals[0];
      for(int j=0;j<N;++j)out[j+3]=mat[j];
      if(best<=7)break;
    }
  }
  return best;
}
