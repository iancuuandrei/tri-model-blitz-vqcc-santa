// SPDX-License-Identifier: Apache-2.0
// Random subspace of the exact tensor annihilator. Enumerate plane kernels,
// then pack independent pairs. Four 64-bit limbs cover all supported shapes.
#include <cstdint>
#include <bit>
#include <algorithm>
#include <vector>
#include <array>
using U=uint64_t;
struct Rand {
 U s;
 U next(){s^=s<<13;s^=s>>7;s^=s<<17;return s;}
};
struct Pair { U fan; unsigned y,z; };
struct Bits {
 U w[4]{};
 int top()const{for(int j=3;j>=0;--j)if(w[j]) return 64*j+63-std::countl_zero(w[j]);return -1;}
 void add(U fan,int idx){w[idx/64]^=fan<<(idx%64);if(idx%64&&idx/64<3)w[idx/64+1]^=fan>>(64-idx%64);}
};
struct Basis {
 Bits b[256]{};
 int push(U f,unsigned y,int m) {
  Bits v;
  while(y){v.add(f,m*std::countr_zero(y));y&=y-1;}
  while(true){
   int p=v.top();if(p<0)return -1;
   if(!b[p].w[p/64]){b[p]=v;return p;}
   for(int j=0;j<=p/64;++j)v.w[j]^=b[p].w[j];
  }
 }
};
static void insert(U *p,U x){
 while(x){int i=std::countr_zero(x); if(!p[i]){p[i]=x;return;}x^=p[i];}
}
static U sample(U*p,int m,Rand&g){
 U v=g.next()&((U(1)<<m)-1);
 for(int i=m-1;i>=0;--i)if(p[i]&&(std::popcount(p[i]&v)&1))v^=U(1)<<i;
 return v;
}
extern "C" __declspec(dllexport) int plane(int m,int d,int t,int w,const U*phi,U seed,int rep,int nt,U*fs,unsigned*ys,unsigned*zs,int*cnt){
 if(t<=0||t>d||t>23||7*m>256||2*t>m+3)return 0;
 Rand g{seed|1}; int want=(7*m-t)/2;
 for(int tr=0;tr<3;tr++){
  U q[24][128]{};
  for(int i=0;i<t;i++){
   for(int k=i;k<d;k++)if(i==k||g.next()&1)
    for(int l=0;l<7;l++)q[i][1<<l]^=phi[k*7+l];
   for(int z=1;z<128;z++)if(z&(z-1))q[i][z]=q[i][z&(z-1)]^q[i][z&-z];
  }
  std::vector<Pair> cand;
  for(unsigned y=1;y<128;y++) for(unsigned z=y+1;z<128;z++)if((y^z)>z){
   U b[40]{};
   for(int i=0;i<t;i++){insert(b,q[i][y]);insert(b,q[i][z]);}
   U f=sample(b,m,g);if(!f)f=sample(b,m,g);
   if(f)cand.push_back({f,y,z});
  }
  for(int it=0;it<10;it++){
   Basis bs;int n=0;
   for(int i=int(cand.size())-1;i>=0;--i){
    std::swap(cand[i],cand[g.next()%(i+1)]);
    auto [f,y,z]=cand[i];
    int p=bs.push(f,y,m);if(p<0)continue;
    if(bs.push(f,z,m)<0){bs.b[p]=Bits{};continue;}
    fs[n]=f;ys[n]=y;zs[n]=z;
    if(++n==want){*cnt=n;return 1;}
   }
  }
 }
 return 0;
}
