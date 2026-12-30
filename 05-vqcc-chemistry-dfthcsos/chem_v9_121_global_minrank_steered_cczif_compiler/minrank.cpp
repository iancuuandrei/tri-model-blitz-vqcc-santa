// SPDX-License-Identifier: Apache-2.0
// Packed GF(2) rank and synthesis of arbitrary binary planes with forbidden low spills.
#include <cstdint>
#include <bit>
#include <vector>
#include <algorithm>
#include <random>
#include <array>
using U=uint32_t;using W=uint64_t;
#define API extern "C" __declspec(dllexport)
template<class T> int put(T *b,T x) {
 while(x){int i=std::countr_zero(x); if(!b[i]){b[i]=x;return i;}x^=b[i];}
 return -1;
}
struct Mat {
 W b[512][8]{};
 int add(W *x,int limbs) {
  for(int j=limbs-1;j>=0;--j)while(x[j]){
   int p=64*j+63-std::countl_zero(x[j]);
   if(!b[p][j]){std::copy_n(x,j+1,b[p]); return p;}
   for(int k=0;k<=j;k++)x[k]^=b[p][k];
  }return -1;
 }
 int atom(U s,U v,int r,int n) {
  W x[8]{};
  while(v){int p=std::countr_zero(v)*r;v&=v-1;x[p/64]^=W(s)<<(p%64);if(p%64+r>64)x[p/64+1]^=s>>(64-p%64);}
  return add(x,n);
 }
};
API int rankrows(int h,int l,int m,const U* plane){
 Mat b;int d=0;
 for(int i=1;i<h;i++){
  W x[8]{};
  for(int j=0;j<l;j++){
   int p=j*m;U s=plane[i*l+j];
   x[p/64]^=W(s)<<(p%64);
   if(p%64+m>64)x[p/64+1]^=s>>(64-p%64);
  }
  d+=b.add(x,(l*m+63)/64)>=0;
 }
 return d;
}
// Randomized extraction from the complete kernels of candidate planes.
// Planes are given in physical scheduling order, including any closure checks.
API int cover(int r,int l,int d,const U* phi,int n,const U* pairs,W seed,U* out){
 if(l*r>512||r>31||d>=l*r)return 0;
 int limbs=(l*r+63)/64;
 std::mt19937_64 rnd(seed);
 for(int restart=0;restart<24;restart++){
  Mat B;int used=0;
  for(int i=0;i<n;++i){
   const U a=pairs[3*i],b=pairs[3*i+1];int limit=pairs[3*i+2];
   if(used>=limit)continue;
   U sys[32]{};
   for(int j=0;j<d;j++)for(U v:{a,b}){
    U row=0;
    while(v){row^=phi[j*l+std::countr_zero(v)];v&=v-1;}
    put(sys,row);
   }
   for(int attempt=0;attempt<8;attempt++){
    U s=rnd()&((U(1)<<r)-1);
    for(int k=r-1;k>=0;k--)if(std::popcount(s&sys[k])&1)s^=1u<<k;
    if(!s)continue;
    int p=B.atom(s,a,r,limbs);if(p<0)continue;
    if(B.atom(s,b,r,limbs)<0){std::fill_n(B.b[p],limbs,0);continue;}
    out[used*3]=s;out[used*3+1]=a;out[used*3+2]=b;
    if(2*(++used)==l*r-d)return used;
    break;
   }
  }
 }
 return 0;
}
// Joint minimum residual rank. Project every desired column through a
// common library of already active mixed products. Keep witnesses for
// all combinations, including dependent columns of the residual.
API int quotient(int rows,int n,int r,const W* input,W* code){
 int limbs=(rows+63)/64, k=(n+r+63)/64;
 std::vector<W> piv(rows*(limbs+k)),x(limbs+k);int cost=0;
 for(int i=0;i<n+r;i++){
  std::copy_n(input+i*limbs,limbs,x.begin());std::fill(x.begin()+limbs,x.end(),0);
  x[limbs+i/64]=W(1)<<(i%64);
  bool newp=false;
  for(int j=limbs-1;j>=0&&!newp;j--)while(x[j]){
   auto p=(64*j+63-std::countl_zero(x[j]))*(limbs+k);
   if(!piv[p+j]){
    std::copy(x.begin(),x.end(),piv.begin()+p);newp=true;break;
   }
   for(int a=0;a<limbs+k;++a)x[a]^=piv[p+a];
  }
  if(i>=n){
   cost+=newp;
   if(newp){std::fill(x.begin()+limbs,x.end(),0);x[limbs+i/64]=W(1)<<(i%64);}
   std::copy_n(x.begin()+limbs,k,code+(i-n)*k);
  }
 }
 return cost;
}

// Reuse all products jointly. Every accepted vector u belongs to the left
// nullspace of the final multi-output residual after class-wise correction.
// The unknowns are the two steering coefficients of EVERY live write.
// One system per disjoint class. All classes must accept the same u.
API int minrank(int h,int r,int n,int c,int probes,const U* labels,
 const W* fans,const unsigned char* fg,const W* target,const W* choices,
 unsigned char* result,W* accepted){
 const int d=2*n, len=(d+64)/64;
 std::vector<W> piv(c*d*len),row(len),out(len);
 std::vector<int> active;
 W independent[64]{};int got=0;
 std::vector<int> ref(c,-1);
 for(int i=0;i<h;i++)ref[labels[i]]=i;
 for(int k=0;k<probes&&got<r;k++){
  W u=choices[k];int j=put(independent,u);
  if(j<0)continue;
  auto checkpoint=active.size();bool ok=true;
  for(int i=0;i<h&&ok;i++){
   int block=labels[i],b=ref[block];if(i==b)continue;
   std::fill(row.begin(),row.end(),0);
   row[0]=std::popcount(u&(target[i]^target[b]))&1;
   for(int a=0;a<n;a++)if(std::popcount(u&fans[a])&1)for(int z=2*a;z<2*a+2;z++){
    if(fg[i*d+z]!=fg[b*d+z])row[(z+1)/64]^=W(1)<<((z+1)%64);
   }
   for(int l=len-1;l>=0;){
    if(!row[l]){--l;continue;}
    int p=l*64+62-std::countl_zero(row[l]);
    if(p<0){ok=false;break;}
    int idx=block*d+p;W *v=&piv[idx*len];
    if(!v[l]){std::copy_n(row.data(),l+1,v);active.push_back(idx);break;}
    for(int q=0;q<=l;q++)row[q]^=v[q];
   }
  }
  if(ok){accepted[got++]=u;continue;}
  independent[j]=0;
  while(active.size()>checkpoint){std::fill_n(&piv[active.back()*len],len,0);active.pop_back();}
 }
 for(int j=0;j<c;j++){
  std::fill(out.begin(),out.end(),0);out[0]=1;
  for(int i=0;i<d;i++){
   W v=0;int top=(i+1)/64;
   auto f=&piv[(j*d+i)*len];for(int l=0;l<=top;l++)v^=f[l]&out[l];
   if(std::popcount(v)&1){out[top]^=W(1)<<((i+1)%64);result[j*d+i]=1;}
  }
 }
 return got;
}
