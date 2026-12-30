// SPDX-License-Identifier: Apache-2.0
// Exact GF(2) elimination for one point of the joint three-point problem.
// Each bank contributes one row per projected output. The swap bit is shared
// by the two partners. All accumulators are local to this invocation.
#include <cstdint>
#include <bit>
#include <vector>
#include <algorithm>
using U=uint64_t;
using I=uint32_t;
extern "C" __declspec(dllexport) int solve_point(
 int H,int r,int n,int c,int swaps,const I*bank,const I*ref,const I*groups,
 const I*fan,const uint8_t*F,const uint8_t*G,U seed,uint8_t*answer,int*rank) {
 int stride=2*n+r, d=swaps+c*stride, L=(d+64)/64;
 std::vector<U> piv(size_t(d)*L), row(L), out(L);
 std::vector<int> active;
 auto flip=[](U*p,int pos){p[(pos+1)/64]^=U(1)<<((pos+1)%64);};
 int done=0;
 for(;done<r;done++){
  int checkpoint=active.size();bool ok=true;
  for(int h=0;h<H;h++){
   std::fill(row.begin(),row.end(),0);
   int pos=swaps+stride*groups[h];
   row[0]=(bank[h]^ref[h])>>done&1;
   if(h<64&&(h%32)<swaps&&((bank[h]^bank[h^32])>>done&1))flip(row.data(),h%32);
   flip(row.data(),pos+2*n+done);
   for(int i=0;i<n;++i)if((fan[i]>>done)&1){
    if(F[h*n+i])flip(row.data(),pos+2*i);
    if(G[h*n+i])flip(row.data(),pos+2*i+1);
   }
   for(int j=L-1;j>=0;){
    if(!row[j]){--j;continue;}
    int p=64*j+62-std::countl_zero(row[j]);
    if(p<0){ok=false;break;}
    U*dst=&piv[size_t(p)*L];
    if(!dst[j]){
     std::copy_n(row.data(),j+1,dst);
     active.push_back(p);break;
    }
    for(int k=0;k<=j;k++)row[k]^=dst[k];
   }
   if(!ok)break;
  }
  if(!ok){
   while((int)active.size()>checkpoint){
    std::fill_n(&piv[size_t(active.back())*L],L,0);active.pop_back();
   }
   break;
  }
 }
 out[0]=1;
 for(int i=0;i<d;i++){
  const U*q=&piv[size_t(i)*L];int w=(i+1)/64;
  int b=0;
  if(q[w]){
   U a=0;
   for(int j=0;j<=w;j++)a^=q[j]&out[j];
   b=std::popcount(a)&1;
  }else if(i<swaps){seed^=seed<<13;seed^=seed>>7;seed^=seed<<17;b=seed&1;}
  if(b)flip(out.data(),i);
  answer[i]=b;
 }
 *rank=int(active.size());
 return done;
}
