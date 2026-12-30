// Modified #130: support both 4096 and 65536 element cosets.
// SPDX-License-Identifier: Apache-2.0
// Canonical-angle pricing. The low six bits identify signed words bijectively.
extern "C" __global__ void pairprice(const float *L,const float *R,float *cost,int *root){
 int a=blockIdx.x*blockDim.x+threadIdx.x, row=a>>6, d=a&63;
 if(row>=gridDim.y*0+gridDim.x*blockDim.x/64)return;
 float v=1.e30f;int x=0;
 for(int k=0;k<64;k++){float y=L[row*64+k]+R[row*64+(d^k)];if(y<v){v=y;x=k;}}
 cost[a]=v;root[a]=x;
}
extern "C" __global__ void trellis(const float* in,const float* price,const int* look,float* out,unsigned char* word,int span,int layer){
 int row=blockIdx.y,i=blockIdx.x*blockDim.x+threadIdx.x;

 __shared__ float c[64];__shared__ int z[64];
 if(threadIdx.x<64){c[threadIdx.x]=price[(5*row+layer)*64+threadIdx.x];z[threadIdx.x]=look[64*layer+threadIdx.x];}
 __syncthreads(); if(i>=span)return;
 float v=1.e30f;int r=0;
 in+=row*span;
 #pragma unroll 4
 for(int k=0;k<64;k++){
  float t=c[k]+in[i^z[k]];
  if(t<v){v=t;r=k;}
 }
 out[row*span+i]=v;
 if(word)word[row*span+i]=r;
}
extern "C" __global__ void minxor(const float* a,const float* b,float* out,int S){
 int i=blockDim.x*blockIdx.x+threadIdx.x,n=blockIdx.y;
 if(i>=S)return;
 a+=n*S;b+=n*S;
 float v=1.e30f;
 #pragma unroll 8
 for(int j=0;j<S;j++)v=fminf(v,a[j]+b[j^i]);
 out[n*S+i]=v;
}
extern "C" __global__ void coset(const float* p,const int* code,const int* x,float* out,int span){
 int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y;
 int y=code[i]^x[j];
 float v=0;
 for(int k=0;k<5;k++)v+=p[(j*5+k)*64+((y>>(6*k))&63)];
 out[j*span+i]=v;
}
// Force three parity quads. Vary three of the four rows over their cheapest
// alternatives and impose the remaining row algebraically, trying all pivots.
extern "C" __global__ void triples(const int *ix,const float *cost,const int* ids,float *v,int *pick,int K,int span){
 int g=blockIdx.y,x=threadIdx.x+blockIdx.x*blockDim.x;
 if(x>=K*K*K)return;
 int c[4],d[4];
 for(int j=0;j<4;j++)c[j]=ids[g*4+j];
 int jj=x%K,kk=x/K%K,ll=x/(K*K);
 float best=1.e30f;int win=-1;
 for(int k=0;k<4;k++){
   d[k]=ix[K*c[k]+jj];d[(k+1)%4]=ix[K*c[(k+1)%4]+kk];d[(k+2)%4]=ix[K*c[(k+2)%4]+ll];
   d[(k+3)%4]=d[k]^d[(k+1)%4]^d[(k+2)%4];
   float price=0;
   for(int j=0;j<4;j++)price+=cost[c[j]*span+d[j]];
   if(price<best){best=price;win=k;}
 }
 v[g*K*K*K+x]=best;pick[g*K*K*K+x]=win;
}

