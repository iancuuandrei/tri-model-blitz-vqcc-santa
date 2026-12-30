// SPDX-License-Identifier: Apache-2.0
// Hold 3 quartet members in their positions and price every legal replacement
// for the fourth. All deltas in a bank have the same 14-bit syndrome.
extern "C" __global__ void replace(const int* ids,const int* src,const int* top,const float* vals,const float* data,float* out,int K){
  int i=blockIdx.x;
  int a=ids[3*i],b=ids[3*i+1],c=ids[3*i+2];
  int lane=threadIdx.x;
  __shared__ float m[128];
  __shared__ float cost[320];
  for(int j=lane;j<320;j+=128)cost[j]=data[src[i]*320+j];
  __syncthreads();
  float best=1.e30f;
  for(int k=lane;k<K*K*K;k+=128){
    int x=a*K+k%K,y=b*K+k/K%K,z=c*K+k/(K*K);
    float v=vals[x]+vals[y]+vals[z];
    if(v>=best)continue;
    int mask=top[x]^top[y]^top[z];
    #pragma unroll
    for(int j=0;j<5;j++)v+=cost[64*j+((mask>>(6*j))&63)];
    best=fminf(v,best);
  }
  m[lane]=best;
  for(int k=64;k;k/=2){
    __syncthreads();
    if(lane<k)m[lane]=fminf(m[lane],m[lane+k]);
  }
  if(!lane)out[i]=m[0];
}

