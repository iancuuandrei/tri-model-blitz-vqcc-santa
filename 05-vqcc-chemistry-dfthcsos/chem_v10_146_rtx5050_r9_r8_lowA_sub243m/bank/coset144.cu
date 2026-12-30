// SPDX-License-Identifier: Apache-2.0
// Batch the coset93 list search. Each four-row check has three shortlisted
// indices and a fourth index uniquely implied by their XOR.
extern "C" __global__ void values(const float *f, const int *codes, const int *base, float *out,int options){
 int row=blockIdx.y;int i=blockDim.x*blockIdx.x+threadIdx.x;
 f+=((row/16/options)*16+(row%16))*320;
 int x=codes[i]^base[row/16];
 out[row*65536+i]=f[x&63]+f[64+((x>>6)&63)]+f[128+((x>>12)&63)]+f[192+((x>>18)&63)]+f[256+((x>>24)&63)];
}
extern "C" __global__ void bestquad(const float *values, const long long *indices, int K, int *out,float *cost){
 int id=blockIdx.x,group=id%3,t=threadIdx.x;
 int b=(id/3)*16+group*2;
 int row[4]={b,b+1,b+8,b+9};
 float best=1.e30f;int answer[4]={};int total=K*K*K;
 for(int k=t;k<4*total;k+=256){
    int d=k/total,a=(d+1)&3,c=(d+2)&3,g=(d+3)&3;
    int x=indices[row[a]*K+(k/K/K)%K],y=indices[row[c]*K+(k/K)%K],z=indices[row[g]*K+k%K];
    int w=x^y^z;
    float v=values[row[a]*65536+x]+values[row[c]*65536+y]+values[row[g]*65536+z]+values[row[d]*65536+w];
    if(v<best){best=v;answer[a]=x;answer[c]=y;answer[g]=z;answer[d]=w;}
 }
 __shared__ float p[256];__shared__ int who[256];
 p[t]=best;who[t]=t;__syncthreads();
 for(int s=128;s>0;s/=2){if(t<s && p[t+s]<p[t]){p[t]=p[t+s];who[t]=who[t+s];}__syncthreads();}
 if(t==who[0]){cost[id]=best;for(int j=0;j<4;j++)out[row[j]]=answer[j];}
}
