// SPDX-License-Identifier: Apache-2.0
// Score an arbitrary index quartet via four-way min-plus XOR using sorted shortlists.
extern "C" __global__ void scorequad(const int* top,const float* price,const int* ids,float* out,int K,int n,int offset) {
 int j=threadIdx.x, row=blockDim.x*blockIdx.x+j;
 if(row>=n)return;
 int c[4],d[4];
 for(int i=0;i<4;i++)c[i]=ids[4*row+i]-offset;
 float base=0;for(int i=0;i<4;i++)base+=price[c[i]*65536+top[c[i]*K]];
 float best=1.e30f;
 for(int k=0;k<4;k++){
   int a=c[k],b=c[(k+1)%4],y=c[(k+2)%4],z=c[(k+3)%4];
   for(int u=0;u<K;u++){
    int x0=top[a*K+u];float v0=price[a*65536+x0];
    if(v0>=best)break;
    for(int v=0;v<K;v++){
      int x1=top[b*K+v];float v1=v0+price[b*65536+x1];
      if(v1>=best)break;
      for(int w=0;w<K;w++){
        int x2=top[y*K+w];float v2=v1+price[y*65536+x2];
        if(v2>=best)break;
        best=fminf(best,v2+price[z*65536+(x0^x1^x2)]);
      }
    }
   }
 }
 out[row]=fmaxf(best-base,0.f);
}

