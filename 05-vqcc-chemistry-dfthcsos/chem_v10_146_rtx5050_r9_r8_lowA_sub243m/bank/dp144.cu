// SPDX-License-Identifier: Apache-2.0
// One block per row for arbitrary five-word syndrome maps. FP64 throughout.
extern "C" __global__ void dp5(const double* cost, const int* lut, double* prices, int* words, const int S){
 extern __shared__ double sm[];
 const int row=blockIdx.x, t=threadIdx.x;
 double *p=sm,*q=sm+S;
 for(int k=t;k<S;k+=blockDim.x)p[k]=k?1.e100:0.;
 __syncthreads();
 for(int j=0;j<5;j++){
    const double *c=cost+(row*5+j)*64;
    const int *l=lut+j*64;
    for(int k=t;k<S;k+=blockDim.x){
        double best=1.e100; int u=0;
        #pragma unroll 8
        for(int x=0;x<64;x++){
            double v=p[k^l[x]]+c[x];
            if(v<best){best=v;u=x;}
        }
        q[k]=best;
        if(words)words[(row*5+j)*S+k]=u;
    }
    __syncthreads();double *tmp=p;p=q;q=tmp;
 }
 for(int k=t;k<S;k+=blockDim.x)prices[row*S+k]=p[k];
}
extern "C" __global__ void stage(const double *cost,const int *lut,const double *prev,double *out,int S,int j){
 int k=blockIdx.x*blockDim.x+threadIdx.x,row=blockIdx.y;
 const double *c=cost+(row*5+j)*64;const int *l=lut+j*64;
 double best=1.e100;
 #pragma unroll 8
 for(int i=0;i<64;i++){double v=prev[row*S+(k^l[i])]+c[i];best=v<best?v:best;}
 out[row*S+k]=best;
}
