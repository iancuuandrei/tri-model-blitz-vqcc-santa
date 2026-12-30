// SPDX-License-Identifier: Apache-2.0
#include <math.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#define export __declspec(dllexport)
static inline double sq(double x){return x*x;}
static inline int word(int q){return ((q+32)&63)-32;}
static inline int hash(int q,int m){return (q^(q>>3)^((q>>5)*3))&(m-1);}
static double estimate(int t,int *pos,unsigned char *q,double *h,int head,int A){
 if(t<0||pos[4*t+3]>=A)return 0;
 double value=0;
 for(int col=head;col<75;col++){
  int x[4],m=0;
  for(int j=0;j<4;j++){x[j]=pos[t*4+j]*75+col;m^=q[x[j]];}
  double best=1.e50;
  for(int j=0;j<4;j++){
   int a=x[j];double v=h[a]*sq(word(m^q[a])-word(q[a]));
   best=fmin(best,v);
  }
  value+=sqrt(best);
 }
 return value;
}
export void swap_rows(int A,int B,int head,int loops,int *pos,int *ids,int *order,unsigned char *q,double *h){
 double vals[400];for(int i=0;i<3*((A+15)/16);i++) vals[i]=estimate(i,pos,q,h,head,A);
 unsigned int seed=114;
 for(int iter=0;iter<loops;iter++){
  seed=1664525*seed+1013904223;int a=seed%A;
  int p=a<76?0:76+B*((a-76)/B);
  seed=1664525*seed+1013904223;int b=p+seed%(a<76?76:B);
  int x=ids[a],y=ids[b];if(x==y) continue;
  double prev=(x<0?0:vals[x])+(y<0?0:vals[y]);
  for(int rep=0;rep<2;rep++){
   int tmp=order[a];order[a]=order[b];order[b]=tmp;
   for(int k=0;k<75;k++){
    int i=a*75+k,j=b*75+k;unsigned char z=q[i];q[i]=q[j];q[j]=z;
    double v=h[i];h[i]=h[j];h[j]=v;
   }
   if(!rep){
    double s=estimate(x,pos,q,h,head,A),t=estimate(y,pos,q,h,head,A);
    if(s+t<prev){if(x>=0) vals[x]=s;if(y>=0) vals[y]=t;break;}
   }
  }
 }
}
// A suffix is k+1 adjacent nodes or all 15 when the incoming zero is locked.
// Choose a separable syndrome coset a_row XOR b_node, then minimize the quadratic
// over all remaining words by exact min-plus XOR convolution.
export void project(int A,int head,int zero,int m16,double *t,double *h,unsigned char *out){
 for(int s=0;s<A;s+=16) for(int lane=0;lane<5;lane++){
  int m=m16?(lane?8:4):1;
  int n=(75-head)/5, nr=A-s>16?16:A-s;
  double price[16][15][8];int a[16]={0},b[15]={0};
  if(m>1){
   for(int l=0;l<nr;l++)for(int k=0;k<n;k++){
    int ix=(s+l)*75+head+5*k+lane;
    for(int u=0;u<m;u++)price[l][k][u]=1.e80;
    for(int w=0;w<64;w++){
     int u=hash(w,m);double c=h[ix]*sq(word(w)-t[ix]);
     if(c<price[l][k][u])price[l][k][u]=c;
    }
   }
   for(int it=0;it<4;it++){
    for(int k=0;k<n;k++){
     double best=1.e80;
     for(int u=0;u<m;u++){double c=0;for(int l=0;l<nr;l++)c+=price[l][k][a[l]^u];
      if(c<best){best=c;b[k]=u;}}
    }
    if(!zero)for(int l=0;l<nr;l++){
     double best=1.e80;
     for(int u=0;u<m;u++){double c=0;for(int k=0;k<n;k++)c+=price[l][k][b[k]^u];
      if(c<best){best=c;a[l]=u;}}
    }
   }
  }
  for(int l=0;l<nr;l++)for(int k=0;k<n;k++){
   int ix=(s+l)*75+head+5*k+lane;
   double best=1.e80;
   for(int w=0;w<64;w++)if(hash(w,m)==(a[l]^b[k])){
    double c=sq(word(w)-t[ix]);if(c<best){out[ix]=word(w)&127;best=c;}
   }
  }
  for(int d=0;d<6 && d+9<nr;d+=2){
   double total[64]={0.};unsigned char path[15][4][64];
   for(int k=0;k<n;k++){
    double old[64],next[64];for(int i=0;i<64;i++)old[i]=i?1.e70:0;
    for(int l=0;l<4;l++){
     int row=d+(l&1)+8*(l>>1),ix=(s+row)*75+head+5*k+lane;
     for(int u=0;u<64;u++)next[u]=1.e70;
     for(int w=0;w<64;w++)if(hash(w,m)==(a[row]^b[k])){
      double c=h[ix]*sq(word(w)-t[ix]);
      for(int u=0;u<64;u++){
       double f=old[u^w]+c;
       if(f<next[u]){next[u]=f;path[k][l][u]=w;}
      }
     }
     memcpy(old,next,sizeof(old));
    }
    for(int u=0;u<64;u++)total[u]+=old[u];
   }
   int g=0;if(!zero)for(int u=1;u<64;u++)if(total[u]<total[g])g=u;
   for(int k=0;k<n;k++){
    int u=g;
    for(int l=3;l>=0;l--){
     int row=d+(l&1)+8*(l>>1),ix=(s+row)*75+head+5*k+lane;
     int w=path[k][l][u];out[ix]=word(w)&127;u^=w;
    }
   }
  }
 }
}
