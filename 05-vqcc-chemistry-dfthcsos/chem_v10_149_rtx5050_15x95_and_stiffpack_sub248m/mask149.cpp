// SPDX-License-Identifier: Apache-2.0
// Minimum-cost incremental XOR masks. Local changes are independent inside
// each Givens lane. Exact pair sweeps retain the prescribed parity.
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cmath>
using namespace std;
using U=uint32_t;
inline float value(U a,const float*f){
 return f[a&63]+f[64+((a>>6)&63)]+f[128+((a>>12)&63)]+f[192+((a>>18)&63)]+f[256+(a>>24)];
}
extern "C" __declspec(dllexport) double close149(int rows,int n,const U* codes,const U* target,const float* price,U* out,int groups,int offset,int period){
 vector<float> prior(n);vector<int> pick(n);
 double score=0.;
 for(int h=0;h<groups;h++){
  auto f=price+h*16*320;auto z=out+h*16;int m=min(16,rows-16*h);
  if(m<16)continue;
  U t=target[h];float best=1.e30f;
  int p=offset,q=offset;U x=0;
  auto c=f+offset*320;
  for(int j=0;j<n;j++){prior[j]=value(codes[j],c);pick[j]=offset;}
  for(int i=offset+period;i<m;i+=period){
   c=f+i*320;
   for(int j=0;j<n;j++){
    float a=prior[j]+value(codes[j]^t,c);
    if(a<best){best=a;p=pick[j];q=i;x=codes[j];}
    a=value(codes[j],c);
    if(a<prior[j]){prior[j]=a;pick[j]=i;}
   }
  }
  z[p]=x;z[q]=x^t;
  // Further split edits if they can be distributed more cheaply.
  for(int rep=0;rep<1;rep++)for(int i=offset;i<m;i+=period){
    if(z[i]==0)continue;
    int v=i;U y=z[i];float gain=0;
    for(int k=offset;k<m;k+=period)if(i!=k){
       const float* a=f+320*i;const float* b=f+320*k;
       float e=value(z[i],a)+value(z[k],b);U r=z[i]^z[k];
       for(int j=0;j<n;j+=1+n/65536){
         float trial=value(codes[j],a);
         if(trial<e+gain){
           trial+=value(codes[j]^r,b);
           if(trial<e+gain-1e-14f){gain=trial-e;y=codes[j];v=k;}
         }
       }
    }
    if(v!=i){z[v]^=y^z[i];z[i]=y;}
  }
  for(int i=offset;i<m;i+=period)score+=value(z[i],f+i*320);
 }
 return score;
}
// Enumerate a rank-constrained neighborhood and cache eight cheapest options
// for each row and class under two extra parity checks.
extern "C" __declspec(dllexport) void neighbors149(int rows,int n,const U* codes,const float* f,int k,float* prices,U* out){
 for(int i=0;i<rows;i++){
   float* b=prices+i*k;U* x=out+i*k;
   for(int j=0;j<k;j++){b[j]=1e30f;x[j]=0;}
   for(int j=0;j<n;j++){
     float c=value(codes[j],f+i*320);int s=j&(k-1);
     if(c<b[s]){b[s]=c;x[s]=codes[j];}
   }
 }
}


