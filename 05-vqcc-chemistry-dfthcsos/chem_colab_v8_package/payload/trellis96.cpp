// Colab V8 portable exports
#ifndef _WIN32
#define __declspec(x)
#endif
#include <cstdint>
#include <cmath>
#include <array>
// Astra 96. Support k=14 for 16-dimensional pairs.
// Modified 2026 V7-APEX: recompute the 64 edge costs during traceback.
// SPDX-License-Identifier: Apache-2.0
// Weighted XOR-syndrome shortest paths. One CPU thread, no system allocators in the loop.
#include <cstdint>
#include <algorithm>
#include <cmath>
#include <vector>
#ifdef _WIN32
#define A72_EXPORT extern "C" __declspec(dllexport)
#else
#define A72_EXPORT extern "C"
#endif
A72_EXPORT int project(int n,int m,int k,const uint8_t* q,
    const double* g,const double* h,const uint16_t* lut,double* prices,
    const uint16_t* goals,uint8_t* output,int radius,double floor){
  if(k<=0||k>14||m>32)return -1;
  int S=1<<k;
  std::vector<double> prefix(m*S), cost(m*64);
  std::vector<uint8_t> words(m*64);
  std::vector<int> cnts(m);
  std::vector<double> d(S),f(S),best(S);
  std::vector<int> seen(S),vals(S);
  for(int row=0; row<n; row++){
    std::fill(d.begin(),d.end(),1.e100); d[0]=0;
    for(int j=0;j<m;j++){
      int offset=row*m+j; const auto* code=lut+j*64;
      int old=q[offset]&63; int x=(old^32)-32;
      std::fill(best.begin(),best.end(),1.e100);
      int cnt=0;
      for(int dist=0;dist<=radius;dist++)for(int side=0; side<1+(dist!=0);side++){
        int dx=side?-dist:dist;
        int y=x+dx;
        if(y< -32||y>31)continue;
        int label=code[y&63];
        double base=h[offset]*dx*dx;
        double score=base+g[offset]*dx;
        if(floor>=0)score=std::max(score,base*floor);
        if(score<best[label]){
          if(best[label]>1.e90)seen[cnt++]=label;
          vals[label]=y&127; best[label]=score;
        }
      }
      if(goals){
        cnts[j]=cnt;
        std::copy_n(d.data(),S,prefix.data()+j*S);
      }
      std::fill(f.begin(),f.end(),1.e100);
      for(int t=0;t<cnt;t++){
        int b=seen[t]; double w=best[b];
        if(goals){words[j*64+t]=vals[b];cost[j*64+t]=w;}
        for(int i=0;i<S;i++)f[i]=std::min(f[i],d[i^b]+w);
      }
      std::swap(d,f);
    }
    std::copy(d.begin(),d.end(),prices+row*S);
    if(goals){
      int t=goals[row];if(d[t]>1.e90)return row+1;
      for(int j=m-1;j>=0;j--){
        double bestVal=1.e100;uint8_t word=0;
        for(int p=0;p<cnts[j];p++){
          uint8_t cand=words[64*j+p];
          int z=t^lut[j*64+(cand&63)];
          double v=prefix[j*S+z]+cost[j*64+p];
          if(v<bestVal){bestVal=v;word=cand;}
        }
        output[row*m+j]=word;
        t^=lut[j*64+(word&63)];
      }
      if(t)return -2;
    }
  }
  return 0;
}
