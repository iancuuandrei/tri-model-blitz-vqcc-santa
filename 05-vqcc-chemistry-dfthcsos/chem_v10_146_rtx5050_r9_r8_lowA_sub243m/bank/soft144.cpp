// SPDX-License-Identifier: Apache-2.0
// Exact, single-thread five-lane minimum cost for the #98 chemistry template.
// Process softly weighted words first. After each full feasible layer,
// skip choices whose independent lower bound already exceeds its worst price.
#include <cstdint>
#include <algorithm>
#include <vector>
#include <cmath>
using namespace std;
extern "C" __declspec(dllexport) void five(int n,int k,const uint16_t *lut,const double *cost,double *dst,uint32_t *ans){
 int S=1<<k;
 vector<double> cur(S),nxt(S);
 vector<int> path(5*S);
 for(int r=0;r<n;r++){
    const double *c=cost+320*r;
    int which[5]={0,1,2,3,4};
    double span[5];
    for(int j=0;j<5;j++){
        auto p=minmax_element(c+64*j,c+64*j+64);
        span[j]=*p.second-*p.first;
    }
    sort(which,which+5,[&](int a,int b){return span[a]<span[b];});
    fill(cur.begin(),cur.end(),1e100);
    auto a=which[0], b=which[1];
    double mn0=1.e100;
    for(int x=0;x<64;x++)for(int y=0;y<64;y++){
        int id=lut[64*a+x]^lut[64*b+y];
        double d=c[64*a+x]+c[64*b+y];
        if(d<cur[id]){cur[id]=d;path[id]=(x<<(6*a))|(y<<(6*b));mn0=min(mn0,d);}
    }
    for(int j=2;j<5;j++){
        int ix=which[j];
        const double *f=c+64*ix;
        int order[64];
        for(int i=0;i<64;i++)order[i]=i;
        sort(order,order+64,[&](int x,int y){return f[x]<f[y];});
        int count=64;
        double maxold=*max_element(cur.begin(),cur.end());
        while(count>1&&mn0+f[order[count-1]]>maxold+f[order[0]])--count;
        if(!ans){
            for(int i=0;i<S;i++)nxt[i]=cur[i^lut[64*ix+order[0]]]+f[order[0]];
            for(int u=1;u<count;u++){
                double v=f[order[u]];int t=lut[64*ix+order[u]];
                for(int i=0;i<S;i++)nxt[i]=min(nxt[i],cur[i^t]+v);
            }
        }else{
            for(int i=0;i<S;i++){
                double d=1e100;int z=0;
                for(int u=0;u<count;u++){
                    int x=order[u];
                    double w=cur[i^lut[64*ix+x]]+f[x];
                    if(w<d){d=w;z=x;}
                    if(d<=mn0+f[x])break;
                }
                nxt[i]=d;path[j*S+i]=z;
            }
        }
        mn0+=f[order[0]];
        cur.swap(nxt);
    }
    copy_n(cur.data(),S,dst+r*S);
    if(ans)for(int i=0;i<S;i++){
        int id=i,z=0;
        for(int j=4;j>1;--j){
            int x=path[j*S+id];z|=(x<<(6*which[j]));id^=lut[64*which[j]+x];
        }
        ans[r*S+i]=z|path[id];
    }
 }
}
