// Colab V8 portable exports
#ifndef _WIN32
#define __declspec(x)
#endif
#include <cstdint>
#include <cmath>
#include <array>
// SPDX-License-Identifier: Apache-2.0
// D26 physical proximal oracle. Rows are local to a rho after permuting.
// For fixed adjacent deltas, eliminate the unrestricted first word exactly.
#include <cmath>
#include <algorithm>
#include <vector>
#include <cstdint>
using namespace std;
#define API extern "C" __declspec(dllexport)
inline int signed6(int q){return ((q+32)&63)-32;}
API void make_cost(int n,int depth,const double* y,const double* h,float* out){
    for(int i=0;i<n;++i) for(int j=0;j<5;++j){
        double cost[3][64];
        for(int k=0;k<depth+1;++k) for(int x=0;x<64;++x){
            int id=(i*(depth+1)+k)*5+j;
            double e=signed6(x)-y[id];cost[k][x]=h[id]*e*e;
        }
        int width=depth==1?64:4096;
        float* v=out+(i*5+j)*width;
        for(int a=0;a<64;++a){
            double t[64];
            for(int x=0;x<64;++x)t[x]=cost[0][x^a]+cost[1][x];
            if(depth==1){v[a]=*min_element(t,t+64);continue;}
            for(int b=0;b<64;++b){
                double best=1.e90;
                for(int x=0;x<64;++x)best=min(best,t[x]+cost[2][x^b]);
                v[a+64*b]=best;
            }
        }
    }
}
// Precompute table of merged endpoint prices. Each slice prices one 6-bit change.
API void optimize(int n,int depth,const float* prices,const int* order,const int* p,
                  int* delta,int sweep){
    for(int st=0;st<depth;st++)for(int j=0;j<5;j++)for(int base=0;base<n;base+=32){
        int k=sweep%2?depth-1-st:st;
        int num=min(32,n-base);
        float tree[32][7][64];
        int state[32];
        for(int i=0;i<num;i++){
            int coord=(base+i)*5+j,other=delta[coord]&(k?63:4032);
            state[i]=(delta[coord]>>(6*k))&63;
            auto row=prices+(order[base+i]*5+j)*(depth==1?64:4096);
            for(int x=0;x<64;x++)tree[i][0][x]=row[other|(x<<(6*k))];
            if(sweep==0)for(int b=1;b<6;b++)
                for(int x=0;x<(64>>b);x++)
                    tree[i][b][x]=min(tree[i][b-1][2*x],tree[i][b-1][2*x+1]);
        }
        for(int bb=0;bb<6;bb++){
            int b=sweep%2?bb:5-bb;
            const int* masks=p+(6*j+b)*9; int L=masks[0];
            float loss[32][2]={};
            for(int i=0;i<num;i++) for(int val=0;val<2;val++){
                int x=(state[i]&~(1<<b))|(val<<b), lev=sweep==0?b:0;
                loss[i][val]=tree[i][lev][x>>lev];
            }
            int best[2][2]={};
            double bills[2]={};
            for(int child=0;child<2;child++){
                int end=min(num,16*(child+1)),start=child*16;
                double total=0,bill=0,diff[16];
                for(int i=start;i<end;i++){
                    bill+=loss[i][0];total+=loss[i][0]+loss[i][1];
                    diff[i-start]=double(loss[i][1])-loss[i][0];
                }
                double low=bill,high=bill;
                int word=0;
                for(int it=1;it<(1<<L);it++){
                    int flip=masks[1+__builtin_ctz(it)];
                    for(int t=flip;t;t&=t-1){
                        int i=__builtin_ctz(t);
                        if(i+start<end)bill+=(word>>i&1)?-diff[i]:diff[i];
                    }
                    word^=flip;
                    if(bill<low){low=bill;best[0][child]=word;}
                    if(bill>high){high=bill;best[1][child]=word;}
                }
                bills[0]+=low;bills[1]+=total-high;
            }
            int idx=bills[1]<bills[0];
            for(int i=0;i<num;i++){
                int v=idx^((best[idx][i/16]>>(i&15))&1);
                state[i]=(state[i]&~(1<<b))|(v<<b);
            }
        }
        for(int i=0;i<num;i++){
            int &v=delta[(base+i)*5+j];
            v=(v&~(63<<(6*k)))|(state[i]<<(6*k));
        }
    }
}
API void matrix(int rows,int depth,const float* prices,const int* delta,double* cost){
    const int width=depth==1?64:4096;
    for(int i=0;i<rows;i++) for(int j=0;j<rows;j++){
        double x=0;
        for(int t=0;t<5;t++)x+=prices[(5*i+t)*width+delta[5*j+t]];
        cost[i*rows+j]=x;
    }
}
