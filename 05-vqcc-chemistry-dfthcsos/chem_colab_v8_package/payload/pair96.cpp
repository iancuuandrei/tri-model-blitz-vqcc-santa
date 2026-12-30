// Colab V8 portable exports
#ifndef _WIN32
#define __declspec(x)
#endif
#include <cstdint>
#include <cstdlib>
#include <stddef.h>
// SPDX-License-Identifier: Apache-2.0
// Exact paired-row prices. Eliminate the two six-bit endpoints for each lane first.
// With one prescribed syndrome, enumerate two lanes against three with an admissible bound.
#include <cstdint>
#include <algorithm>
#include <vector>
#include <numeric>
using namespace std;
extern "C" __declspec(dllexport) int ten(int n,int k,const uint8_t* q,const double *g,const double *h,
    const uint16_t *tab,double *price,const uint16_t* goals,uint8_t* out,int radius,double floor){
    if(k<1||k>14)return -1;
    int S=1<<k;
    vector<double> cur(S),nxt(S);
    vector<int> tail(S);
    for(int r=0;r<n;r++){
        double c[5][64],x[2][64];int ax[5][64];int joint[5][64];
        for(int j=0;j<5;j++){
            for(int t=0;t<2;t++){
                int id=10*r+5*t+j;
                int a=((q[id]&63)^32)-32;
                for(int b=0;b<64;b++){
                    int d=((b^32)-32)-a;
                    double val=h[id]*d*d;
                    x[t][b]=abs(d)>radius?1.e100:(floor>=0?max(val+d*g[id],floor*val):val+d*g[id]);
                }
            }
            for(int z=0;z<64;z++){
                double v=1.e100;int pick=0;
                for(int u=0;u<64;u++){
                    double a=x[0][u]+x[1][u^z];
                    if(a<v){v=a;pick=u;}
                }
                c[j][z]=v;ax[j][z]=pick;joint[j][z]=tab[64*j+z];
            }
        }
        fill(cur.begin(),cur.end(),1.e100);
        for(int a=0;a<64;a++)for(int b=0;b<64;b++){
            int u=joint[0][a]^joint[1][b];
            double d=c[0][a]+c[1][b];
            if(d<cur[u]){cur[u]=d;tail[u]=a|(b<<6);}
        }
        if(!goals){
            for(int j=2;j<5;j++){
                fill(nxt.begin(),nxt.end(),1.e100);
                for(int u=0;u<64;u++){
                    double cost=c[j][u];int bits=joint[j][u];
                    for(int t=0;t<S;t++)nxt[t]=min(nxt[t],cur[t^bits]+cost);
                }
                cur.swap(nxt);
            }
            copy(cur.begin(),cur.end(),price+size_t(r)*S);
        }else{
            int g0=goals[r],z=0;
            int order[5][64];
            for(int j=2;j<5;j++){
                iota(order[j],order[j]+64,0);
                sort(order[j],order[j]+64,[&](int a,int b){return c[j][a]<c[j][b];});
            }
            double minab=*min_element(cur.begin(),cur.end());
            double best=1.e99;
            for(int i:order[2]){
                double d=c[2][i];
                if(d+c[3][order[3][0]]+c[4][order[4][0]]+minab>=best)break;
                for(int j:order[3]){
                    double w=d+c[3][j];
                    if(w+c[4][order[4][0]]+minab>=best)break;
                    int t=g0^joint[2][i]^joint[3][j];
                    for(int l:order[4]){
                        double v=w+c[4][l];
                        if(v+minab>=best)break;
                        int index=t^joint[4][l];
                        if(v+cur[index]<best){
                            best=v+cur[index];z=tail[index]|(i<<12)|(j<<18)|(l<<24);
                        }
                    }
                }
            }
            if(best>=1.e90)return r+1;
            price[r]=best;
            for(int j=0;j<5;j++){
                int u=(z>>(6*j))&63;
                int b=ax[j][u];
                out[10*r+j]=(b^((b&32)<<1));
                b^=u;
                out[10*r+5+j]=(b^((b&32)<<1));
            }
        }
    }
    return 0;
}
