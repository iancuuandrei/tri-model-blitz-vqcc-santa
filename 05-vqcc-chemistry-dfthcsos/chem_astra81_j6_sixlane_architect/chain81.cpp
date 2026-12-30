// #81. Exact min-sum over labels for a chain of 2- or 3-angle windows.
// No label is shared between addresses. C++20, single thread.
#include <cstdint>
#include <vector>
#include <cmath>
#include <algorithm>
using namespace std;
extern "C" __declspec(dllexport) int project_chain(int n,int K,int m,int r,const uint8_t*q,
    const double*h,const uint16_t*L,const int*rr,uint8_t*out) {
    if(r>11 || m>3 || m<2 || K>15)return -1;
    const int S=1<<r;
    vector<int> path(K*S),parent(K*S);
    vector<double> dp(S),price(S),tmp(S);
    vector<int> prev(S);
    for(int row=0;row<n;row++){
        dp[0]=0;
        for(int k=0;k<K;k++){
            const int off=(row*K+k)*m;
            int p=1<<rr[k],z=1<<rr[k+1],T=max(p,z),mask=T-1;
            double cw[3][64];
            for(int j=0;j<m;j++)for(int x=0;x<64;x++){
                int dx=(x^32)-((q[off+j]&63)^32);
                cw[j][x]=h[off+j]*dx*dx;
            }
            fill(tmp.begin(),tmp.begin()+T,1.e100);
            int*codes=path.data()+k*S;
            int*before=parent.data()+k*S;
            for(int a=0;a<64;a++){
                int x=L[a]&mask;
                for(int b=0;b<64;b++){
                    int y=x^(L[64+b]&mask);
                    double d=cw[0][a]+cw[1][b];
                    if(d<tmp[y]){tmp[y]=d;prev[y]=a|(b<<6);}
                }
            }
            fill(price.begin(),price.begin()+z,1.e100);
            for(int c=0;c<(m==3?64:1);c++){
                int w=m==3?L[128+c]&mask:0;
                double cost=m==3?cw[2][c]:0;
                for(int b=0;b<T;b++){
                    double d=tmp[b^w]+cost+dp[b&(p-1)];
                    int y=b&(z-1);
                    if(d<price[y]){
                        price[y]=d;
                        codes[y]=prev[b^w]|(c<<12);
                        before[y]=b&(p-1);
                    }
                }
            }
            swap(price,dp);
        }
        if(!(dp[0]<1.e90))return row+1;
        int label=0;
        for(int k=K-1;k>=0;k--){
            int word=path[k*S+label];
            for(int j=0;j<m;j++){
                int x=word&63;word>>=6;
                out[(row*K+k)*m+j]=(x^32)+96 & 127;
            }
            label=parent[k*S+label];
        }
    }
    return 0;
}
