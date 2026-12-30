// SPDX-License-Identifier: Apache-2.0
// Joint sign/MSB/LSB search for two transitions. Eliminate all unfinished
// lower bits independently per row; then solve both current planes together.
// Equivalent high/low offset pairs are enumerated by Walsh correlations.
#include <cstdint>
#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;
extern "C" __declspec(dllexport) void simultaneous(int n,const float* price,const int* order,const int* masks,int* delta){
    for(int j=0;j<5;j++)for(int base=0;base<n;base+=32){
        int num=min(32,n-base);
        int state[32]={};
        for(int bit=5;bit>=0;--bit){
            const int *m=masks+(6*j+bit)*9;
            int k=m[0], L=1<<k, codes[256]={};
            for(int i=1;i<L;i++)codes[i]=codes[i&(i-1)]^m[1+__builtin_ctz(i)];
            double bills[4]={};
            int assignment[2][4][2]={};
            for(int z=0;z<2;z++){
                double a[256]={},b[256]={},c[256]={};
                for(int l=0;l<16&&z*16+l<num;l++){
                    int i=z*16+l;
                    const float *row=price+(order[base+i]*5+j)*4096;
                    double v[4];
                    for(int t=0;t<4;t++){
                        int d=state[i]|((t&1)<<bit)|((t>>1)<<(6+bit));
                        float val=1e35f;
                        for(int y=0;y<(1<<bit);++y)for(int x=0;x<(1<<bit);++x)val=min(val,row[d+(y<<6)+x]);
                        v[t]=val;
                    }
                    int id=0;
                    for(int t=0;t<k;t++)id|=((m[t+1]>>l)&1)<<t;
                    a[id]+=v[0]-v[1]+v[2]-v[3];
                    b[id]+=v[0]+v[1]-v[2]-v[3];
                    c[id]+=v[0]-v[1]-v[2]+v[3];
                }
                for(double* v:{a,b,c})for(int r=1;r<L;r*=2)for(int i=0;i<L;i+=2*r)
                    for(int l=i;l<i+r;l++){double u=v[l],w=v[l+r];v[l]=u+w;v[l+r]=u-w;}
                for(int t=0;t<4;t++){
                    int sa=(t&1)?-1:1,sb=(t&2)?-1:1;
                    double best=1.e90;
                    for(int u=0;u<L;u++)for(int v=0;v<L;v++){
                        double now=sa*a[u]+sb*b[v]+sa*sb*c[u^v];
                        if(now<best){
                            best=now;
                            assignment[z][t][0]=codes[u]^(sa<0?65535:0);
                            assignment[z][t][1]=codes[v]^(sb<0?65535:0);
                        }
                    }
                    bills[t]+=best;
                }
            }
            int pick=min_element(bills,bills+4)-bills;
            for(int i=0;i<num;i++)for(int c=0;c<2;c++)
                state[i]|=((assignment[i/16][pick][c]>>(i&15))&1)<<(bit+6*c);
        }
        for(int i=0;i<num;i++)delta[(base+i)*5+j]=state[i];
    }
}
