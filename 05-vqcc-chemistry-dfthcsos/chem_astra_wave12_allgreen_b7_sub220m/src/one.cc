// SPDX-License-Identifier: Apache-2.0
// Integer row/angle coordinate descent. The other rows are held fixed.
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>
#include <cstdint>
using namespace std;
constexpr int N=76;
using ll=int64_t;
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
extern "C" EXPORT int sweep(ll *ar, const ll *edges, const double *ev, const double *target, const ll* order,int b, int radius, const ll* stride, int slots){
    double R[N][N],V[N][N],amp[N-1][N],M[N][N],u[N];
    int K=1<<b,edits=0;
    vector<double> c(K),s(K);
    for(int k=0;k<K;k++){c[k]=cos(k*(2*acos(-1.)/K));s[k]=sin(k*(2*acos(-1.)/K));}
    auto row=[&](int i){
        fill(V[i],V[i]+N,0.);
        V[i][0]=1.;
        for(int k=0;k<N-1;k++){
            int p=edges[2*k],q=edges[2*k+1],w=ar[i*(N-1)+k];
            double t=V[i][p]; V[i][q]=t*s[w]; V[i][p]=t*c[w];
        }
    };
    // For linked columns a simultaneous residue shift stays within a common
    // coset. Evaluate each such move on the actual quadratic form, including
    // cross terms between different subtrees.
    auto energy=[&](const double* v,int i){
        double cost=0.;
        for(int j=0;j<N;j++) {
            double temp=0.;
            for(int k=0;k<N;k++)temp+=R[j][k]*v[k];
            cost+=v[j]*temp;
        }
        return ev[i]*cost;
    };
    auto update=[&](int i,double sign){
        for(int j=0;j<N;j++) for(int k=0;k<N;k++)R[j][k]+=sign*ev[i]*V[i][j]*V[i][k];
    };
    for(int i=0;i<N;i++)for(int j=0;j<N;j++)R[i][j]=-target[i*N+j];
    for(int i=0;i<N;i++){row(i);update(i,1.);}
    for(int it=0;it<N;it++){
        int i=order[it];
        update(i,-1.);
        const auto a=ar+i*(N-1);
        double ag[N-1];
        fill(u,u+N,0.);u[0]=1.;
        for(int k=0;k<N-1;k++){
            int p=edges[2*k],q=edges[2*k+1];
            ag[k]=u[p]; u[q]=ag[k]*s[a[k]];u[p]=ag[k]*c[a[k]];
        }
        for(int j=0;j<N;j++)for(int k=0;k<N;k++)M[j][k]=double(j==k);
        for(int k=N-2;k>=0;k--){
            auto p=M[edges[2*k]],q=M[edges[2*k+1]];
            int w=a[k],nw=w;
            if(abs(ag[k])>1.e-10){
                double pp=0,qq=0,pq=0,pu=0,qu=0;
                for(int l=0;l<N;l++)if(p[l]||q[l]){
                    double rp=0,rq=0,ru=0;
                    for(int j=0;j<N;j++){rp+=R[l][j]*p[j];rq+=R[l][j]*q[j];ru+=R[l][j]*u[j];}
                    pp+=p[l]*rp;qq+=q[l]*rq;pq+=p[l]*rq;
                    pu+=p[l]*ru;qu+=q[l]*ru;
                }
                double best=-1.e-19;
                for(int m=-radius;m<=radius;m++){
                    if(m%stride[k])continue; int z=(w+K+m)%K;
                    double x=ag[k]*(c[z]-c[w]),y=ag[k]*(s[z]-s[w]);
                    double change=ev[i]*(x*(pp*x+2*pu+2*pq*y)+y*(qq*y+2*qu));
                    if(change<best){best=change;nw=z;}
                }
                if(nw!=w){
                    edits++; a[k]=nw;
                    double x=ag[k]*(c[nw]-c[w]),y=ag[k]*(s[nw]-s[w]);
                    for(int j=0;j<N;j++)u[j]+=x*p[j]+y*q[j];
                }
            }
            for(int j=0;j<N;j++)p[j]=p[j]*c[nw]+q[j]*s[nw];
        }
        if(slots>0){
            row(i);
            double best=energy(V[i],i);
            for(int col=0;col<slots;col++)for(int bit=1;bit<=4;bit*=2){
                int num=0;
                for(int k=col;k<N-1;k+=slots)if(stride[k]>bit)num++;
                if(num<2)continue;
                int chosen=0;
                {
                    for(int k=col;k<N-1;k+=slots)if(stride[k]>bit)a[k]^=bit;
                    row(i);
                    double score=energy(V[i],i);
                    for(int k=col;k<N-1;k+=slots)if(stride[k]>bit)a[k]^=bit;
                    if(score+1.e-17<best){best=score;chosen=1;}
                }
                if(chosen){
                    for(int k=col;k<N-1;k+=slots)if(stride[k]>bit)a[k]^=bit;
                    edits++;
                }
            }
        }
        row(i);update(i,1.);
    }
    return edits;
}

