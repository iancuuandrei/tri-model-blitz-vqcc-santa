// SPDX-License-Identifier: Apache-2.0
// Whole-tree exchanges and joint batch scheduling under the five-bit mask rule.
// A child index is an internal split (0..74) or physical leaf (75..150).
#include <cmath>
#include <algorithm>
#include <array>
#include <random>
#include <vector>
#include <numeric>
using namespace std;
namespace {
constexpr int N=76, K=75, V=151;
using Matrix=array<array<int,2>,K>;
struct Lab {
    int n,mode;
    Matrix edges;
    array<int,V> up{},mask{};
    array<vector<double>,V> mass;
    array<vector<double>,K> back;
    array<double,K> price{},prior{};
    double border[33]{},s[33]{},c[33]{}, mean=0;
    const double *weights;
    double split(int ix) {
        auto &z=mass[ix],&l=mass[edges[ix][0]],&r=mass[edges[ix][1]];
        if(mode==0) return z[0]=l[0]+r[0];
        double cost=0.;
        for(int p=0;p<n;p++){
            double a=l[p],b=r[p]; z[p]=a+b;
            double f=b/(a+1.e-50);
            int k=f>border[16]?16:0;
            k+=8*(f>border[k+8]);k+=4*(f>border[k+4]);
            k+=2*(f>border[k+2]);k+=f>border[k+1];k+=f>border[32];
            double dx=sqrt(a)*s[k]-sqrt(b)*c[k];
            cost+=weights[p]*dx*dx;
        }
        return cost;
    }
    double objective(){
        if(mode!=0)return accumulate(price.begin(),price.end(),0.);
        double head=accumulate(price.begin(),price.begin()+15,0.);
        double tail=0,peak=0,sq=0;
        for(int i=15;i<K;i+=5){
            double h=accumulate(price.begin()+i,price.begin()+i+5,0.);
            tail+=h;peak=max(peak,h);sq+=h*h;
        }
        return tail+1.35*peak+.18*sq/(mean+1e-18)-.35*head;
    }
    void run(const int *src,const double *x,int *out,int seed,int steps,int units){
        mt19937 rng(seed);
        for(int j=0;j<=32;j++){
            double v=3.14159265358979323846/units;
            s[j]=sin(j*v);c[j]=cos(j*v);border[j]=j>units/2?1e105:pow(tan((j-.5)*v),2);
        }
        for(auto &m:mass)m.resize(n);
        for(auto &m:back)m.resize(n);
        int link[N];
        for(int j=0;j<N;j++){
            link[j]=j+K;
            for(int i=0;i<n;i++)mass[j+K][i]=x[i*N+j];
        }
        for(int i=K-1;i>=0;i--){
            int a=src[2*i],b=src[2*i+1],l=link[a],r=link[b];
            if(mask[l]!=mask[r])return;
            edges[i]={l,r};mask[i]=mask[l]^(1<<(i%5));up[l]=up[r]=i;
            link[a]=i;price[i]=split(i);
        }
        mean=price[0];up[0]=-1;
        double cur=objective(),best=cur;
        Matrix win=edges;
        const double scale=abs(cur)/75;
        for(int j=0;j<steps;j++){
            int u,v,p,q;
            do{u=1+rng()%150;v=1+rng()%150;p=up[u];q=up[v];}while(p==q||u<=q||v<=p||mask[u]!=mask[v]);
            int a=edges[p][1]==u,b=edges[q][1]==v;
            swap(edges[p][a],edges[q][b]);
            int chain[K],cnt=0;
            for(int i=p,k=q;;){
                if(i==k){chain[cnt++]=i;break;}
                if(i>k){chain[cnt++]=i;i=up[i];}
                else{chain[cnt++]=k;k=up[k];}
            }
            for(int i=0;i<cnt;i++){
                int k=chain[i];mass[k].swap(back[k]);prior[k]=price[k];price[k]=split(k);
            }
            double trial=objective();
            double heat=(mode==0?.24:.042)*scale*exp(-7.*j/steps);
            if(trial<=cur||uniform_real_distribution<double>()(rng)<exp((cur-trial)/max(1e-25,heat))){
                swap(up[u],up[v]);cur=trial;
                if(cur<best){best=cur;win=edges;}
            } else {
                for(int i=0;i<cnt;i++){
                    int k=chain[i];mass[k].swap(back[k]);price[k]=prior[k];
                }
                swap(edges[p][a],edges[q][b]);
            }
        }
        int rep[V];
        for(int i=K;i<V;i++)rep[i]=i-K;
        for(int i=K-1;i>=0;i--){
            int a=rep[win[i][0]],b=rep[win[i][1]];
            rep[i]=out[2*i]=min(a,b);out[2*i+1]=max(a,b);
        }
    }
};
}
extern "C" __declspec(dllexport) void lab88(const int *src,const double *x,int n,const double *w,int *out,int mode,int seed,int steps,int units){
    Lab lab; lab.n=n; lab.weights=w; lab.mode=mode;lab.run(src,x,out,seed,steps,units);
}
