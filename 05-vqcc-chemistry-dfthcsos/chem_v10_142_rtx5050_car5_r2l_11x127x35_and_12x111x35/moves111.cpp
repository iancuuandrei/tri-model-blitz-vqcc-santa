// SPDX-License-Identifier: Apache-2.0
// #111 adds a negative depth for protected lanes. Local row optimizer for the one-body Frobenius objective. No BLAS or threads.
#include <cmath>
#include <algorithm>
#include <random>
#include <numeric>
#include <cstdint>
#include <vector>

constexpr int N=76,K=N-1;
using Rng=std::mt19937_64;
struct Step {
    const int *edge,*depth;
    int *q;
    double *u,ev,cosine[256],sine[256],D[N][N],grad[N];
    Rng rng;
    double temp;
    double trial[N],delta[N];
    int touched[N],count;
    int idx[K],old[K],size;
    int hits=0;
    int half;
    explicit Step(uint64_t seed,int bits):rng(seed),half(1<<(bits-1)){
        for(int i=0;i<2*half;i++) {
            double theta=(i-half)*3.14159265358979323846/half;
            cosine[i]=std::cos(theta);sine[i]=std::sin(theta);
        }
    }
    void decode(double* v) {
        v[0]=1;
        for(int j=0;j<K;j++){
            int p=edge[2*j],c=edge[2*j+1],w=(q[j]+half)&(2*half-1);
            double a=v[p];
            v[c]=a*sine[w];
            v[p]=a*cosine[w];
        }
    }
    void add(int j,int w) {
        idx[size]=j; old[size++]=q[j]; q[j]=w;
    }
    void test(){
        decode(trial);
        count=0;
        double value=0;
        for(int i=0;i<N;i++) if(trial[i]!=u[i]){
            delta[count]=trial[i]-u[i]; touched[count++]=i;
        }
        for(int a=0;a<count;a++){
            int i=touched[a];
            double t=2*grad[i];
            for(int b=0;b<count;b++)t+=D[i][touched[b]]*delta[b];
            value+=delta[a]*t;
        }
        value*=2*ev;
        if(value<-1.e-19 || (temp>0 && value<40*temp && std::generate_canonical<double,53>(rng)<std::exp(-value/temp))){
            for(int a=0;a<count;a++){
                int i=touched[a];
                u[i]=trial[i];
                for(int j=0;j<N;j++)grad[j]+=delta[a]*D[i][j];
            }
            hits++;
        }else for(int a=0;a<size;a++)q[idx[a]]=old[a];
    }
    bool legal(int j,int w)const {
        return w>=-half/2 && w<3*half/2 && (q[j]+half/2)/half==(w+half/2)/half;
    }
    void single(int j,int sign){
        if(depth[j]<0)return; int w=q[j]+sign*(1<<depth[j]);
        if(legal(j,w)){size=0;add(j,w);test();}
    }
    void pair(int j,int k,int a,int b){
        if(depth[j]<0||depth[k]<0)return; int x=q[j]+a*(1<<depth[j]),y=q[k]+b*(1<<depth[k]);
        if(j!=k && legal(j,x) && legal(k,y)){size=0;add(j,x);add(k,y);test();}
    }
    void group(int s,int shift){
        size=0;
        for(int j=s;j<K;j+=5)if(depth[j]){
            int d=1<<depth[j],z=shift%d;
            if(z==0)continue;
            int w=q[j]+z;
            if(!legal(j,w) || (legal(j,w-d) && (rng()&1)))w-=d;
            add(j,w);
        }
        if(size)test();
    }
    void reselect(int s,int shift){
        // First change a whole residue. Relax both adjacent representatives
        // per affected word against the exact row objective, then accept
        // or roll back the entire block.
        int saved[K]; double before[N],g[N];
        std::copy(q,q+K,saved); std::copy(u,u+N,before); std::copy(grad,grad+N,g);
        int prev=hits;
        for(int j=s;j<K;j+=5)if(depth[j]){
            int d=1<<depth[j],z=shift%d;
            if(z==0)continue;
            int w=q[j]+z;
            if(!legal(j,w) || (legal(j,w-d) && z>d/2)) w-=d;
            q[j]=w;
        }
        decode(u);
        for(int i=0;i<N;i++) {
            double v=0;
            for(int j=0;j<N;j++)v+=D[i][j]*u[j];
            grad[i]=v;
        }
        for(int j=s;j<K;j+=5)if(depth[j]){
            single(j,-1);single(j,1);
        }
        double val=0;
        for(int i=0;i<N;i++)val+=(u[i]-before[i])*(grad[i]+g[i]);
        if(2*ev*val>=-1.e-19){
            std::copy(saved,saved+K,q);std::copy(before,before+N,u);std::copy(g,g+N,grad);
            hits=prev;
        }else hits++;
    }
    void sweep(double *E,int pairs){
        for(int i=0;i<N;i++){
            double g=0;
            for(int j=0;j<N;j++){
                D[i][j]=E[i*N+j]-ev*u[i]*u[j];
                g+=D[i][j]*u[j];
            }
            grad[i]=g;
        }
        int order[K];
        std::iota(order,order+K,0);
        std::shuffle(order,order+K,rng);
        for(int j:order){
            int dir=(rng()&1)?1:-1;
            single(j,dir);
            if(!temp)single(j,-dir);
        }
        for(int s=0;s<5;s++) if(depth[K-1]>0) group(s,1+int(rng()%((1<<depth[K-1])-1)));
        if(!temp && depth[K-1]>0) reselect(rng()%5,1+int(rng()%((1<<depth[K-1])-1)));
        for(int z=0;z<pairs;z++)
            pair(rng()%K,rng()%K,(rng()&1)?1:-1,(rng()&1)?1:-1);
        for(int i=0;i<N;i++)for(int j=0;j<N;j++)
            E[i*N+j]=D[i][j]+ev*u[i]*u[j];
    }
};

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
extern "C" API const char* forge_license(){return "# SPDX-License-Identifier: Apache-2.0";}
extern "C" API int anneal(int *words,const int *edge,const int *depth,
    const double *eigen,const double *target,int rounds,int pairs,double start,double end,uint64_t seed,int bits) {
    Step a(seed,bits); a.edge=edge;a.depth=depth;
    double U[N][N],E[N*N];
    for(int i=0;i<N*N;i++)E[i]=-target[i];
    int rows[N];std::iota(rows,rows+N,0);
    for(int r:rows){
        a.q=words+r*K;a.decode(U[r]);
        for(int i=0;i<N;i++)for(int j=0;j<N;j++)E[i*N+j]+=eigen[r]*U[r][i]*U[r][j];
    }
    for(int t=0;t<rounds;t++){
        a.temp=start==0?0:start*std::pow(end/start,t/double(std::max(1,rounds-1)));
        std::shuffle(rows,rows+N,a.rng);
        for(int r:rows){
            a.q=words+r*K;a.ev=eigen[r];a.u=U[r];
            a.sweep(E,pairs);
        }
    }
    return a.hits;
}

