// Modified by #92 from planted92.cpp to fix the final XOR across the last two nodes.
// Modified by #92 from omega_perm85.cpp to plant the same bank checks on every node.
// SPDX-License-Identifier: Apache-2.0
// Omega, native single-caller kernels. All buffers are owned by the caller.
// No thread pool, I/O, process configuration or persistent global state.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>
#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
namespace {
using U=uint64_t;
using Byte=uint8_t;
inline int sx(int x){return ((x&63)^32)-32;}
constexpr int quad[3][4]={{0,1,8,9},{2,3,10,11},{4,5,12,13}};
constexpr int which[16]={0,0,1,1,2,2,-1,-1,0,0,1,1,2,2,-1,-1};
struct Perm {
    int a, d, L;
    const Byte *variants, *gauge;
    const double *h, *paircost;
    int *p;
    double diff[64][64];
    Perm(int n,int depth,int low,const Byte *q,const Byte *g,const double *H,
         const double *paired,int *order):a(n),d(depth),L(low),variants(q),gauge(g),
                                          h(H),paircost(paired),p(order) {
        for(int x=0;x<64;x++)for(int s=0;s<64;s++){
            double dx=sx(x^s)-sx(x);diff[x][s]=dx*dx;
        }
    }
    int id(int t)const {return L==6?t/16:(which[t%16]<0?-1:3*(t/16)+which[t%16]);}
    // For each check and each lane change at most one row at each node.
    // The shared XOR is minimized over all 64 values. No rank charge here.
    double four(int id)const {
        if(id<0)return 0.;
        int base=(id/3)*16;
        if(base+15>=a)return 0.;
        int idx[4];for(int i=0;i<4;i++)idx[i]=p[base+quad[id%3][i]]*d*5;
        auto q=variants+int(gauge[base])*a*d*5;
        double total=0;
        for(int j=0;j<5;j++){
            alignas(32) double bill[64]={};
            for(int t=j;t<d*5;t+=5) {
                int x=q[idx[0]+t],y=q[idx[1]+t],z=q[idx[2]+t],w=q[idx[3]+t];
                int s=x^y^z^w;
                double u=h[idx[0]+t],v=h[idx[1]+t],r=h[idx[2]+t],f=h[idx[3]+t];
                if(std::min(std::min(u,v),std::min(r,f))==0.)continue;
                // Vectorize over possible shared word XORs. Row x changes
                // to x XOR s XOR candidate.
                auto X=diff[x],Y=diff[y],Z=diff[z],W=diff[w];
                for(int l=0;l<64;l++){
                    int k=s^l;
                    bill[l]+=std::min(std::min(X[k]*u,Y[k]*v),std::min(Z[k]*r,W[k]*f));
                }
            }
            total+=*std::min_element(bill,bill+64);
        }
        return total;
    }
    // L6 is precisely the row XOR column code on a 4 x 4 grid.
    // Build a maximum-weight spanning tree, then close all nine cycles.
    double grid(int id)const {
        if(id<0||16*id+15>=a)return 0.;
        auto rows=p+id*16;
        auto q=variants+int(gauge[16*id])*a*d*5;
        double cost=0.;
        for(int j=0;j<5*(d-1);j++){
            int ix[16];double wt[16];
            for(int i=0;i<16;i++){
                int k=5*d*rows[i]+j;
                wt[i]=std::min(h[k],h[k+5]);
                int t=i;while(t>0&&wt[i]>wt[ix[t-1]]){ix[t]=ix[t-1];--t;}
                ix[t]=i;
            }
            int label[8]={0,1,2,3,4,5,6,7},val[8]={};
            for(int i:ix){
                int u=i&3,v=4+(i>>2),k=5*d*rows[i]+j;
                if(label[u]!=label[v]){
                    int l=label[v],b=q[k]^q[k+5]^val[u]^val[v];
                    for(int t=0;t<8;t++)if(label[t]==l){label[t]=label[u];val[t]^=b;}
                }else if(paircost){
                    cost+=paircost[(5*rows[i]+j)*64+(val[u]^val[v])];
                }else{
                    // Multi-node proxy. Use the best single-endpoint
                    // repair on each cycle, in the destination gauge.
                    // The subsequent full projection couples both ends.
                    int edit=q[k]^q[k+5]^val[u]^val[v];
                    cost+=std::min(h[k]*diff[q[k]][edit],h[k+5]*diff[q[k+5]][edit]);
                }
            }
        }
        return cost;
    }
    double bill(int id)const{return L==12?four(id):grid(id);}
};
inline void flip(U *x,int j){x[j/64]^=U(1)<<(j%64);}
inline bool bit(const U*x,int j){return (x[j/64]>>(j%64))&1;}
inline void axpy(U * __restrict x,const U * __restrict y,int n){for(int i=0;i<n;i++)x[i]^=y[i];}
struct Obs {int id; double key;};
// Simultaneous information set on the physical B's, not separately
// projected deltas. Star parameterization is equivalent to an adjacent
// chain because all edges share the same affine product code.
struct Project {
    int n,d,m,L,mode,nobs,nvar,stride,common,sub;
    std::vector<U> generator;
    const double *h,*target;
    Project(int rows,int depth,int rank,int low,int form,const uint16_t *f,
            const uint32_t *P,const double *H,const double *T):
        n(rows),d(depth),m(rank),L(low),mode(form),h(H),target(T) {
        nobs=n*d*30;
        common=mode==2?30+n*m:mode==0?n*30:30*(L+1);
        sub=mode==2?(L+1)*m:30+L*m;nvar=common+(d-1)*sub;
        stride=(std::max(nobs,nvar)+63)/64;
        generator.assign(nobs*stride,0);
        for(int i=0;i<n;i++)for(int t=0;t<d;t++)for(int b=0;b<30;b++){
            U *e=&generator[((i*d+t)*30+b)*stride];
            // Prioritize private node pivots, then the common word.
            int off=(d-1)*sub;
            if(mode==2){
                // Arbitrary row-dependent kernel word, one shared syndrome per bank.
                flip(e,off+b);
                for(int r=0;r<m;r++)if(P[r]>>b&1)flip(e,off+30+i*m+r);
                if(t)for(int r=0;r<m;r++)if(P[r]>>b&1){
                    flip(e,0+r);
                    for(int l=0;l<L;l++)if(f[i]>>l&1)flip(e,0+(l+1)*m+r);
                }
                continue;
            }
            if(mode==0)flip(e,off+30*i+b);
            else {
                flip(e,off+b);
                for(int l=0;l<L;l++)if(f[i]>>l&1)flip(e,off+30*(1+l)+b);
            }
            if(t){
                int pos=0;flip(e,pos+b);
                for(int l=0;l<L;l++)if(f[i]>>l&1)
                    for(int r=0;r<m;r++)if(P[r]>>b&1)flip(e,pos+30+l*m+r);
            }
        }
    }
    double run(std::mt19937& rng,int trial,Byte *out,const Byte *initial)const {
        int nw=nobs/6;
        std::vector<Obs> order;order.reserve(nobs);
        std::vector<U> mat(nvar*stride),rep(nvar*stride),row(stride),deps(stride),effects(nobs*stride);
        std::vector<int> rhs(nvar,-1),value(nw),pivot;
        for(int word=0;word<nw;word++){
            double noise=trial?std::exp((double(rng())/4294967296.-.5)*(1.+trial%4)):1.;
            double priority=std::max(h[word],1.e-35)*noise;
            for(int b=5;b>=0;b--){
                double key=std::ldexp(priority,2*b);
                order.push_back({6*word+b,key});
            }
        }
        std::stable_sort(order.begin(),order.end(),[](auto a,auto b){return a.key>b.key;});
        for(auto obs:order){
            int id=obs.id,b=id%6,w=id/6;
            std::copy_n(&generator[id*stride],stride,row.data());
            std::fill(deps.begin(),deps.end(),0);
            int s=0,y=(initial[w]>>b)&1;
            while(s<stride){
                U x=row[s];if(!x){s++;continue;}
                int k=64*s+__builtin_ctzll(x);
                if(rhs[k]>=0){
                    axpy(row.data()+s,&mat[k*stride+s],stride-s);
                    axpy(deps.data(),&rep[k*stride],stride);
                    y^=rhs[k];continue;
                }
                std::copy_n(row.data()+s,stride-s,&mat[k*stride+s]);
                // Greedy choice minimizes distance to a signed completion.
                int base=sx(value[w]);
                int want=b==5?target[w]<-.5:target[w]>base+(1<<b)-.5;
                // The affine term has already been included in y.
                rhs[k]=want^y;y=want;
                int rk=int(pivot.size());pivot.push_back(id);
                flip(deps.data(),rk);
                std::copy_n(deps.data(),stride,&rep[k*stride]);
                std::fill(deps.begin(),deps.end(),0);
                flip(deps.data(),rk);
                break;
            }
            value[w]|=y<<b;
            for(int j=0;j<stride;j++)for(U bits=deps[j];bits;bits&=bits-1){
                int rank=64*j+__builtin_ctzll(bits);
                flip(&effects[rank*stride],id);
            }
        }
        // Keep all non-pivot effects in each move, scoring whole signed
        // words. The incumbent may be a feasible discrete warm start.
        std::vector<std::vector<std::pair<int,int>>> edits(pivot.size());
        for(size_t r=0;r<pivot.size();r++){
            auto &v=edits[r];
            for(int j=0;j<stride;j++)for(U x=effects[r*stride+j];x;x&=x-1){
                int id=64*j+__builtin_ctzll(x),w=id/6;
                if(v.empty()||v.back().first!=w)v.emplace_back(w,0);
                v.back().second|=1<<(id%6);
            }
        }
        for(int it=0;it<10;it++){
            int count=0;
            for(int j=int(pivot.size())-1;j>=0;j--){
                auto &e=edits[j];double delta=0;
                for(auto [i,b]:e){
                    double x=sx(value[i]),y=sx(value[i]^b);
                    delta+=h[i]*(y-x)*(y+x-2*target[i]);
                }
                if(delta<0){
                    count++;for(auto [i,b]:e)value[i]^=b;
                }
            }
            if(!count)break;
        }
        double obj=0;
        for(int i=0;i<nw;i++){
            out[i]=Byte(value[i]);double z=sx(value[i])-target[i];obj+=h[i]*z*z;
        }
        return obj;
    }
};
}
API int perm85(int n,int d,int L,const Byte *variants,const Byte *gauge,const double *h,
               const double *paircost,const int *bounds,int ng,int sweeps,uint32_t seed,int *p,double *history){
    if(n<16||d<2||d>15||(L!=12&&L!=6)||(paircost&&d!=2)||sweeps<0)return 1;
    Perm obj(n,d,L,variants,gauge,h,paircost,p);
    std::mt19937 rng(seed);
    int nb=(n/16)*(L==12?3:1);
    std::vector<double> costs(nb+1);
    for(int k=0;k<nb;k++)costs[k]=obj.bill(k);
    history[0]=std::accumulate(costs.begin(),costs.end(),0.);
    for(int s=0;s<sweeps;s++){
        for(int g=0;g<ng;g++){
            int base=bounds[g],len=bounds[g+1]-base;
            std::vector<int> order(len);
            std::iota(order.begin(),order.end(),base);
            std::shuffle(order.begin(),order.end(),rng);
            for(int i:order){
                int a=obj.id(i);if(a>=nb)a=-1;
                int take=-1;double best=0,ca=0,cb=0;
                for(int j:order){
                    int b=obj.id(j);if(b>=nb)b=-1;
                    if(i==j||(a==b&&(a<0||L==12)))continue;
                    double curr=(a<0?0:costs[a])+(b<0||b==a?0:costs[b]);
                    std::swap(p[i],p[j]);
                    double va=obj.bill(a),vb=b==a?0:obj.bill(b);
                    std::swap(p[i],p[j]);
                    if(curr-va-vb>best+1.e-23){best=curr-va-vb;take=j;ca=va;cb=vb;}
                }
                if(take>=0){
                    int b=obj.id(take);
                    std::swap(p[i],p[take]);if(a>=0)costs[a]=ca;if(b>=0&&b<nb&&b!=a)costs[b]=cb;
                }
            }
        }
        history[s+1]=std::accumulate(costs.begin(),costs.end(),0.);
        if(history[s+1]==history[s]){std::fill(history+s+1,history+sweeps+1,history[s]);break;}
    }
    return 0;
}
API int project85(int n,int d,int m,int L,int mode,const uint16_t *F,const uint32_t *P,
                  const double *h,const double *target,const Byte *initial,int trials,uint32_t seed,
                  Byte *out,double *loss){
    if(n<1||d<2||d>15||m<14||m>30||(L!=12&&L!=6)||trials<1)return 1;
    std::mt19937 rng(seed);
    for(int b=0;b<n;b+=16){
        int len=std::min(n-b,16),k=b*d*5;
        if(false){
            for(int i=0;i<d*5;i++)out[k+i]=int(std::round(target[k+i]))&63;
            loss[b/16]=0;
            for(int i=0;i<d*5;i++){double z=sx(out[k+i])-target[k+i];loss[b/16]+=h[k+i]*z*z;}
            continue;
        }
        Project proj(len,d,m,L,mode,F,P,h+k,target+k);
        std::vector<Byte> x(len*d*5);
        double best=1.e300;
        for(int r=0;r<trials;r++){
            double err=proj.run(rng,r,x.data(),initial?initial+k:nullptr);
            if(err<best){best=err;std::copy(x.begin(),x.end(),out+k);}
        }
        loss[b/16]=best;
    }
    return 0;
}


