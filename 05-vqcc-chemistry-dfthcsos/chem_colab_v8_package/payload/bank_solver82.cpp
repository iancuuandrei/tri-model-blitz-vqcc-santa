// Colab V8 portable exports
#ifndef _WIN32
#define __declspec(x)
#endif
#include <cstdint>
#include <cmath>
#include <array>
// SPDX-License-Identifier: Apache-2.0
// Whole-word optimization for 5 x 6-bit payloads. Single threaded, no global state.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <limits>
#include <random>
#include <vector>
#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
namespace {
using U=uint32_t;
using Q=uint64_t;
using Bits=std::array<Q,8>;
constexpr double inf=std::numeric_limits<double>::infinity();
constexpr int nbits=480;
inline void toggle(Bits& x,int b){x[b>>6]^=Q(1)<<(b&63);}
inline void add(Bits& x,const Bits& y){for(int j=0;j<8;j++)x[j]^=y[j];}
inline int first(const Bits& x){
    for(int j=0;j<8;j++) if(x[j]) return 64*j+__builtin_ctzll(x[j]);
    return -1;
}
inline int sext(int w){return (w^32)-32;}
struct Fit {
    int p[16];
    U d[16]={};
    double loss=inf;
    Fit(){for(int i=0;i<16;i++)p[i]=i;}
};
struct System {
    Bits a[nbits]{};
    // Each observation is the linear form c_b XOR F_l V P_b.
    System(int L,int m,const uint16_t *f,const U *P){
        for(int i=0;i<16;i++)for(int b=0;b<30;b++){
            Bits &x=a[30*i+b];
            toggle(x,b);
            for(int j=0;j<L;j++)if((f[i]>>j)&1)
                for(int r=0;r<m;r++)if((P[r]>>b)&1)toggle(x,30+j*m+r);
        }
    }
};
struct Order {double key; int i,j,bit;};
struct Bank {
    const System& sys;
    const double *cost;
    const U *prev;
    int n;
    // Whole-word cost of the best completion of every unsigned prefix.
    double tree[16][5][128]{};
    Order order[nbits];
    int count=0;
    Bank(const System& s,const double *c,const U *p,int n_):sys(s),cost(c),prev(p),n(n_){
        for(int i=0;i<n;i++)for(int j=0;j<5;j++){
            auto t=tree[i][j];
            auto v=c+(5*i+j)*64;
            for(int x=0;x<64;x++)t[64+x]=v[x];
            for(int x=63;x;x--)t[x]=std::min(t[2*x],t[2*x+1]);
            int q=1; double last=inf;
            for(int b=5;b>=0;b--){
                q=2*q+(t[2*q+1]<t[2*q]);
                double penalty=t[q^1]-t[q];
                // Keep higher bits first even at signed boundaries.
                last=std::min(last,.65*std::ldexp(t[1]+*std::max_element(v,v+64)-2*t[1],2*b-11)+.35*penalty);
                order[count++]={last,i,j,b};
            }
        }
        std::stable_sort(order,order+count,[](auto x,auto y){return x.key>y.key;});
    }
    inline double price(int row,U delta)const{
        U b=prev[row]^delta;
        double t=0;
        for(int j=0;j<5;j++,b>>=6)t+=tree[row][j][64+(b&63)];
        return t;
    }
    // Greedy information set followed by exact coordinate descent. During
    // elimination r[p] expresses a pivot in the independent observation basis.
    template<bool refine> void project(Fit &v) const {
        Bits mat[nbits],r[nbits],effects[nbits];
        bool used[nbits]={}; int value[nbits],index[16],prefix[16][5];
        int rank=0;
        for(int l=0;l<n;l++){
            v.d[l]=0;index[v.p[l]]=l;
            for(int j=0;j<5;j++)prefix[l][j]=1;
        }
        for(int t=0;t<count;t++){
            auto [key,i,j,b]=order[t];
            int l=index[i],id=30*l+6*j+b;
            Bits x=sys.a[id],s{};
            int a=0;
            for(;;){
                int k=first(x);
                if(k<0)break;
                if(!used[k]){
                    used[k]=true;mat[k]=x;
                    int q=2*prefix[i][j];
                    int want=(tree[i][j][q+1]<tree[i][j][q])^((prev[i]>>(6*j+b))&1);
                    value[k]=a^want;a=want;
                    if constexpr(refine){
                        toggle(s,rank);r[k]=s;s={};toggle(s,rank++);
                    }
                    break;
                }
                add(x,mat[k]);a^=value[k];
                if constexpr(refine)add(s,r[k]);
            }
            if constexpr(refine)effects[id]=s;
            int wordbit=a^((prev[i]>>(6*j+b))&1);
            prefix[i][j]=2*prefix[i][j]+wordbit;
            v.d[l]|=U(a)<<(6*j+b);
        }
        v.loss=0;
        for(int l=0;l<n;l++)v.loss+=price(v.p[l],v.d[l]);
        if constexpr(refine){
            U flip[nbits][16]={};
            for(int id=0;id<count;id++)for(int k=0;k<8;k++)
                for(Q t=effects[id][k];t;t&=t-1)
                    flip[64*k+__builtin_ctzll(t)][id/30]|=U(1)<<(id%30);
            for(int it=0;it<6;it++){
                bool changed=false;
                for(int b=rank-1;b>=0;b--){
                    double f=0.;
                    for(int l=0;l<n && f<v.loss;l++)f+=price(v.p[l],v.d[l]^flip[b][l]);
                    if(f<v.loss){
                        changed=true;v.loss=f;
                        for(int l=0;l<n;l++)v.d[l]^=flip[b][l];
                    }
                }
                if(!changed)break;
            }
        }
    }
    // Exact 2-opt over feasible row swaps with the current legal code fixed.
    bool swaps(Fit &v,const int *group) const{
        bool ok=false;
        for(int step=0;step<24;step++){
            double best=0;int x=0,y=0;
            for(int i=0;i<n;i++)for(int j=0;j<i;j++)if(group[i]==group[j]){
                double g=(price(v.p[i],v.d[i])+price(v.p[j],v.d[j]))-
                         (price(v.p[j],v.d[i])+price(v.p[i],v.d[j]));
                if(g>best){best=g;x=i;y=j;}
            }
            if(best<=0)break;
            std::swap(v.p[x],v.p[y]); ok=true;
        }
        v.loss=0;for(int l=0;l<n;l++)v.loss+=price(v.p[l],v.d[l]);
        return ok;
    }
};
}
// costs have layout [n,5,64]. The C ABI returns zero on success.
// Slots may exchange source rows only within a bank and a supplied group.
API int fit82(int n,int L,int m,const uint16_t *F,const U *P,const U *prev,
              const double *cost,const int *group,int steps,U seed,int *perm,U *out,double *bill){
    if(n<1||m<14||m>30||L<1||L>15||steps<0)return -1;
    System sys(L,m,F,P);
    std::mt19937 gen(seed);
    for(int start=0;start<n;start+=16){
        int len=std::min(n-start,16);
        Bank bank(sys,cost+start*320,prev+start,len);
        const int *g=group+start;
        Fit best;bank.project<true>(best);
        bill[2*(start/16)]=best.loss;
        Fit walk=best;bank.project<false>(walk);
        for(int it=0;it<steps&&len>1;it++){
            Fit t=walk;
            int a=gen()%len,b=gen()%len;
            if(a==b||g[a]!=g[b])continue;
            std::swap(t.p[a],t.p[b]);
            if((it&15)==15){
                for(int i=len-1;i;i--){int j=gen()%(i+1);if(g[i]==g[j])std::swap(t.p[i],t.p[j]);}
            }
            bank.project<false>(t);
            if(t.loss<=walk.loss||((it&63)==63))walk=t;
            if(t.loss<best.loss*1.1){bank.project<true>(t);if(t.loss<best.loss)best=t;}
        }
        if(steps)for(int it=0;it<4;it++){
            Fit t=best;if(!bank.swaps(t,g))break;
            if(t.loss<best.loss)best=t;
            bank.project<true>(t);if(t.loss<best.loss)best=t;
        }
        bill[2*(start/16)+1]=best.loss;
        for(int l=0;l<len;l++){perm[start+l]=start+best.p[l];out[start+l]=best.d[l];}
    }
    return 0;
}
// Exact min-plus trellis over all 64 choices per word. A single block of
// prices can be reused across a complete coupled chain. No radius truncation.
API int prices82(int n,int checks,const uint16_t *lookup,const double *cost,
                 double *prices,U *words){
    if(n<1||checks<0||checks>16)return -1;
    const int S=1<<checks;
    std::vector<double> a(S),b(S);
    std::vector<U> aw(S),bw(S);
    for(int i=0;i<n;i++){
        std::fill(a.begin(),a.end(),inf);a[0]=0;aw[0]=0;
        for(int j=0;j<5;j++){
            auto f=cost+(i*5+j)*64;
            auto p=lookup+j*64;
            std::fill(b.begin(),b.end(),inf);
            // XOR permutation decomposes into contiguous 64-state chunks.
            for(int s=0;s<S;s++)if(a[s]!=inf){
                for(int x=0;x<64;x++){
                    int k=s^p[x];double t=a[s]+f[x];
                    if(t<b[k]){b[k]=t;if(words)bw[k]=aw[s]|(U(x)<<(6*j));}
                }
            }
            std::swap(a,b);std::swap(aw,bw);
        }
        std::copy(a.begin(),a.end(),prices+size_t(i)*S);
        if(words)std::copy(aw.begin(),aw.end(),words+size_t(i)*S);
    }
    return 0;
}
// Compute exact signed-angle costs, including optional displaced targets.
API void angle82(int n,const double *target,const double *weight,double *cost){
    for(int i=0;i<5*n;i++)for(int b=0;b<64;b++){
        double d=sext(b)-target[i];
        cost[i*64+b]=weight[i]*d*d;
    }
}

// Optimize shared-P chains. price[node,row,syndrome] is precomputed by prices82.
// For fixed bank labels the shared syndrome is eliminated exactly. Each label
// update also optimizes the row syndromes, conditional on the other labels.
API int joint82(int n,int depth,int S,int passes,const double *price,
                uint16_t *tags,uint16_t *synd,double *loss){
    if(n<=0||depth<2||depth>15||S<1||S>512||(S&(S-1))||passes<0)return -1;
    auto f=[&](int j,int i){return price+(j*n+i)*S;};
    std::vector<double> sum(16*S),rest(S),obj(S);
    for(int h=0;h*16<n;h++){
        const int base=h*16,m=std::min(n-base,16);
        auto t=tags+h*depth;
        std::fill(sum.begin(),sum.end(),0.);
        for(int j=0;j<depth;j++){
            if(t[j]>=S)return -2;
            for(int i=0;i<m;i++)for(int s=0;s<S;s++)sum[i*S+s]+=f(j,base+i)[s^t[j]];
        }
        for(int r=0;r<passes;r++){
            bool changed=false;
            for(int l=0;l<depth;l++){
                int j=(r&1)?l:depth-1-l;
                std::fill(obj.begin(),obj.end(),0.);
                for(int i=0;i<m;i++){
                    auto a=f(j,base+i);auto z=sum.data()+i*S;
                    for(int s=0;s<S;s++)rest[s]=z[s]-a[s^t[j]];
                    for(int u=0;u<S;u++){
                        double v=inf;
                        for(int s=0;s<S;s++)v=std::min(v,rest[s]+a[s^u]);
                        obj[u]+=v;
                    }
                }
                int next=int(std::min_element(obj.begin(),obj.end())-obj.begin());
                if(obj[next]<obj[t[j]]-1e-20){
                    for(int i=0;i<m;i++){
                        auto a=f(j,base+i);
                        for(int s=0;s<S;s++)sum[i*S+s]+=a[s^next]-a[s^t[j]];
                    }
                    t[j]=next;changed=true;
                }
            }
            if(!changed)break;
        }
        for(int i=0;i<m;i++){
            auto z=sum.data()+i*S;
            int k=int(std::min_element(z,z+S)-z);
            synd[base+i]=k;loss[base+i]=0;
            for(int j=0;j<depth;j++)loss[base+i]+=f(j,base+i)[k^t[j]];
        }
    }
    return 0;
}
