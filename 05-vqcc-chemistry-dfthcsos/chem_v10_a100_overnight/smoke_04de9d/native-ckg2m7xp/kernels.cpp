
// bank98.cpp from #144, adapted for Linux by #151
// SPDX-License-Identifier: Apache-2.0
// Conditional local model for a legal displacement at a five-lane XOR transition.
#include <cstdint>
#include <algorithm>
#include <cmath>
extern "C" void conditional98(int n,const uint8_t* in,const double* g,const double* h,float* out,uint8_t* roots) {
    for(int i=0;i<n;++i)for(int j=0;j<5;++j){
        int l=i*10+j,r=l+5;
        int a=((in[l]+32)&63)-32,b=((in[r]+32)&63)-32;
        double f[64],v[64];
        for(int p=0;p<64;++p){
            double x=((p+32)&63)-32-a, y=((p+32)&63)-32-b;
            f[p]=x*(g[l]+h[l]*x);v[p]=y*(g[r]+h[r]*y);
        }
        int offset=(5*i+j)*64;
        double mn=0;
        for(int t=0;t<64;++t){
            int best=0;double val=1e100;
            for(int p=0;p<64;++p){
                double x=f[p]+v[p^t];
                if(x<val){val=x;best=p;}
            }
            mn=std::min(val,mn);
            roots[offset+t]=best;out[offset+t]=float(val);
        }
        for(int t=0;t<64;++t)out[offset+t]=std::max(0.f,out[offset+t]-float(mn));
    }
}

// coset93.cpp from #144, adapted for Linux by #151
// SPDX-License-Identifier: Apache-2.0
// Solve a four-address check conditional on a common 14-bit syndrome.
// Each row has 65536 allowed values. Keep a short list on three rows
// and eliminate the fourth exactly, cycling which row is eliminated.
// Enumeration is bounded and does not prove global optimality.
#include <cstdint>
#include <vector>
#include <algorithm>
#include <numeric>
using namespace std;
using U=uint32_t;
struct Entry{float bill;int index;bool operator<(const Entry &b)const{return bill<b.bill;}};
constexpr int S=65536;
inline float value(U x,const float* f){
    return f[x&63]+f[64+((x>>6)&63)]+f[128+((x>>12)&63)]+f[192+((x>>18)&63)]+f[256+((x>>24)&63)];
}
extern "C" double coset93(int count,int shortlist,const float* price,const U* codes,
        const U* base,U* out){
    vector<float> storage(4*S);
    vector<Entry> values(4*(shortlist+1));
    float incumbent=1.e30f;
    const int quad[3][4]={{0,1,8,9},{2,3,10,11},{4,5,12,13}};
    for(int s=0;s<count;s++){
        float total=0;
        U pick[16]={};
        for(int r:{6,7,14,15}){
            const float* p=price+320*r;float best=1.e30f;U z=0;
            for(int i=0;i<S;i++){
                U x=codes[i]^base[s];
                float t=value(x,p);
                if(t<best){best=t;z=x;}
            }
            total+=best;pick[r]=z;
        }
        for(const auto &q:quad){
            if(total>=incumbent)break;
            float* b[4];Entry* e[4];
            for(int j=0;j<4;j++){
                b[j]=storage.data()+j*S;
                e[j]=values.data()+j*(shortlist+1);
                const float* p=price+320*q[j];
                float* f=b[j];Entry* h=e[j];
                float high=1.e30f;
                for(int i=0;i<S;i++){
                    U x=codes[i]^base[s];float t=value(x,p);
                    f[i]=t;
                    if(i<shortlist){
                        h[i]={t,i};
                        if(i==shortlist-1){make_heap(h,h+shortlist);high=h[0].bill;}
                    }else if(t<high){
                        pop_heap(h,h+shortlist);h[shortlist-1]={t,i};push_heap(h,h+shortlist);
                        high=h[0].bill;
                    }
                }
                sort_heap(h,h+shortlist);
            }
            float best=1.e30f;
            for(int d=0;d<4;d++){
                int a=(d+1)&3,c=(d+2)&3,g=(d+3)&3;
                for(int i=0;i<shortlist;i++){
                    if(e[a][i].bill+e[c][0].bill+e[g][0].bill+e[d][0].bill>=best)break;
                    for(int j=0;j<shortlist;j++){
                        float ij=e[a][i].bill+e[c][j].bill;
                        if(ij+e[g][0].bill+e[d][0].bill>=best)break;
                        int y=e[a][i].index^e[c][j].index;
                        for(int k=0;k<shortlist;k++){
                            float v=ij+e[g][k].bill;
                            if(v+e[d][0].bill>=best)break;
                            int x=y^e[g][k].index;
                            v+=b[d][x];
                            if(v<best){
                                best=v;
                                pick[q[d]]=codes[x]^base[s];pick[q[a]]=codes[e[a][i].index]^base[s];
                                pick[q[c]]=codes[e[c][j].index]^base[s];pick[q[g]]=codes[e[g][k].index]^base[s];
                            }
                        }
                    }
                }
            }
            total+=best;
        }
        if(total<incumbent){incumbent=total;copy_n(pick,16,out);}
    }
    return incumbent;
}

// price98.cpp from #144, adapted for Linux by #151
// SPDX-License-Identifier: Apache-2.0
// Legal-rotation placement for the entire 15-batch grid, including the terminal pairs.
// The geometric costs guide a search only. The physical checks never use these estimates.
#include <algorithm>
#include <cmath>
#include <cstdint>
using namespace std;
static double fill_rate(double* p,int n,double k){
    for (int j=1;j<n;++j){
        double x=p[j]; int i=j;
        while(i>0 && p[i-1]>x){p[i]=p[i-1];--i;}
        p[i]=x;
    }
    int start=0,end=1;
    double sum=2*k+p[0];
    while(true){
        double level=sum/(end-start);
        if(end<n && level>p[end]){sum+=p[end++];continue;}
        if(end>start+1 && level>p[start]+12){sum-=12+p[start++];continue;}
        return exp2(level)*(end-start);
    }
}
extern "C" double price98(int n,int width,int k,int first,const double* h,const int* order,const double* weights,double omega,double local,double exponent,int stride){
    double total=0.;
    for(int i=0;i<n;i+=(i<76?1:stride)){
        const double* z=h+75*i;
        double v[25],p[25],l[5],r=0.;
        for(int j=0;j<width;++j)v[j]=z[order[j]];
        if(k<0){
            double soft=0,large=0;
            for(int j=0;j<5;++j){
                l[j]=min(v[j],v[j+5]);soft+=exp2(l[j]);
                large+=exp2((l[j]+min(v[j]+1.,v[j+5]+1.))*.5);
            }
            if(k==-1)r=omega*(fill_rate(l,5,14.)+2.25*soft);
            else r=local*(.7*fill_rate(l,5,22.)+.3*large*600.);
        }else{
            // Every pair of nodes must meet its relative syndrome. The complete chain
            // also has a total bit requirement after eliminating the common free label.
            for(int a=0;a<width;a+=5)for(int b=a+5;b<width;b+=5){
                int req=!a?first:k;
                for(int j=0;j<5;++j){p[j]=v[a+j];p[5+j]=v[b+j];l[j]=min(p[j],p[5+j]);}
                r=max(r,.64*fill_rate(p,10,req)+.36*fill_rate(l,5,req));
            }
            if(width>10){
                double joint=fill_rate(v,width,k*(width/5-2)+first);
                r=.72*max(r,joint)+.28*joint;
            }
        }
        total+=weights[i]*pow(r,exponent)*(i<76?1:stride);
    }
    return total;
}

// soft144.cpp from #144, adapted for Linux by #151
// SPDX-License-Identifier: Apache-2.0
// Exact, single-thread five-lane minimum cost for the #98 chemistry template.
// Process softly weighted words first. After each full feasible layer,
// skip choices whose independent lower bound already exceeds its worst price.
#include <cstdint>
#include <algorithm>
#include <vector>
#include <cmath>
using namespace std;
extern "C" void five(int n,int k,const uint16_t *lut,const double *cost,double *dst,uint32_t *ans){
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

// tags144.cpp from #144, adapted for Linux by #151
// Astra 96. Exact min-plus pruning on tag retuning.
#include <numeric>
// SPDX-License-Identifier: Apache-2.0
// Deterministic row-wise syndrome elimination. Never materialize A x B x S x S.
#include <cstdint>
#include <limits>
#include <algorithm>
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif
// S is a power of two. Color is the local index of the actual high gauge
// at the destination slot. cost[color][source][node][s]. Min over the free
// initial syndrome, accumulating independent chains in costMatrix.
EXPORT void assign_chains(int n,int m,int S,int start,int stop,
     const float *cost,const int32_t *color,const uint16_t *tags,double *costMatrix){
    double sums[4096];
    for(int i=0;i<n;i++)for(int j=0;j<n;j++){
        const float *p=cost+((size_t)color[j]*n+i)*m*S;
        const uint16_t *lab=tags+j*m;
        std::fill_n(sums,S,0.);
        for(int k=start;k<stop;k++){
            const float *a=p+k*S;
            int b=lab[k];
            for(int t=0;t<S;t++)sums[t]+=a[t^b];
        }
        costMatrix[i*n+j]+=*std::min_element(sums,sums+S);
    }
}
// Output minimum cost per absolute tag on node, allowing the free syndrome
// to move with it. Other labels remain fixed. Prefix labels need not be zero.
EXPORT void tag_costs(int n,int m,int S,int start,int stop,int node,
     const float *cost,const uint16_t *tags,double *out){
    double sums[4096];
    for(int i=0;i<n;i++){
        const float *p=cost+(size_t)i*m*S;
        const uint16_t *lab=tags+i*m;
        std::fill_n(sums,S,0.);
        for(int k=start;k<stop;k++)if(k!=node){
            const float *a=p+k*S;
            int b=lab[k];
            for(int t=0;t<S;t++)sums[t]+=a[t^b];
        }
        const float *a=p+node*S;
        // A sorted lower bound is useful on wide codes. This is the exact min-plus XOR convolution.
        const float mn=*std::min_element(a,a+S);
        int order[4096];
        std::iota(order,order+S,0);
        std::sort(order,order+S,[&](int i,int j){return sums[i]<sums[j];});
        for(int b=0;b<S;b++){
            double best=1.e90;
            for(int j=0;j<S;j++){
                int t=order[j];
                if(sums[t]+double(mn)>=best)break;
                best=std::min(best,sums[t]+a[t^b]);
            }
            out[(size_t)i*S+b]=best;
        }
    }
}


// quad96.cpp from #144, adapted for Linux by #151
// Astra 96: exact per destination label prices, including both slots in one bank.
// SPDX-License-Identifier: Apache-2.0
// Same disjoint matching at every address. Price the L12 parity cycles
// with exact conditional two-word edit costs for one repair row per lane.
// Optional additional bank-specific prices come from a minimum-cost syndrome
// assignment. Unlike an adjacent chain there are no shared endpoint variables.
#include <cstdint>
#include <random>
#include <numeric>
#include <algorithm>
#include <vector>
using namespace std;
extern "C" double quad93(int n,int width,int b,int sweeps,int seed,int *perm,
    const int *d,const float *prices,const float *rank){
    int offsets[3][4]={{0,1,8,9},{2,3,10,11},{4,5,12,13}};
    int id[16]={0,0,1,1,2,2,-1,-1,0,0,1,1,2,2,-1,-1};
    auto group=[&](int i){return id[i%16]<0 || i/16>=n/16 ? -1 : (i/16)*3+id[i%16];};
    auto one=[&](int idx){
        if(idx<0) return 0.;
        auto rows=perm+idx/3*16;
        int *pick=offsets[idx%3];
        int x=rows[pick[0]]*width,y=rows[pick[1]]*width,z=rows[pick[2]]*width,t=rows[pick[3]]*width;
        double r=0;
        for(int j=0;j<width;j++,x++,y++,z++,t++){
            int u=d[x]^d[y]^d[z]^d[t];
            if(u) r+=min(min(prices[64*x+(u^d[x])],prices[64*y+(u^d[y])]),
                          min(prices[64*z+(u^d[z])],prices[64*t+(u^d[t])]));
        }
        return r;
    };
    vector<double> cur(3*(n/16));
    for(int k=0;k<int(cur.size());k++)cur[k]=one(k);
    mt19937 gen(seed);
    vector<int> idx(n);iota(idx.begin(),idx.end(),0);
    for(int sweep=0;sweep<sweeps;sweep++){
        shuffle(idx.begin(),idx.end(),gen);
        int changes=0;
        for(int i:idx){
            int st=i<76?0:76+(i-76)/b*b, end=i<76?76:st+b;
            int a=group(i),take=-1;
            double best=-1e-18;
            for(int j=st;j<end;j++){
                int k=group(j);
                if(i==j||((k==a)&&(!rank)))continue;
                double change=0.;
                if(rank){
                    auto l=rank+i*n,r=rank+j*n;
                    change=double(l[perm[j]])+r[perm[i]]-l[perm[i]]-r[perm[j]];
                }
                swap(perm[i],perm[j]);
                if(a>=0)change+=one(a)-cur[a];
                if(k>=0&&k!=a)change+=one(k)-cur[k];
                swap(perm[i],perm[j]);
                if(change<best){best=change;take=j;}
            }
            if(take>=0){
                swap(perm[i],perm[take]);int k=group(take);
                if(a>=0)cur[a]=one(a);
                if(k>=0)cur[k]=one(k);
                changes++;
            }
        }
        if(!changes)break;
    }
    return accumulate(cur.begin(),cur.end(),0.);
}

// pair96.cpp from #144, adapted for Linux by #151
// SPDX-License-Identifier: Apache-2.0
// Exact paired-row prices. Eliminate the two six-bit endpoints for each lane first.
// With one prescribed syndrome, enumerate two lanes against three with an admissible bound.
#include <cstdint>
#include <algorithm>
#include <vector>
#include <numeric>
using namespace std;
extern "C" int ten(int n,int k,const uint8_t* q,const double *g,const double *h,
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

