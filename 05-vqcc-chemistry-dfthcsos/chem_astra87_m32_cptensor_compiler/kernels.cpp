// SPDX-License-Identifier: Apache-2.0
// Single-threaded binary tensor projection. Cost tables are indexed by the
// physical XOR (7-bit) or by its low 6 bits on a fixed sign chart.
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <vector>
#include <limits>
using namespace std;
using B=uint8_t;
using U=uint32_t;
#define ENTRY extern "C" __declspec(dllexport)
static inline double dist(int d,int s){
    if(s==128)d=((d+64)&127)-64;
    return double(d*d);
}
static inline int coord(int t,int s){return s==64?((t+32)&63)-32:t;}
ENTRY void prices(int n,int s,const B* x,const B* y,const double* h,const double* k,float* p) {
    for(int i=0;i<n;++i,p+=s){
        float a[128],b[128];
        for(int j=0;j<s;++j){
            a[j]=float(h[i]*dist(coord(j,s)-coord(x[i],s),s));
            b[j]=float(k[i]*dist(coord(j,s)-coord(y[i],s),s));
            p[j]=numeric_limits<float>::max();
        }
        for(int j=0;j<s;++j)
            for(int d=0;d<s;++d)p[d]=min(p[d],a[j]+b[d^j]);
    }
}
// Exact minimizer of the common endpoint word with all XOR transitions fixed.
// fixed[5] indicates invariant low bits (zero for ordinary CP).
ENTRY void common(int n,int t,int s,const B* x,const double* h,const B* delta,const B* fixed,B* out){
    for(int a=0;a<n;++a)for(int j=0;j<5;++j){
        double cost[128]={};
        int acc=0;
        for(int b=0;b<t;++b){
            if(b)acc^=delta[((b-1)*n+a)*5+j];
            int i=(a*t+b)*5+j;
            int target=coord(x[i],s);
            for(int v=0;v<s;++v)cost[v]+=h[i]*dist(coord(v^acc,s)-target,s);
        }
        int base=0; double best=1e100;
        int mask=fixed[j];
        for(int v=x[a*t*5+j]&mask;v<s;v+=mask+1) if(cost[v]<best)best=cost[v],base=v;
        for(int b=0;b<t;++b){
            if(b)base^=delta[((b-1)*n+a)*5+j];
            out[(a*t+b)*5+j]=base;
        }
    }
}
static inline int arg(const double* sums,int s,int step=1){
    int best=0;
    for(int i=step;i<s;i+=step)if(sums[i]<sums[best])best=i;
    return best;
}
static inline void addcost(double* sums,const float* price,int d,int s){
    for(int u=0;u<s;++u)sums[u]+=price[d^u];
}
// Per-bank block coordinate descent for the M16 product code.
// A 30-bit mask per coefficient selects independent binary digits.
ENTRY void product(int n,int L,const B* feat,const U* masks,const float* p,B* out,B* coeff,int iters){
    for(int a=0;a<n;a+=16)for(int j=0;j<5;++j){
        int size=min(16,n-a);
        int val[16]={};
        for(int it=0;it<iters;++it)for(int k=0;k<=L;++k){
            int f=it%2?L-k:k;
            int m=(masks[f]>>(6*j))&63;
            if(!m)continue;
            double sums[64]={};
            for(int r=0;r<size;++r)if(feat[16*f+r])
                addcost(sums,p+((a+r)*5+j)*64,val[r],64);
            int z=arg(sums,64,64-m);
            coeff[((a/16)*(L+1)+f)*5+j]^=z;
            for(int r=0;r<size;++r)if(feat[16*f+r])val[r]^=z;
        }
        for(int r=0;r<size;++r)out[(a+r)*5+j]=val[r];
    }
}
static inline U lowmax(const double* sums,int L,const U* features,const int* labels){
    if(L==31){
        U v=0;
        for(int i=0;i<32;++i)if(sums[i]>0)v|=U(1)<<i;
        return v;
    }
    // A Walsh transform minimizes over the whole selected linear space.
    double buf[4096];int size=1<<L;
    fill(buf,buf+size,0.);
    for(int r=0;r<32;++r)buf[labels[r]]+=sums[r];
    for(int d=1;d<size;d*=2)for(int a=0;a<size;a+=2*d)
        for(int i=a;i<a+d;++i){
            double x=buf[i],y=buf[i+d];buf[i]=x+y;buf[i+d]=x-y;
        }
    int z=arg(buf,size);
    U v=0;
    for(int k=0;k<L;++k)if((z>>k)&1)v^=features[k];
    return v;
}
struct Op{uint64_t u; U v; B w[5];};
ENTRY int greedy(int n,int s,int L,int R,int rounds,const U* feat,const int* lidx,const float* p,B* high,B* low,B* out,uint64_t* us,U* vs,B* ws){
    int H=(n+31)/32;
    int labels[32]={};
    if(L!=31)for(int i=0;i<32;++i)for(int k=0;k<L;++k)labels[i]|=((feat[k]>>i)&1)<<k;
    vector<Op> ops(R);
    auto apply=[&](const Op& z){
        for(int a=0;a<n;++a)if((z.u>>(a/32)&1)&&(z.v>>lidx[a]&1)){
            for(int j=0;j<5;++j)out[5*a+j]^=z.w[j];
        }
    };
    auto offsets=[&](){
        for(int h=0;h<H;++h)for(int j=0;j<5;++j){
            double sums[128]={};
            for(int a=h*32;a<min(n,32*h+32);++a)
                addcost(sums,p+(a*5+j)*s,out[a*5+j],s);
            int z=arg(sums,s);
            high[h*5+j]^=z;
            for(int a=h*32;a<min(n,32*h+32);++a)out[a*5+j]^=z;
        }
        int t=L==31?32:L;
        for(int k=0;k<t;++k){
            U mask=L==31?(U(1)<<k):feat[k];
            for(int j=0;j<5;++j){
                double sums[128]={};
                for(int a=0;a<n;++a)if((mask>>lidx[a])&1)
                    addcost(sums,p+(a*5+j)*s,out[a*5+j],s);
                int z=arg(sums,s);
                for(int i=0;i<32;++i)if(mask>>i&1)low[i*5+j]^=z;
                for(int a=0;a<n;++a)if(mask>>lidx[a]&1)out[a*5+j]^=z;
            }
        }
    };
    vector<double> gain(n);
    auto polish=[&](Op z,int repeat){
        for(int it=0;it<repeat;++it){
            fill(gain.begin(),gain.end(),0.);
            for(int j=0;j<5;++j)if(z.w[j])for(int a=0;a<n;++a){
                int i=a*5+j;
                gain[a]+=double(p[i*s+out[i]])-p[i*s+(out[i]^z.w[j])];
            }
            double col[32]={};
            for(int a=0;a<n;++a)if(z.u>>(a/32)&1)col[lidx[a]]+=gain[a];
            z.v=lowmax(col,L,feat,labels);
            z.u=0;
            for(int h=0;h<H;++h){
                double g=0;
                for(int a=h*32;a<min(n,h*32+32);++a)if(z.v>>lidx[a]&1)g+=gain[a];
                if(g>0)z.u|=uint64_t(1)<<h;
            }
            if(!z.u)break;
            for(int j=0;j<5;++j){
                double sums[128]={};
                for(int a=0;a<n;++a)if((z.u>>(a/32)&1)&&(z.v>>lidx[a]&1))
                    addcost(sums,p+(5*a+j)*s,out[5*a+j],s);
                z.w[j]=arg(sums,s);
            }
        }
        return z;
    };
    offsets();
    vector<B> skip(n*5);
    int used=0;
    for(int t=0;t<R;++t){
        Op z={};
        for(int attempt=0;attempt<24;++attempt){
            int loc=-1;float top=0;
            for(int i=0;i<5*n;++i)if(!skip[i]&&p[i*s+out[i]]>top)top=p[i*s+out[i]],loc=i;
            if(loc<0)break;
            const float* b=p+loc*s;
            z={};z.u=uint64_t(1)<<(loc/160);
            z.w[loc%5]=out[loc]^(min_element(b,b+s)-b);
            z=polish(z,2);
            if(z.u)break;
            skip[loc]=1;
        }
        if(!z.u)break;
        ops[t]=z;apply(z);used++;
    }
    for(int it=0;it<rounds;++it){
        offsets();
        for(int k=0;k<used;++k){
            Op &z=ops[(it&1)?k:used-1-k];
            apply(z);z=polish(z,1);apply(z);
        }
    }
    for(int i=0;i<used;++i){
        us[i]=ops[i].u;vs[i]=ops[i].v;
        for(int j=0;j<5;++j)ws[5*i+j]=ops[i].w[j];
    }
    return used;
}
