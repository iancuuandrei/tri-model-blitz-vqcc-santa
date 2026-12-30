// SPDX-License-Identifier: Apache-2.0
// Isolated F_4096 word identities, not a reversible circuit. No input files.
#include <cstdint>
#include <cassert>
#include <algorithm>
namespace {
using u=uint16_t;
using i64=uint64_t;
static u expv[8192],lg[4096],rt[4096],sq[4096],inv[4096];
constexpr int size=144;
struct poly {
    u p[size]{};
    u& operator[](int i){assert(i>=0 && i<size);return p[i];}
    u operator[](int i)const{assert(i>=0 && i<size);return p[i];}
    int degree() const {for(int i=size-1;i>=0;--i)if(p[i])return i;return -1;}
};
inline u mul(int x,int y){return x&&y?expv[lg[x]+lg[y]]:0;}
void init(){
    int v=1;
    for(int i=0;i<4095;++i){
        expv[i]=expv[i+4095]=v;lg[v]=i;v<<=1;
        if(v&4096)v^=0x1053;
    }
    assert(v==1);
    for(int i=1;i<4096;++i){
        sq[i]=mul(i,i);inv[i]=expv[4095-lg[i]];
        rt[i]=expv[(lg[i]*2048)%4095];
        assert(mul(rt[i],rt[i])==i && mul(i,inv[i])==1);
    }
}
u eval(const poly& f,int deg,u x){u v=0;for(int j=deg;j>=0;--j)v=mul(v,x)^f[j];return v;}
void add_scaled(poly& y,const poly& a,u c,int d,int j0=0){
    if(!c)return;
    const auto tab=expv+lg[c];
    for(int j=0;j<=d;++j)if(a[j])y[j+j0]^=tab[lg[a[j]]];
}
poly product(const poly& a,const poly& b){
    int da=a.degree(),db=b.degree();assert(da+db<size);
    poly v;for(int k=0;k<=da;++k)add_scaled(v,b,a[k],db,k);
    return v;
}
poly divide(poly& x,const poly& f){
    int d=f.degree();assert(d>=0);
    int iq=inv[f[d]];poly q;
    for(int j=x.degree();j>=d;--j){
        u v=mul(x[j],iq);q[j-d]=v;
        add_scaled(x,f,v,d,j-d);
    }
    return q;
}
poly common(poly f,poly g){
    while(g.degree()>=0){divide(f,g);std::swap(f,g);}
    return f;
}
poly roots(const poly& c){
    // Z is squarefree. gcd(C,X^4096+X) selects exactly its rational roots.
    if(c.degree()<1){poly o;o[0]=1;return o;}
    poly x;x[1]=1;
    for(int k=0;k<12;++k){
        poly y;int dx=x.degree();for(int j=0;j<=dx;++j)y[2*j]=sq[x[j]];
        divide(y,c);x=y;
    }
    x[1]^=1;return common(c,x);
}
int nonzero(const poly& g){assert(g.degree()>=0);return g.degree()-(g[0]==0);}
bool eq(const poly&a,const poly&b){return std::equal(a.p,a.p+size,b.p);}
void calc(const u* xs,const u* es,const u* mask,int k,bool brute,u* obs){
    assert(k>=0&&k<=35);
    poly D,T,W,N,Z,H,S;
    D[0]=1;
    u target=0;
    for(int j=0;j<k;++j){
        u x=xs[j],g=mul(es[j],x);assert(g);
        target^=__builtin_parity(es[j]&mask[j]);
        u dx=eval(D,j,x);assert(dx);
        add_scaled(T,D,mul(inv[dx],rt[x]^eval(T,j-1,x)),j);
        add_scaled(W,D,mul(inv[dx],g^eval(W,j-1,x)),j);
        for(int i=j;i>=0;--i){
            N[i]=(i?N[i-1]:0)^mul(x,N[i])^mul(g,D[i]);
        }
        for(int i=j+1;i>=0;--i)D[i]=(i?D[i-1]:0)^mul(x,D[i]);
        for(int i=0;i<70;++i){S[i]^=g;g=mul(g,x);}
    }
    Z[1]=1;
    for(int i=0;i<k;++i)Z[2*i]=sq[T[i]];
    int dz=Z.degree();assert(dz>=1&&dz<=68&&Z[1]==1);
    for(int i=3;i<=dz;i+=2)assert(!Z[i]);
    poly rem=Z;poly C=divide(rem,D);
    assert(rem.degree()<0&&C.degree()==dz-k);
    for(int j=1;j<=dz;++j)
        for(int i=0;i<j;++i)H[j-1-i]^=mul(Z[j],S[i]);
    assert(eq(H,product(C,N)));
    // A second factorization of H, in terms of odd and even section correlations.
    poly E,O,H2;H2[0]=S[0];
    for(int j=1;j<k;++j)for(int a=0;a<j;++a){
        E[a]^=mul(T[j],rt[S[2*(j-a)-1]]);
        O[a]^=mul(T[j],rt[S[2*(j-a)-2]]);
    }
    for(int j=0;j<k;++j){H2[2*j]^=sq[E[j]];H2[2*j+1]^=sq[O[j]];}
    assert(eq(H,H2));
    int actual=0;
    for(int j=0;j<k;++j){
        u x=xs[j],h=eval(H,dz-1,x);
        assert(eval(Z,dz,x)==0 && h==mul(es[j],x) && eval(W,k-1,x)==h && eval(C,dz-k,x)!=0);
        actual^=__builtin_parity(mul(h,inv[x])&mask[j]);
    }
    assert(target==actual);
    poly ex=roots(C);
    int more=nonzero(ex),bad=more-nonzero(common(ex,W));
    assert(bad>=0 && bad<=more);
    if(brute){
        int n=0,f=0;
        for(int x=1;x<4096;++x)if(!eval(Z,dz,x)){
            int g=0;for(int i=0;i<k;++i)if(xs[i]==x)g=mul(x,es[i]);
            assert(eval(H,dz-1,x)==g);
            if(!g){++n;if(eval(W,k-1,x))++f;}
        }
        assert(n==more && f==bad);
    }
    // Algebraic selector. This loop is a classical oracle for evaluating the hypothesis.
    // It is not assumed to be available for free in a coherent computation.
    int t=0;
    for(;t<4096;++t){
        if(t==0){if(!more)break;continue;}
        poly Ct=C;add_scaled(Ct,D,sq[t],k);
        if(!nonzero(roots(Ct)))break;
    }
    assert(t<4096);
    poly Tt=T;add_scaled(Tt,D,t,k);
    for(int j=0;j<k;++j)assert(eval(Tt,k,xs[j])==rt[xs[j]] && eval(W,k-1,xs[j])==mul(xs[j],es[j]));
    obs[7]=t;
    if(brute){
        bool forbidden[4096]{};int n=0,rcount=0;
        for(int x=1;x<4096;++x){
            u Dv=eval(D,k,x);
            if(!Dv){++rcount;continue;}
            u off=mul(inv[Dv],rt[x]^eval(T,k-1,x));
            if(!forbidden[off]){forbidden[off]=true;++n;}
            assert(eval(Tt,k,x)!=rt[x]);
        }
        assert(rcount==k && 4096-n>=k+1 && !forbidden[t]);
        for(int a=0;a<t;++a)assert(forbidden[a]);
        obs[8]=4096-n;
    }
    obs[0]=k;obs[1]=dz;obs[2]=more;obs[3]=bad;obs[4]=target;
    obs[5]=(Z[0]==0);obs[6]=H.degree()+1;
}
}
extern "C" __declspec(dllexport) void trials(int n,const u* weights,const u* xs,const u* es,const u* masks,u* output,int brute){
    init();
    for(int j=0;j<n;++j)calc(xs+j*35,es+j*35,masks+j*35,weights[j],j<brute,output+j*9);
}
