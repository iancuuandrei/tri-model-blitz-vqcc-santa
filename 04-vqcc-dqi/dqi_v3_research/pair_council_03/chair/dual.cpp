// SPDX-License-Identifier: Apache-2.0
// Isolated classical value reference, one reversible-interface check. No verifier linkage.
#include <cstdint>
#include <algorithm>
#include <cstring>
namespace {
using F=uint16_t;
using I=int64_t;
struct Poly{F a[72]{}; F& operator[](int i){return a[i];} F operator[](int i)const{return i<0?0:a[i];}};
F lg[4096],ex[8192],si[4096],rt[4096];
F mul(F a,F b){return a&&b?ex[lg[a]+lg[b]]:0;}
void init(){
    unsigned x=1;
    for(int i=0;i<4095;++i){
        lg[x]=F(i); ex[i]=ex[i+4095]=F(x);
        x=(x<<1)^((x&2048)?0x1053:0);
    }
    for(int i=1;i<4096;++i){si[i]=ex[4095-lg[i]];rt[mul(F(i),F(i))]=F(i);}
}
int deg(const Poly &p,int i=70){while(i>=0&&!p[i])--i;return i;}
F val(const Poly &p,int hi,F x){F y=0;for(int i=hi;i>=0;--i)y=mul(x,y)^p[i];return y;}
F deriv(const Poly &p,int k,F x){
    F y=0; x=mul(x,x); for(int i=(k-1)|1;i>0;i-=2)y=mul(x,y)^p[i];return y;
}
void addm(F* s,int n,F x,F g){
    if(!x)return;
    for(int i=0;i<n;++i){s[i]^=g;g=mul(g,x);}
}
struct State{Poly D,B,U,R; int k=0,peak_jump=0,steps=0;};
bool solve(const F *s,int n,State &out){
    Poly r[2],d[2],U;
    r[0][n]=1; d[1][0]=1;
    for(int i=0;i<n;++i)r[1][n-1-i]=s[i];
    int p=0,c=1,drp=n,drc=deg(r[c],n-1),dp=-1,dc=0;
    while(drc>=n/2){
        const int jump=drp-drc;
        out.steps++; out.peak_jump=std::max(out.peak_jump,jump);
        if(jump<=0 || dc+jump>n/2)return false;
        const F inv=si[r[c][drc]];
        for(int j=jump;j>=0;--j){
            const F q=mul(inv,r[p][drc+j]);
            if(!q) continue;
            for(int i=0;i<=drc;++i)r[p][i+j]^=mul(q,r[c][i]);
            for(int i=0;i<=dc;++i)d[p][i+j]^=mul(q,d[c][i]);
            if(j&1)for(int i=0;i<=dc;++i)U[i+(j>>1)]^=mul(rt[q],d[c][i]);
        }
        if(deg(r[p],drp)>=drc)return false;
        drp=drc;drc=deg(r[p],drp-1);
        dp=dc;dc+=jump;std::swap(p,c);
    }
    if(drc>=dc||deg(d[c],n/2)!=dc||deg(d[p],n/2)!=dp||deg(U,n/2)>=dc)return false;
    const F lead=d[c][dc],il=si[lead];out.k=dc;out.U=U;
    for(int i=0;i<=dc;++i){
        out.D[i]=mul(d[c][i],il);out.B[i]=mul(d[p][i],lead);
        out.R[i]=mul(r[c][i],il);
    }
    return out.D[dc]==1 && out.D[0]!=0;
}
// Validate U^2 as the derivative of D*B, and U at every root in the original sample.
// This function is called only after the forward and return outputs have been fixed.
bool audit(const State &w,const F *x,const F *g,int slots){
    for(int t=0;t<w.k;++t){
        F v=0;
        for(int i=std::max(0,2*t+2-w.k);i<=std::min(w.k,2*t+1);++i)
            v^=mul(w.D[i],w.B[2*t+1-i]);
        if(v!=mul(w.U[t],w.U[t]))return false;
    }
    for(int i=slots-w.k;i<slots;++i){
        F a=x[i],h=val(w.U,w.k-1,a);
        if(!a || !h || mul(mul(h,h),g[i])!=1 || val(w.D,w.k,a))return false;
        if(mul(deriv(w.D,w.k,a),val(w.B,w.k-1,a))!=mul(h,h))return false;
    }
    return true;
}
bool forward(const F *s,F *z,State &w,int &scan){
    if(!solve(s,70,w))return false;
    std::copy(s,s+66,z);std::fill(z+66,z+70,F(0));
    int need=std::max(0,w.k-33);scan=0;
    // CPU reference to the canonical choice. No charge or coherent access assumed.
    for(int j=1;need && j<4096;++j){
        ++scan; F a=F(j);
        if(val(w.D,w.k,a))continue;
        F h=val(w.U,w.k-1,a);
        if(!h)return false;
        F g=si[mul(h,h)];
        addm(z,66,a,g);z[64+2*need]=a;z[65+2*need]=g;--need;
    }
    return !need;
}
// Uses only [66 residual words,b,v,a,u]. No original syndrome, rank, roots or coefficients.
bool back(const F *z,F *s,State &w,F *top){
    if(!solve(z,66,w))return false;
    std::copy(z,z+66,s);
    for(int i=0;i<4;i++){
        top[i]=w.k-1-i<0?0:w.R[w.k-1-i];
        if(i<3)top[4+i]=w.k-1-i<0?0:w.D[w.k-1-i];
        F v=top[i];
        for(int j=1;j<=i;++j)v^=mul(top[3+j],s[66+i-j]);
        s[66+i]=v;
    }
    addm(s,70,z[66],z[67]);addm(s,70,z[68],z[69]);
    return true;
}
bool reduce(const State &old,const State &now){
    Poly u=old.U,d=old.D;
    for(int i=old.k;i>=now.k;--i){
        const F cu=u[i],cd=d[i];
        for(int j=0;j<=now.k;++j){
            u[i-now.k+j]^=mul(cu,now.D[j]);d[i-now.k+j]^=mul(cd,now.D[j]);
        }
    }
    return std::memcmp(&now.U,&u,sizeof(Poly))==0 && deg(d)<0;
}
} // namespace
extern "C" __declspec(dllexport) int dual(int count, const F *rows,F *tops,F *results,F *ss,F *zz,I *stats){
    init();
    for(int n=0;n<count;++n){
        const F *x=rows+70*n,*g=x+35;
        F *s=ss+70*n,*z=zz+70*n,*top=tops+n*7;
        F rev[70]{},check[70]{};
        std::fill(s,s+70,F(0));int k=0;
        for(int i=0;i<35;++i){addm(s,70,x[i],g[i]);k+=(x[i]!=0);}
        int scan=0; State w,f;
        auto fail=[&](int code){stats[19]=n;return code;};
        if(!forward(s,z,w,scan))return fail(1);
        if(!back(z,rev,f,top))return fail(2);
        if(k!=w.k||f.k!=std::min(33,k))return fail(3);
        if(z[68]!=x[0]||z[69]!=g[0]||z[66]!=x[1]||z[67]!=g[1])return fail(4);
        for(int i=2;i<35;++i)addm(check,70,x[i],g[i]);
        if(!std::equal(z,z+66,check))return fail(5);
        if(!std::equal(s,s+70,rev))return fail(6);
        if(!audit(w,x,g,35)||!audit(f,x+2,g+2,33))return fail(7);
        if(!reduce(w,f))return fail(8);
        std::copy(check+66,check+70,results+4*n);
        stats[std::max(0,k-33)]++;stats[3]+=k;stats[4]+=f.k;
        stats[5]+=(w.peak_jump>1);stats[6]=std::max<I>(stats[6],w.peak_jump);
        stats[7]+=(f.peak_jump>1);stats[8]=std::max<I>(stats[8],f.peak_jump);
        stats[9]+=scan;stats[10]=std::max<I>(stats[10],scan);
        stats[11]+=w.steps;stats[12]+=f.steps;
    }
    return 0;
}
