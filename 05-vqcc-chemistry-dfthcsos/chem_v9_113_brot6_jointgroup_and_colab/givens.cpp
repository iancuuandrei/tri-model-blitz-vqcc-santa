// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <algorithm>
constexpr int n=76;
constexpr double pi=3.14159265358979323846;
struct Vec { double a[n]; };
static inline double dot(const Vec&x,const Vec&y) {
    double d=0;
    for(int k=0;k<n;k++) d+=x.a[k]*y.a[k];
    return d;
}
static inline void combine(Vec&v,const Vec&x,const Vec&y,double a,double b){
    for(int k=0;k<n;k++) v.a[k]=x.a[k]*a+y.a[k]*b;
}
static inline void add(Vec&v,const Vec&x,const Vec&y,double a,double b){
    for(int k=0;k<n;k++) v.a[k]+=x.a[k]*a+y.a[k]*b;
}
// At each split a unit vector has form v = outside + h(cos(t) x + sin(t) y).
// x,y are unchanged by earlier splits in a root-to-leaf sweep.
// Optimize |v'Av| or v'Av + b'v exactly over all allowed words.
extern "C" __declspec(dllexport) int optimize(int bits,int sweeps,int absolute,
    const int *e, const Vec *A, const Vec *linear, const Vec *target, int *w, Vec *out) {
    double c[128],s[128],d[n];
    int L=1<<bits, edits=0;
    for(int j=0;j<L;j++) { c[j]=cos(2*pi*j/L);s[j]=sin(2*pi*j/L); }
    if(target) {
        std::copy(target->a,target->a+n,d);
        for(int i=n-2;i>=0;i--) {
            int p=e[2*i],q=e[2*i+1];
            int t=(int)llround(atan2(d[q],d[p])*L/(2*pi))&(L/2-1);
            w[i]=t;d[p]=d[p]*c[t]+d[q]*s[t];
        }
    }
    Vec V[2*n],M[2*n]; int left[n],right[n],ix[n];
    for(int i=0;i<n;i++) {
        V[i]=Vec{};V[i].a[i]=1;
        if(A) M[i]=A[i];
    }
    for(int sw=0;sw<=sweeps;sw++){
        for(int k=0;k<n;k++) ix[k]=k;
        for(int i=n-2;i>=0;i--){
            int p=e[2*i],q=e[2*i+1],x=left[i]=ix[p],y=right[i]=ix[q],t=w[i];
            ix[p]=n+i;
            combine(V[n+i],V[x],V[y],c[t],s[t]);
            if(A)combine(M[n+i],M[x],M[y],c[t],s[t]);
        }
        Vec &v=V[n],&r=M[n];
        if(sw==sweeps) break;
        double f=dot(v,r)+(linear?dot(v,*linear):0);
        int delta=0;
        d[0]=1.;
        for(int i=0;i<n-1;i++){
            int p=e[2*i],q=e[2*i+1],x=left[i],y=right[i],t=w[i],best=t;
            double h=d[p];
            if(fabs(h)>1.e-14){
                double a=dot(V[x],M[x]),b=2*dot(V[x],M[y]),g=dot(V[y],M[y]);
                double l=2*dot(V[x],r)+(linear?dot(V[x],*linear):0);
                double m=2*dot(V[y],r)+(linear?dot(V[y],*linear):0);
                double val=f;
                for(int j=0;j<L;j++){
                    double dx=h*(c[j]-c[t]),dy=h*(s[j]-s[t]);
                    double z=f+dx*(l+a*dx+b*dy)+dy*(m+g*dy);
                    if((absolute?fabs(z):z)>(absolute?fabs(val):val)+1e-15*fabs(f)){
                        val=z;best=j;
                    }
                }
                if(best!=t) {
                    double dx=h*(c[best]-c[t]),dy=h*(s[best]-s[t]);
                    add(v,V[x],V[y],dx,dy);
                    add(r,M[x],M[y],dx,dy);
                    w[i]=best; f=val; delta++;
                }
            }
            d[p]=h*c[best];d[q]=h*s[best];
        }
        edits+=delta;if(!delta)break;
    }
    *out=V[n];return edits;
}
