// SPDX-License-Identifier: Apache-2.0
#include "givens.cpp"
// Maximize (u' A u)^2 / ((u^2)' B (u^2)) on a discrete rotation tree.
// B is the symmetric indicator of coordinates outside the exact pair span.
// Squared leaf values vary affinely with cos^2 in each binary split.
extern "C" __declspec(dllexport) int masked(int bits,int sweeps,const int *e,
                                const Vec *A,const Vec *B,int *w,Vec *out) {
    double c[128],s[128],d[n];
    int L=1<<bits, edits=0;
    for(int j=0;j<L;j++) { c[j]=cos(2*pi*j/L);s[j]=sin(2*pi*j/L); }
    Vec V[2*n],M[2*n],T[2*n],R[2*n]; int left[n],right[n],ix[n];
    for(int i=0;i<n;i++) {
        V[i]=Vec{};V[i].a[i]=1;T[i]=V[i];M[i]=A[i];R[i]=B[i];
    }
    for(int sw=0;sw<=sweeps;sw++){
        for(int k=0;k<n;k++) ix[k]=k;
        for(int i=n-2;i>=0;i--){
            int p=e[2*i],q=e[2*i+1],x=left[i]=ix[p],y=right[i]=ix[q],t=w[i];
            ix[p]=n+i;
            combine(V[n+i],V[x],V[y],c[t],s[t]);
            combine(M[n+i],M[x],M[y],c[t],s[t]);
            combine(T[n+i],T[x],T[y],c[t]*c[t],s[t]*s[t]);
            combine(R[n+i],R[x],R[y],c[t]*c[t],s[t]*s[t]);
        }
        Vec &v=V[n],&r=M[n],&bq=R[n];
        if(sw==sweeps)break;
        double f=dot(v,r),den=dot(T[n],bq);
        int delta=0; d[0]=1.;
        for(int i=0;i<n-1;i++){
            int p=e[2*i],q=e[2*i+1],x=left[i],y=right[i],t=w[i],best=t;
            double h=d[p];
            if(fabs(h)>1.e-12){
                double a=dot(V[x],M[x]),b=2*dot(V[x],M[y]),g=dot(V[y],M[y]);
                double l=2*dot(V[x],r),m=2*dot(V[y],r);
                Vec tdiff,rdiff;
                combine(tdiff,T[x],T[y],1.,-1.);
                combine(rdiff,R[x],R[y],1.,-1.);
                double k1=2*dot(tdiff,bq),k2=dot(tdiff,rdiff);
                double val=f,bestden=den;
                for(int j=0;j<L;j++){
                    double dx=h*(c[j]-c[t]),dy=h*(s[j]-s[t]);
                    double z=f+dx*(l+a*dx+b*dy)+dy*(m+g*dy);
                    double t2=dx*h*(c[j]+c[t]),wden=den+t2*(k1+t2*k2);
                    if(wden>1.e-6 && z*z*bestden>val*val*wden*(1.+1.e-13)){
                        val=z;best=j;bestden=wden;
                    }
                }
                if(best!=t) {
                    double dx=h*(c[best]-c[t]),dy=h*(s[best]-s[t]),t2=dx*h*(c[best]+c[t]);
                    add(v,V[x],V[y],dx,dy);
                    add(r,M[x],M[y],dx,dy);
                    add(bq,R[x],R[y],t2,-t2);
                    w[i]=best; f=val;den=bestden;delta++;
                }
            }
            d[p]=h*c[best];d[q]=h*s[best];
        }
        edits+=delta;if(!delta)break;
    }
    *out=V[n];return edits;
}
