// SPDX-License-Identifier: Apache-2.0
// Same rank updates as grouped.greedy / joint_core96.accept.
// Only active submatrix entries are used after each accepted row.
extern "C" __declspec(dllexport) double greedy144(int n,double *m,double *lin,double *extra,
  const double *rho,double alpha,unsigned char *take){
 double *aa=m,*cc=m+n*n,*ad=m+2*n*n,*dd=m+3*n*n,*dr=m+4*n*n;
 double total=0.,s[260],v[260],cross[260],b[260],norm[260],mu[260];
 if(n<1||n>260)return 0.;
 for(int i=0;i<n;++i){mu[i]=cc[i*n+i];norm[i]=dd[i*n+i];}
 for(int z=0;z<n;++z){
    int j=-1;double best=-1.e-16;
    for(int i=0;i<n;++i)if(!take[i]){
        int l=i*n+i;
        double r=ad[l];
        double f=4*lin[i]+2*mu[i]*dr[l]+2*aa[l]*norm[i]+2*r*r+4*mu[i]*r*norm[i]+(mu[i]*mu[i])*(norm[i]*norm[i])+extra[i];
        if(f<best){best=f;j=i;}
    }
    if(j<0)break;
    total+=best;take[j]=1;
    for(int i=0;i<n;++i){
        b[i]=dd[j*n+i];s[i]=ad[j*n+i];v[i]=ad[i*n+j];cross[i]=cc[i*n+j];
        lin[i]+=aa[i*n+j]*b[i]+v[i]*(s[i]+mu[j]*b[i]);
    }
    for(int i=0;i<n;++i)if(i==j||!take[i]){
        int r=i*n;
        for(int l=0;l<n;++l){
            dr[r+l]+=s[i]*b[l]+b[i]*(s[l]+mu[j]*b[l]);
            aa[r+l]+=v[i]*cross[l]+cross[i]*(v[l]+norm[j]*cross[l]);
            ad[r+l]+=cross[i]*b[l];
        }
    }
    for(int i=0;i<n;++i){lin[i]+=cross[i]*dr[j*n+i];if(rho)extra[i]+=2*alpha*rho[j*n+i];}
 }
 return total;
}
