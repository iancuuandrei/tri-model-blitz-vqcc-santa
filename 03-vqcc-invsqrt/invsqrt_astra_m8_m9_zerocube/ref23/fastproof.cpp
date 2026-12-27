// SPDX-License-Identifier: Apache-2.0
#include "sieve.cpp"
extern "C" {
void bounds(int* q,int* p,int* u,int* y,int* r,int m,int L,int* out,unsigned char* tables,ll* mask,ll* err,ll* tol,ll* delta,ll bias,ll* metrics,double* ratio){
 ll margin=1ll<<61,worst=0,fails=0;
 *ratio=0;
 for(int k=0;k<5;k++){out[k*2]=1<<30;out[k*2+1]=-(1<<30);}
 for(int i=0;i<N;i++){
  int d=q[i],x=p[i]*2,z=u[i],C=z-x,carry=(z>>L)-(x>>L);
  int vals[]={p[i],u[i],y[i],C,carry};
  for(int j=0;j<5;j++){out[2*j]=std::min(out[2*j],vals[j]);out[2*j+1]=std::max(out[2*j+1],vals[j]);}
  ll v=err[i]+bias,w=mask[i];
  for(int j=0;j<33;j++)if(w>>j&1)v+=delta[j];
  if(tol[i]-std::abs(v)<margin){margin=tol[i]-std::abs(v);worst=i+1;}
  if(std::abs(v)>tol[i])fails++;
  *ratio=std::max(*ratio,double(std::abs(v))/tol[i]);
  int R=(1<<27)+u[i],prev=0;
  for(int j=25;j>=18;j--){
   int s=R<0,nxt=R-(1-2*s)*(d<<(j-m));
   if(j>=24&&s)fails++;
   if(j<=23)for(int W=22;W<=25&&W<=j+3;W++){
    int key=((d-1)&((2<<m)-1))|((R>>(W-1))&1);
    auto a=tables+((W-22)*18+(23-j)*3)*256;
    a[key]|=1<<(s^prev);
    a[key+256]|=1<<s;
    if(j+3==W)a[512+(key&~1)+((nxt>>(W-1))&1)]|=1<<s;
   }
   prev=s;R=nxt;
  }
 }
 metrics[0]=margin;metrics[1]=worst;metrics[2]=fails;
}
void liftproof(int L,int first,int last,int b,int* terms,int* pred,int A,int B,int s,int post,int* result){
 int lo=1<<30,hi=-(1<<30),n=0;
 for(int p=first;p<=last;p+=2){
    int u=p+terms[p>>L];if(u< -(1<<(b-1))||u>=(1<<(b-1)))continue;
    int X=(post?u:p)>>B;
    int V=(u>>(A-s))-(p>>A)*(1<<s)-pred[X];
    lo=std::min(lo,V);hi=std::max(hi,V);
    n++;
 }
 result[0]=n;result[1]=lo;result[2]=hi;
}
}
