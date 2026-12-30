// SPDX-License-Identifier: Apache-2.0
// #139 respect immutable endpoints. Legal exchange search proxy for syndrome-constrained angular reordering.
// Per row water filling retained in log space. Adds a soft cost of three checkerboards.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>
#include <numeric>
using namespace std;
static double fill(double *d,int n,double bits){
 for(int i=1;i<n;i++){double a=d[i];int j=i;while(j && a<d[j-1]){d[j]=d[j-1];j--;}d[j]=a;}
 double v=d[0]+2*bits;int a=0,b=1;
 while(true){
   double m=v/(b-a);
   if(b<n&&m>d[b])v+=d[b++];
   else if(a+1<b&&m>d[a]+11.5)v-=d[a++]+11.5;
   else return exp2(m)*(b-a);
 }
}
extern "C" __declspec(dllexport) double arrange(int n,int nc,int* spec,int* edges,double* h,int* o,int seed,int steps,double one,double term,double exponent,const int *frozen){
 for(int c=0;c<nc;c++) if(spec[3*c]<0 || spec[3*c+1]>75-spec[3*c]) return 1.e100;
 mt19937 gen(seed);int pos[75],group[75],before[75],used[76];
 fill_n(used,76,-1);fill_n(group,75,-1);
 for(int j=0;j<75;j++){before[j]=used[edges[2*j]];used[edges[2*j]]=used[edges[2*j+1]]=j;pos[o[j]]=j;}
 for(int c=0;c<nc;c++)fill_n(group+spec[c*3],spec[c*3+1],c);
 auto loss=[&](int c,int stride){
   int start=spec[3*c],wid=spec[3*c+1],k=spec[3*c+2];
   double sum=0;
   for(int i=0;i<n;i+=i<76?1:stride){
    double p[75],z[10],f[5],q=0;
    for(int j=0;j<wid;j++)p[j]=h[75*i+o[start+j]];
    for(int j=0;j<wid;j+=5)for(int a=0;a<j;a+=5){
      double penalty=0;
      for(int l=0;l<5;l++){
        f[l]=min(z[l]=p[j+l],z[l+5]=p[a+l]);
        if(k<0)penalty+=exp2(f[l]);
      }
      double both=fill(z,10,abs(k)),lane=fill(f,5,abs(k));
      double v=k<0?term*(.40*both+.60*lane+1.5*penalty):.55*both+.45*lane;
      q=max(q,v);
    }
    if(wid>10){
      double joint=fill(p,wid,k*(wid/5-1));q=.85*max(q,joint)+.15*joint;
    }
    sum+=pow(q,exponent)*(i<76?one:stride);
   }
   return sum;
 };
 double opt=1.e100;
 for(int pass=0;pass<3;pass++){
   int stride=pass==0?11:pass==1?4:1;
   int iter=pass==0?steps:pass==1?steps/2:steps/4;
   double v[15],total=0;int best[75];
   for(int c=0;c<nc;c++)total+=v[c]=loss(c,stride);
   copy_n(o,75,best);opt=total;
   for(int it=0;it<iter;it++){
    int i=1+gen()%74,j=1+gen()%74;if(i==j||frozen[i]||frozen[j])continue;
    int a=group[i],b=group[j];if(a==b&&(a<0||i%5==j%5))continue;
    swap(pos[o[i]],pos[o[j]]);swap(o[i],o[j]);
    bool ok=true;
    for(int l=1;l<75;l++)if(pos[before[l]]>=pos[l]){ok=false;break;}
    if(ok){
      double x=a<0?0:loss(a,stride),y=b<0||a==b?0:loss(b,stride);
      double d=x+y-(a<0?0:v[a])-(b<0||b==a?0:v[b]);
      if(d<0 || generate_canonical<double,30>(gen)<exp(-d/(total*.013*exp(-5.4*it/iter-2*pass)))){
        if(a>=0)v[a]=x;
        if(b>=0&&a!=b)v[b]=y;
        total+=d;if(total<opt){opt=total;copy_n(o,75,best);}continue;
      }
    }
    swap(pos[o[i]],pos[o[j]]);swap(o[i],o[j]);
   }
   copy_n(best,75,o);for(int j=0;j<75;j++)pos[o[j]]=j;
 }
 return opt;
}



