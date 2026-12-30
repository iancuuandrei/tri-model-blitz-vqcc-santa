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
extern "C" __declspec(dllexport) double price98(int n,int width,int k,int first,const double* h,const int* order,const double* weights,double omega,double local,double exponent,int stride){
    double total=0.;
    for(int i=0;i<n;i+=(i<76?1:stride)){
        const double* z=h+75*i;
        double v[20],p[20],l[5],r=0.;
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
