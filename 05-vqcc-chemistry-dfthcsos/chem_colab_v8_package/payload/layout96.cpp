// Colab V8 portable exports
#ifndef _WIN32
#define __declspec(x)
#endif
#include <cstdint>
#include <cmath>
#include <array>
// SPDX-License-Identifier: Apache-2.0
// Local surrogate for the price of changing k parity bits across two or three nodes.
// h is log2 stiffness. A coordinate can contribute at most six payload bits.
// The rate surrogate is used only to order commuting rotations.
#include <algorithm>
#include <cmath>
#include <cstdint>
static inline double rate(double *z,int n,int k){
    for(int j=1;j<n;j++){
        double t=z[j];int l=j;
        while(l>0&&z[l-1]>t){z[l]=z[l-1];--l;}z[l]=t;
    }
    int start=0,end=1;
    double sum=2.*k+z[0];
    while(true){
        double level=sum/(end-start);
        if(end<n && level>z[end]){sum+=z[end++];continue;}
        if(start+1<end && level>z[start]+12){sum-=12+z[start++];continue;}
        return std::exp2(level)*(end-start);
    }
}
static inline double paircost(const double* h,int k){
    double p[10],lane[5];
    for(int j=0;j<10;j++)p[j]=h[j];
    for(int j=0;j<5;j++)lane[j]=std::min(h[j],h[5+j]);
    return .75*rate(p,10,k)+.25*rate(lane,5,k);
}
extern "C" __declspec(dllexport) double price96(int n,int width,int k,const double* h,const int* order,const double* weights){
    double out=0;
    for(int i=0;i<n;i++){
        double vals[15];
        for(int j=0;j<width;j++)vals[j]=h[75*i+order[j]];
        double cost=paircost(vals,k);
        if(width==15){
            double other=paircost(vals+5,k);
            double diff[10];
            for(int j=0;j<5;j++){diff[j]=vals[j];diff[j+5]=vals[j+10];}
            double third=paircost(diff,k);
            double joint=rate(vals,15,2*k);
            cost=.8*std::max(joint,std::max({cost,other,third}))+.2*joint;
        }
        out+=weights[i]*std::pow(cost,.73);
    }
    return out;
}
