// SPDX-License-Identifier: Apache-2.0
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
using I=int64_t;
using U=uint64_t;
constexpr I MAX_X=3133452;
inline I sx(I x,int bits){I m=I(1)<<(bits-1);return ((x+m)&(2*m-1))-m;}
inline I scale(I x,int sh){
    if(sh>=0)return x<<sh;
    return (x+(I(1)<<(-1-sh)))>>(-sh);
}
inline int norm(I x){return (std::countl_zero((U)x)-42)/2;}
inline I extra(I n,int a,int f,int mode) {
    I B=((n>>(a+1))*2+1)<<a, t=n-B;
    if(mode==0)return 0;
    if(mode==1)return ((t*t<<f)+n/2)/n;
    if(mode==2)return I(1)<<(f-5); // a=8
    I mag=(t^(t>>31)), v=mag>>(a-3);
    if(mode==3)return (n>>21)?0:scale(1+2*(v>=4)+4*(v>=6),f-5);
    if(mode==4)return (n>>21)?0:scale(1+2*(v>=4)+2*(v>=6)+2*((v==7)&&!(n>>19&1)),f-5);
    if(mode==5)return (n>>21)?0:scale(1+2*(v>=4)+2*(v>=6),f-5);
    if(mode==6)return scale(1+2*(v>=4)+4*((v>=6)&&!(n>>21)),f-5);
    if(mode==7)return scale(1+2*(v>=4)+2*((v>=6)&&!(n>>21))+2*((v==7)&&!(n>>21)&&!(n>>19&1)),f-5);
    if(mode==8){
        I l=mag>>(a-5), avg=(l*2+1)<<(a-6), u=(n>>17<<17)+(1<<16);
        return (n>>21 && l==31 && (n>>17)==31)?0:((avg*avg<<f)+(u>>1))/u;
    }
    return 0;
}
// The root register contains the 1 and h decisions. The optional last
// half ulp is kept explicitly in the division's input.
inline I root(I Z,int f,int h,int method=0,I* residual=nullptr){
    I q=1,r=Z-(I(1536)*1536<<f);
    for(int j=0;j<h;j++){
        I b=(r>=0);
        q=q*2+b;
        if(j+1<h){
            int p=8-j;
            I step=(4*q+(b?1:3)); // q = 2*q_old + b; actual 8*q_old+4+(2b-1)
            I add=scale(step,2*p+f);
            if(method==1 && 2*p+f<0) add=(step>>(-2*p-f));
            r=sx(r+(b?-add:add),21+f-j);
        }
    }
    if(residual)*residual=r;
    return q;
}
// Nonrestoring division of q*2^(10-h) by D*2^a with leading 2^-11 known.
// In the loop the half-step representation is (1 + y/2^l + 2^-l-1)*2^-11.
inline I bm(I q,I D,int a,int h,int g,int l,int method=0,I low=-1){
    int H=h+g;
    I r=(q<<g)+(low>=0?low:(g?(I(1)<<(g-1)):0));
    int sh=H+a-22;
    r=sx(r-(D<<(sh+1))-(D<<sh),H+1);
    I y=1;
    for(int j=0;j<l;j++){
        I b=(r>=0); y=y*2+b;
        if(j+1<l){
            int p=sh-j-1;
            I add=scale(D,p);
            if(method==1 && p<0) add=D>>-p;
            r=sx(r+(b?-add:add),H-j);
        }
    }
    return y;
}
inline I reflect(I x,int a,int f,int h,int g,int l,int mode,int rm=0,int dm=0) {
    int k=norm(x); I n=x<<(2*k);
    I D=(n>>(a+1))*2+1;
    I z=(((D<<(a+1))-n)<<f)+extra(n,a,f,mode);
    I rr=0,q=root(z,f,h,rm,&rr);
    I low=-1;
    if(dm>=2){
        int w=22+f-h;
        if(g>w)abort();
        low=((rr&((1LL<<w)-1))>> (w-g)) ^ (dm-2);
        if(low>=(1LL<<g))abort();
    }
    I y=bm(q,D,a,h,g,l,dm,low);
    return (y<<(25-l+k))&((1LL<<36)-1);
}
#ifndef LIBRARY_ONLY
#include <bit>
int main(int argc,char**argv){
    if(argc!=9){std::fprintf(stderr,"kernel a f h g l mode rm dm\n");return 2;}
    int a=atoi(argv[1]),f=atoi(argv[2]),h=atoi(argv[3]),g=atoi(argv[4]),l=atoi(argv[5]),mode=atoi(argv[6]),rm=atoi(argv[7]),dm=atoi(argv[8]);
    std::vector<I> w(MAX_X);double worst=0,lo=1e30,hi=-1e30;I at=0,bad=0;
    for(I i=1;i<=MAX_X;i++){
        I y=reflect(i,a,f,h,g,l,mode,rm,dm);
        w[i-1]=y;
        double e=((double(y)/(1LL<<36)+(i==1&&y<(1LL<<35)))*std::sqrt(double(i))-1.0)*(1<<24);
        if(std::abs(e)>worst){at=i;worst=std::abs(e);}
        lo=std::min(e,lo);hi=std::max(e,hi);
        bad+=(std::abs(e)>1);
    }
    printf("a=%d f=%d h=%d g=%d l=%d mode=%d rm=%d dm=%d   worst=%g @%lld bad=%lld lo=%.6f hi=%.6f\n",a,f,h,g,l,mode,rm,dm,worst,(long long)at,(long long)bad,lo,hi);
    if(auto path=getenv("OUTWORD")){
        FILE* file=fopen(path,"wb"); if(!file)return 3;
        fwrite(w.data(),8,w.size(),file);fclose(file);
    }
}
#endif
