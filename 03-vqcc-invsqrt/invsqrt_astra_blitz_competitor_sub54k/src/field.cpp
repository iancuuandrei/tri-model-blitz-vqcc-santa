// SPDX-License-Identifier: Apache-2.0
// Integer screening kernel. Keeps one scalar path live.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <array>
using namespace std;
constexpr int MAXX=3133452;
int wrap(int v,int n){int h=1<<(n-1);return ((v+h)&(2*h-1))-h;}
int divi(int z,int d,int t,int f,int mode,int shift,int &low){
    int v=z*(1<<f)+shift, h=(v+2048*d)/(2*d)-1024;
    v-=d*(2*h+1);
    int w=2*h+(v>=0),ref=0;
    for(int j=1;j<18-t-f;j++){
        int s=v<0,a=(d>>(j-1))&1,b=(d>>max(j-2,0))&1;
        if(j==2)ref=s;
        int c=j==1?s:mode==0?(s?a:b):mode==1?a:
           j==2?a:(j<=mode?(s==ref?b:a):a);
        v=wrap(v-(1-2*s)*((d>>j)+c),10-j);w=2*w+(v>=0);
    }
    low=v;return w;
}
int mainword(int d,int u,int &low){
    int v=(1<<27)+u,h=v/(2*d);
    v-=d*(2*h+1);
    int w=2*h+(v>=0),ref=0;
    for(int j=1;j<=7;j++){
        int s=v<0,a=(d>>(j-1))&1,b=(d>>max(j-2,0))&1;
        if(j==2)ref=s;
        int c=j==1?s:j==2?!s:j<=4?(s==ref?b:a):j==5?(a|(s^ref^b)):j==6?a:(d>>7)&1;
        int p=j==7;
        v=wrap(v-(1-2*s)*(((d>>(j+p))+c)<<p),10-j);w=2*w+(v>=0);
    }
    low=v;return w;
}
int curve(int t,int bits,int off,int order=0){
    int a=3072+off;
    int x=(t&4095)^2047;
    for(int i=1;i<=6;i++)for(int j=i+1;j<=13-i;j++)
        if(((x>>(12-i))^(x>>(12-j)))&1){
            a-=1<<(13-i-j);
            if(i+j<13)a-=1<<(12-i-j);
        }
    double v=((t>>(12-bits))+0.5)/(1<<(6+bits));
    a+=lround((1<<27)*(5.0/16*v*v*v+35.0/128*v*v*v*v));
    return (a&~1)|(t&1);
}
int main(int argc,char**argv){
    array<int,4096> C;
    int out=argc>1;
    if(out){
        FILE*f=fopen(argv[1],"rb");if(!f||fread(C.data(),4,4096,f)!=4096)return 2;
        fclose(f);
    }
    for(int run=0;run<(out?1:24);run++){
        int f=out?atoi(argv[2]):4+run/12,ma=out?atoi(argv[3]):(run/4)%3==0?0:(run/4)%3==1?4:8;
        int mb=out?atoi(argv[4]):((run/2)%2==0?0:4),bias=out?atoi(argv[5]):run%2;
        int codes=out?atoi(argv[6]):0;
        if(!out)for(int t=-2048;t<2048;t++)C[t+2048]=curve(t,5,-4);
        double lo=1e9,hi=-1e9,elo=1e9,ehi=-1e9,mu=0;
        int wr=0,under=0,low=0,over=0;
        array<int,6> bad{};
        FILE* file=out?fopen(argv[7],"wb"):nullptr;
        for(int x=1;x<=MAXX;x++){
            int n=x,k=0;while(n<(1<<20)){n*=4;k++;}
            int d=2*(int)sqrt(n>>6)+1;
            int a=divi(n-16*d*d,d,5,f,ma,0,low);
            int p=divi(~a,d,8,1,mb,bias,low);
            p^=(codes>>(max(0,k-7)*2))&3;
            int u=2*p+C[(p>>7)+2048];
            wr+=(u>=524288||u< -524288);
            int y=mainword(d,u,low);
            under+=y<(1<<25);over+=y>=(1<<26);
            double Y=68719476736./sqrt(n);
            double tol=Y/(1<<24);
            double err=y-Y;
            lo=min(lo,err+tol);hi=max(hi,err-tol);mu+=err;
            double e=(u+(1<<27))-Y*d/128;
            elo=min(elo,e);ehi=max(ehi,e);
            for(int j=0;j<6;j++)bad[j]+=abs(err+(j-2)*0.5)>tol;
            if(out){
                int32_t row[3]={p,u,y};
                fwrite(row,4,3,file);
            }
        }
        if(file)fclose(file);
        printf("%d %d %d %d | N=[%.3f %.3f] Y=[%.3f %.3f] mu=%.4f wr=%d,%d,%d fails",f,ma,mb,bias,elo,ehi,lo,hi,mu/MAXX,wr,under,over);
        for(int r:bad)printf(" %d",r);
        printf("\n");fflush(stdout);
    }
    return 0;
}

