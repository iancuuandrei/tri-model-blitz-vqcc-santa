// SPDX-License-Identifier: Apache-2.0
// Controlled-denominator residual. No calls to DIV1, DIV2, FIVE or LIFT.
#define main fused_survey_main
#include "fused.cc"
#undef main
#include <cmath>
struct Point {
    int delta,den,d,k;
};
int main(int argc,char**argv){
    if(argc!=3)return 1;
    auto* a=new Point[N];
    auto* ref=new u64[2*N];
    FILE*f=fopen(argv[1],"rb");if(!f||fread(ref,16,N,f)!=N)return 2;fclose(f);
    for(int x=1;x<=N;x++){
        int n=x,k=0;while(n<(1<<20)){n<<=2;k++;}
        int q=(int)std::sqrt((double)n)/8;
        if(64*q*q>n||64*(q+1)*(q+1)<=n)return 3;
        int d=q*2+1;int r=n-16*d*d;
        a[x-1]={r,4*n-r,d,k};
    }
    FILE*g=fopen(argv[2],"w");if(!g)return 4;
    fprintf(g,"g,b,bias,mode,wrap,range,minU,maxU,failures,margin,worst_margin_x,peak_bytes\n");
    for(int g1:{0,1,2,3,4,6})for(int b:{5,6,7,8,9,10}){
        for(int mode=0;mode<=2;mode++)for(int bias:{-1,0,1}){
            if(mode && (g1>2||bias!=-1))continue;
            int err=0,wrap=0,bad=0,mn=1<<27,mx=-(1<<27);i64 low=INT64_MAX;int idx=-1;
            for(int i=0;i<N;i++){
                auto [r,D,d,k]=a[i];int den;
                if(mode==0)den=(D+((1<<(6-g1))>>1))>>(6-g1);
                else {
                    int n=(D+r)>>2;
                    den=(n>>(4-g1))-(r>>(6-g1));
                    if(mode==2)den+=(r>>(5-g1)&1)?-1:0;
                }
                int v=-r*(1<<b)+bias;int s=v<0,u=-s;
                for(int j=1;j<=19;j++){
                    int sh=3+g1+j-b;
                    int ad=sh>0? (den+(1<<(sh-1)))>>sh : den<<(-sh);
                    v+=s?ad:-ad;
                    int t=sx(v,16+b-j);wrap+=(v!=t);v=t;
                    s=v<0;u=2*u+1-s;
                }
                mn=std::min(mn,u);mx=std::max(mx,u);
                int y=mainy(u,d);
                bad+=(y<33554432||y>=67108864);
                i64 e=(u64(y)<<(28+k))-ref[2*i];
                i64 slack=i64(ref[2*i+1])-std::abs(e);
                if(slack<low){low=slack;idx=i+1;}
                err+=slack<0;
            }
            fprintf(g,"%d,%d,%d,%d,%d,%d,%d,%d,%d,%lld,%d,%llu\n",g1,b,bias,mode,wrap,bad,mn,mx,err,(long long)low,idx,(unsigned long long)peak());
            fflush(g);
        }
        printf("g=%d b=%d complete\n",g1,b);fflush(stdout);
    }
    fclose(g);delete[]a;delete[]ref;
}
