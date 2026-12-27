// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <algorithm>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif
#pragma pack(push,1)
struct Row { uint8_t q,k;int8_t tail,oct;int32_t D,P,U,Y;uint64_t W; };
#pragma pack(pop)
using i64 = int64_t;
using u64 = uint64_t;
constexpr int N=3133452;
static_assert(sizeof(Row)==28);
inline int sx(int v,int n) {int h=1<<(n-1);return ((v+h)&(h*2-1))-h;}
int encode(int D,int d,int m,int b,int bias,int method,int &wrap){
    // Divide a short signed residual by the shifted root with a feedback
    // term. E is the midpoint with m+1 signed fractional bits of D.
    int E=(d<<(m+1))-2*(D>>(17-m))-1;
    int V=D*(1<<b)+bias;
    int sign=D<0, out=-sign;
    for(int j=1;j<=19;j++){
        int r=(m+1)-(9-j)-b;
        int t;
        if(r<=0)t=E<<(-r);
        else {
            int a=(E>>(r-1))&1, q=(E>>r);
            int c=a;
            if(method==1 && r>=2)c=sign? a : ((E>>(r-2))&1);
            if(method==2 && r>=2)c=sign? ((E>>(r-2))&1) : a;
            if(method==3 && r>=2)c=sign;
            if(method==4 && r>=2)c=1-sign;
            if(method==5 && r>=3)c=sign? ((E>>(r-3))&1) : a;
            if(method==6 && r>=3)c=sign? a : ((E>>(r-3))&1);
            t=q+c;
        }
        V += sign?t:-t;
        int z=sx(V,19-j+b);
        if(z!=V)wrap++;V=z;
        sign=V<0;out=2*out+(sign^1);
    }
    return out;
}
inline int mainy(int u,int d){
    int v=(1<<27)+u,h=v/(2*d);
    v-=(2*h+1)*d;
    int y=2*h+(v>=0),ref=0;
    for(int j=1;j<=7;j++){
        int a=(d>>(j-1))&1,b=(d>>std::max(0,j-2))&1;
        int s=v<0;
        if(j==2)ref=s;
        int c=j==1?s:j==2?1-s:j<=4?(s==ref?b:a):j<=6?a:(d>>7)&1;
        int p=j==7;
        v=sx(v-(1-2*s)*(((d>>(j+p))+c)<<p),10-j);
        y=2*y+(v>=0);
    }
    return y;
}
static u64 peak(){
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS p{};
    GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof(p));return p.PeakWorkingSetSize;
#else
    return 0;
#endif
}
int main(int argc,char**argv){
    if(argc!=4)return 2;
    FILE *f=fopen(argv[1],"rb"),*ref=fopen(argv[2],"rb"),*g=fopen(argv[3],"w");
    if(!f||!ref||!g)return 3;
    auto* w=new Row[N];auto* t=new u64[2*N];
    if(fread(w,sizeof(Row),N,f)!=N||fread(t,16,N,ref)!=N)return 4;
    for(int i=0;i<N;i++) if(mainy(w[i].U,2*w[i].q+1)!=w[i].Y)return 6;
    std::fprintf(g,"m,b,bias,method,rows,wraps,bad_range,raw_fails,min_slack,worst_x,minU,maxU,peak_bytes\n");
    for(int m: {6,7,8,9,10,11,12,14,17})for(int b:{1,2,3,4,5}){
        int shift=(1<<b);
        for(int bias: {shift-1,shift,shift+1,shift+shift/4}){
            if(bias==shift+shift/4&&b<3&&bias>shift+1)continue;
            for(int method=0;method<((m>=9&&m<=11&&b<=3)?3:1);method++){
                int bad=0,wraps=0,norange=0,mn=1<<22,mx=-(1<<22);
                i64 low=INT64_MAX;int arg=0;
                for(int i=0;i<N;i++){
                    int d=2*w[i].q+1;
                    int u=encode(w[i].D,d,m,b,bias,method,wraps);
                    mn=std::min(mn,u);mx=std::max(mx,u);
                    int y=mainy(u,d);
                    if(y<1<<25||y>=1<<26)norange++;
                    u64 theta=((u64)y<<(28+w[i].k))+((u64)w[i].oct<<61);
                    i64 e=(i64)(theta-t[2*i]);
                    i64 s=(i64)t[2*i+1]-(e<0?-e:e);
                    bad+=s<0;
                    if(s<low){low=s;arg=i+1;}
                }
                std::fprintf(g,"%d,%d,%d,%d,%d,%d,%d,%d,%lld,%d,%d,%d,%llu\n",m,b,bias,method,N,wraps,norange,bad,(long long)low,arg,mn,mx,(unsigned long long)peak());
                fflush(g);
            }
        }
        printf("m=%d b=%d complete\n",m,b);fflush(stdout);
    }
    fclose(f);fclose(ref);fclose(g);
    delete[] w;delete[] t;
    return 0;
}
