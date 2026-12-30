// SPDX-License-Identifier: Apache-2.0
// Integer feasibility of every local correction within 12 ticks of a given H(T).
// Tick here means one numerator integer. All reported margins are uint64 angular ticks.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cassert>
#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <climits>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif
using namespace std;using I=int64_t;using U=uint64_t;
#pragma pack(push,1)
struct DD {int q,k,D,P;int8_t oct;};
struct CR {uint8_t q,k;int8_t tail,oct;int D,P,U0,Y;U W;};
struct Hit {I margin=INT64_MAX;int worst=0,bad=0;void add(I m,int x){bad+=m<0;if(m<margin)margin=m,worst=x;}};
#pragma pack(pop)
constexpr int N=3133452;
struct Ref {U t,s;};
inline int sx(int v,int n) {int h=1<<(n-1);return ((v+h)&(h*2-1))-h;}
int mode,bs,tail,fifth,style;
int h0[4096];I delta[33];U price[5][256];
int mainword(int q,int u,int &vr){
    int d=q*2+1;
    int a=(1<<bs)+u,kk=a/(2*d),v=a-(2*kk+1)*d;
    int y=kk*2+(v>=0),ref=0;
    for(int j=1;j<=tail;j++){
        int s=v<0;if(j==2)ref=s;
        int A=(d>>(j-1))&1,B=(d>>max(0,j-2))&1;
        int c=j==1?s:j==2?1-s:j<=4?(s==ref?B:A):j==5&&fifth?(A|(s^ref^B)):j<7?A:(d>>7)&1;
        int p=j==7&&tail==7;
        v=sx(v+(s*2-1)*(((d>>(j+p))+c)<<p),10-j);y=2*y+(v>=0);
    }
    vr=v;return y;
}
U form(int y,int k){
    U a=U(y)<<k;
    if(style==2)return a;
    for(int j=0;j<k;j++){
        int p=(j&~3)+((j-k)&3);
        if(k==9&&j==4)p=3;
        if(k==9&&j==8)p=bs+tail-11;
        a|=U((y>>p)&1)<<j;
    }
    int z=min(k,7);
    return style==1?((a&~1ULL)|((y^z^(z>>1))&1)):(a^((k>>1)&1));
}
inline I margin(int q,int u,int k,int oct,Ref r){
    if(u<-(1<<(bs-8))||u>=(1<<(bs-8)))return -INT64_C(9000000000000000000);
    int v=0,y=mainword(q,u,v);
    if((y>>(bs+tail-9))!=1)return -INT64_C(9000000000000000000);
    U w=form(y,k),a=(U(oct)<<61)+(w<<(62-bs-tail));
    a+=price[0][w&255]+price[1][w>>8&255]+price[2][w>>16&255]+price[3][w>>24&255]+price[4][(w>>32)&1];
    I err=I(a-r.t);
    return I(r.s)-(err<0?-err:err);
}
const int border=12;
Hit grid[4096][2*border+1];
int main(int argc,char**argv){
    assert(argc==10);
    mode=atoi(argv[1]);bs=atoi(argv[2]);tail=atoi(argv[3]);fifth=atoi(argv[4]);style=atoi(argv[5]);int first=atoi(argv[6]);
    auto angles=fopen(argv[7],"rb");assert(angles);assert(33==fread(delta,8,33,angles));assert(4096==fread(h0,4,4096,angles));fclose(angles);
    for(int n=0;n<33;n++)for(int j=0;j<256;j++)if(j>>(n%8)&1)price[n/8][j]+=U(delta[n]);
    auto data=fopen(argv[8],"rb"),ref=fopen("scratch/targets.u64","rb");assert(data&&ref);
    constexpr int width=8192;
    static Ref refs[width];static DD drows[width];static CR crows[width];
    int visits=0;
    for(int a=0;a<N;a+=width){
        int n=min(width,N-a);assert(int(fread(refs,sizeof(Ref),n,ref))==n);
        if(mode)assert(int(fread(drows,sizeof(DD),n,data))==n);
        else assert(int(fread(crows,sizeof(CR),n,data))==n);
        for(int i=0;i<n;++i){
            int x=a+i+1;if(x<first)continue;
            int k,q,p,oct;
            if(mode)k=drows[i].k,q=drows[i].q,p=drows[i].P,oct=drows[i].oct;
            else k=crows[i].k,q=crows[i].q,p=crows[i].P,oct=crows[i].oct;
            int t=(p>>7)+2048;
            int z=((2*p+h0[t])>>(27-bs));
            for(int j=-border;j<=border;j++)grid[t][j+border].add(margin(q,z+j,k,oct,refs[i]),x);
            visits++;
        }
    }
    assert(visits==N-first+1);fclose(ref);fclose(data);
    auto out=fopen(argv[9],"wb");assert(out);assert(fwrite(grid,1,sizeof(grid),out)==sizeof(grid));fclose(out);
    printf("visits %d entries %d",visits,visits*25);
    #ifdef _WIN32
    PROCESS_MEMORY_COUNTERS mem;GetProcessMemoryInfo(GetCurrentProcess(),&mem,sizeof(mem));
    printf(" peak_bytes %llu",(unsigned long long)mem.PeakWorkingSetSize);
    #endif
    printf("\n");
}
