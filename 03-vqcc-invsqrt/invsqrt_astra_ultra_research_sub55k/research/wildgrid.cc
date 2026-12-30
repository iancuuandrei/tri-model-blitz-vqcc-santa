// SPDX-License-Identifier: Apache-2.0
// Joint DIV1/DIV2 screening. Equal adjacent digits or an identical orientation
// lead to no branching. The full 1024 x 128 table is only touched on a failure.
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <vector>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <windows.h>
#include <psapi.h>
using namespace std;
using I=int64_t;using U=uint64_t;
struct State{int v,root,D,org,P;unsigned char k,q;signed char oct,pad;};
static_assert(sizeof(State)==24);
struct Ref{U t,a;};
constexpr int N=3133452,NA=1024,NB=128;
struct Stats{
    int bad=0,lim=0,base=0,fl=0,invalid=0,early=0;
    I worst=0;int first=0;
    void put(int x,I slack,I slb,bool err){
        if(!first||slack<worst)worst=slack,first=x;
        bad+=slack<0;lim+=slack<40000000;
        base+=slb<0;
        fl+=slack<0&&x>255;
        invalid+=err;
        early+=slack<0&&x<=255;
    }
};
static Stats A[NA][NB];int weights[24],H[4096];I delta[33];U price[5][256];
int variant1=0,variant2=0;
inline int sx(int v,int n){int h=1<<(n-1);return ((v+h)&(h*2-1))-h;}
inline int bit(int q,int u,int k){
   int v=(weights[0]&1)^(q&weights[1])^(min(k,7)&weights[2])^(u&weights[3]);
   int d=2*q+1,r=(1<<27)+u-3*d*(1<<17);
   v^=r&weights[4];
   for(int t=16;t>=14;t--){
      int s=-(r>=0);v^=(r^s)&weights[21-t];
      r+=(1+2*s)*(d<<t);
      v^=(r^(s&0x7fffff))&weights[24-t];
   }
   for(int t=13;t;t--){r+=(2*(r<0)-1)*(d<<t);v^=r&weights[24-t];}
   return __builtin_parity(v);
}
inline I slack(int q,int u,int k,int oct,const Ref&r){
   if(u< -524288||u>524287)return -INT64_C(4000000000000000000);
   int d=q*2+1;
   int a=(1<<27)+u,kk=a/(2*d),v=a-(2*kk+1)*d;
   int y=kk*2+(v>=0),ref=0;
   for(int j=1;j<=7;j++){
     int s=v<0;if(j==2)ref=s;
     int a=d>>(j-1)&1,b=d>>max(0,j-2)&1;
     int c=j==1?s:j==2?1-s:j==3?(s==ref?b:a):j<7?a:(d>>7)&1;
     int p=j==7;
     v=sx(v+(s*2-1)*(((d>>(j+p))+c)<<p),10-j);y=2*y+(v>=0);
   }
   if((y>>25)!=1)return -INT64_C(4000000000000000000);
   U w=U(y)<<k;
   for(int j=0;j<k;j++){
      int p=(j&~3)+((j-k)&3);
      if(k==9&&j==4)p=3;
      if(k==9&&j==8)p=23;
      w|=U((y>>p)&1)<<j;
   }
   int z=min(k,7);
   w=(w&~1ULL)|((y^z^(z>>1))&1);
   U v0=(U(oct)<<61)+(w<<28)+price[0][w&255]+price[1][w>>8&255]+price[2][w>>16&255]+price[3][w>>24&255]+price[4][(w>>32)&1];
   I err=I(v0-r.t);return I(r.a)-abs(err);
}
struct Leaf{int val,cared,bits;};
struct Word{I smax,s;bool err;};
struct Group{int D,n;Leaf b[128];};
static Group grp[1024];static Word W[1<<19];static int sg[1<<19]={};
static int gidx=0;
State u;Ref rr;int x;
long long visits=0,words=0,classes=0,tries=0,pairs=0;
I base_min=INT64_MAX;int base_worst=0;
inline void track(int P){
    assert(P>=-262144&&P<=262143);int i=P&524287;if(sg[i]==x)return;
    sg[i]=x;
    int a=2*P+H[(P>>7)+2048];int b=bit(u.q,a,u.k);
    I s0=slack(u.q,a,u.k,u.oct,rr),s1=slack(u.q,a^1,u.k,u.oct,rr);
    bool err=(a^P)<0||a< -524288||a>524287||P==253056||P==253057||P==253184||P==253312||s0< -INT64_C(3000000000000000000)||s1< -INT64_C(3000000000000000000);
    W[i]={max(s0,s1),b?s1:s0,err};
    words++;
}
void branch2(Group&g,int j,int v,int P,int care,int bits){
    for(;j<=18;j++){
        int s=v<0,t=j-10,d=2*u.q+1;
        int a=d>>(t-1)&1,b=d>>(t-2)&1;
        int c=s?a:b;
        int alt=variant2==0?a:variant2==1?b:variant2==2?s:variant2==3?1-s:variant2==4?(a^b^s):variant2==5?(a^s):variant2==6?(b^s^1):a;
        int w=1<<(j-12);
        if(c!=alt){
            int z=sx(v+(2*s-1)*((d>>t)+alt),20-j);
            branch2(g,j+1,z,2*P+(z>=0),care|w,bits|w);
            care|=w;
        }
        v=sx(v+(2*s-1)*((d>>t)+c),20-j);
        P=2*P+(v>=0);
    }
    track(P);
    g.b[g.n++]={P,care,bits};tries++;
}
Group& get(int D){
    for(int j=0;j<gidx;j++)if(grp[j].D==D)return grp[j];
    assert(gidx<1024);
    Group&g=grp[gidx++];g.D=D;g.n=0;
    int d=u.q*2+1,v=D*2,P=-(D<0),s=0;
    for(int j=1;j<=11;j++){
        s=(v<0);
        int a=j<=9?d<<(10-j):j==10?2*(u.q+s):2*((d>>2)+(u.q&1));
        v=sx(v+(2*s-1)*a,20-j);P=2*P+(v>=0);
    }
    v+=s^(u.q&1);
    branch2(g,12,v,P,0,0);
    return g;
}
void branch1(int j,int v,int D,int care,int bits){
    int r=u.root,t=1-(r>>1&1);
    for(;j<=17;j++){
        int s=v<0,p=j-4;
        int a=r>>(p-1)&1,b=r>>(p-2)&1;
        int c=(j==17||s!=t)?a:b;
        int alt=variant1==0?a:variant1==1?b:variant1==2?s:variant1==3?1-s:variant1==4?(a^b^s):variant1==5?(a^s^t):variant1==6?(b^s^t^1):a;
        if(j!=17&&c!=alt&&x!=4){
            int z=sx(v+(2*s-1)*((r>>p)+alt),20-j);int w=1<<(j-7);
            branch1(j+1,z,2*D+(z<0),care|w,bits|w);care|=w;
        }
        v=sx(v+(2*s-1)*((r>>p)+c),20-j);
        D=2*D+(v<0);
    }
    visits++;
    D=x==4?u.D:(D^max(0,int(u.k)-7));if(!bits)assert(u.D==D);
    auto&g=get(D);classes++;
    for(int j=0;j<g.n;j++){
        Leaf a=g.b[j];Word z=W[a.val&524287];
        if(!bits&&!a.bits){
           assert(a.val==u.P&&!z.err);
           if(z.s<base_min)base_min=z.s,base_worst=x;
        }
        if(z.smax>=40000000&&z.s>=0&&!z.err)continue;
        int mask=((NA-1)^care),mask2=((NB-1)^a.cared);
        int i=mask;
        for(;;){
           int l=mask2;
           for(;;){
             A[i|bits][l|a.bits].put(x,z.smax,z.s,z.err);pairs++;
             if(!l)break;l=(l-1)&mask2;
           }
           if(!i)break;i=(i-1)&mask;
        }
    }
}
int main(int argc,char**argv){
    assert(argc>=5);
    variant1=atoi(argv[2]);variant2=atoi(argv[3]);
    FILE*cfg=fopen(argv[1],"rb");assert(cfg);
    assert(fread(delta,8,33,cfg)==33&&fread(H,4,4096,cfg)==4096&&fread(weights,4,24,cfg)==24);fclose(cfg);
    for(int i=0;i<33;i++)for(int j=0;j<256;j++)if(j>>(i%8)&1)price[i/8][j]+=U(delta[i]);
    FILE*data=fopen("scratch/fz65.bin","rb"),*ref=fopen("scratch/targets.u64","rb");assert(data&&ref);
    auto out=fopen(argv[4],"w");assert(out);
    uint64_t ng=0;
    for(x=1;x<=N;x++){
        assert(fread(&u,sizeof(u),1,data)==1&&fread(&rr,sizeof(rr),1,ref)==1);
        int r=u.root;gidx=0;
        int ext=(((r>>1^r>>3)&1)<<1)+((r>>1^r>>2)&1);
        branch1(7,u.v+ext,-((r>>6)&1)*64+(~r&63),0,0);
        ng+=gidx;
        if(x%500000==0)printf("progress %d %.3fs\n",x,clock()/double(CLOCKS_PER_SEC)),fflush(stdout);
    }
    fprintf(out,"div1,div2,n1,n2,bad,lim40,applied,non_small,early,invalid,worst,first\n");
    for(int a=0;a<NA;a++)for(int b=0;b<NB;b++){
      Stats&v=A[a][b];fprintf(out,"%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%lld,%d\n",a,b,__builtin_popcount(a),__builtin_popcount(b),v.bad,v.lim,v.base,v.fl,v.early,v.invalid,(long long)v.worst,v.first);
    }
    fclose(out);PROCESS_MEMORY_COUNTERS p{};GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof(p));
    printf("grid %d x %d D classes %llu branches %lld P leaves %lld exact words %lld flagged combinations %lld base_min %lld x %d peak %llu s %.2f\n",NA,NB,(unsigned long long)ng,visits,tries,words,pairs,(long long)base_min,base_worst,(unsigned long long)p.PeakWorkingSetSize,clock()/double(CLOCKS_PER_SEC));
    return 0;
}
