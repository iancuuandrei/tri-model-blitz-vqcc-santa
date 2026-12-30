// SPDX-License-Identifier: Apache-2.0
// Local optimization of common controlled transposition words for supported shifts.
// Evaluate all subwords by pairing left and right states. Only numeric data is output.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <algorithm>
#include <cmath>
#include <vector>
#include <array>
#include <cstring>
#include <cassert>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif
using namespace std;
using u=uint64_t;
struct RNG{
    u s;
    inline unsigned operator()(){s^=s<<13;s^=s>>7;s^=s<<17;return s>>24;}
    inline int r(int n){return (u((*this)())*n)>>32;}
    inline double f(){return (double((*this)())+.5)/4294967296.;}
} rng;
int L,N,K;
using word=array<uint8_t,18>;
struct Test{
    int miss=0,bad=0,unreach=0;
    int mask[12]={},fault[12]={},closecount[12]={};
    double bonus=0;
    double f(double bw,double uw,double sw)const{return miss+bad*bw+unreach*uw-bonus*sw;}
    void log(word w){
        printf("errors %d bad %d unreachable %d bonus %.2f steps",miss,bad,unreach,bonus);
        for(int i=0;i<N;i++)printf(" %x",int(w[i]));
        printf(" masks");
        for(int j=1;j<=K;j++)printf(" %x",mask[j]);
        printf(" faults");for(int j=1;j<=K;j++)printf(" %d",fault[j]);printf("\n");fflush(stdout);
    }
};
static u lefts[2048],rights[2048];
static double bonuses[4096];
constexpr u init=0x0fedcba9876543210ULL;
inline int dig(u w,int i){return (w>>(4*i))&15;}
inline u sw(u w,int ab){
    int a=(ab>>4)*4,b=(ab&15)*4;
    u d=((w>>a)^(w>>b))&15;
    return w^(d<<a)^(d<<b);
}
inline u inv(u v){u a=0;for(int j=1;j<L;j++)a|=u(j)<<(4*dig(v,j));return a;}
inline int backwards(int m,int b){
    int r=0;for(int j=0;j<b;j++)r=r*2+((m>>j)&1);return r;
}
void halves(const word&w,u*A,int b,bool rev){
    A[0]=init;
    for(int j=0;j<b;j++){
        int g=w[rev?N-1-j:j];
        int n=(1<<j);
        for(int h=0;h<n;h++)A[h+n]=sw(A[h],g);
    }
}
Test eval(const word&w,int first_shift=1){
    Test y;
    int b=6,a=N-b; if(a>10){a=10;b=N-a;}
    assert(a<=10&&b<=6&&b>=1);
    halves(w,lefts,a,0);halves(w,rights,b,1);
    // mask i,p gives the reverse states where output token i lies in position p.
    u match[12][12]={};
    for(int r=0;r<(1<<b);r++){
        u q=rights[r];
        for(int p=0;p<L;p++,q>>=4)match[q&15][p]|=1ULL<<r;
    }
    unsigned cols[12]={};
    for(int m=0;m<(1<<a);m++){
        u x=lefts[m];lefts[m]=inv(x);
        for(int j=0;j<L;j++,x>>=4)cols[x&15]|=1<<j;
    }
    for(int k=first_shift;k<=K;k++){
        int n=L-k;
        // Put single-token impossibilities aside. For other tokens try
        // increasingly many misses, with exact matches usually tested first.
        int lost=0,ws=0,active[12],num=0;
        for(int i=0;i<n;i++){
            int t=i+k;unsigned d=0;
            for(int j=0;j<L;j++)if(match[t][j])d|=1<<j;
            unsigned c=cols[i]&d;
            if(!c)lost++;
            else active[num++]=i;
        }
        y.unreach+=lost;
        int best=num,at=0,count=0;
        if(!num)count=1;
        for(int m=0;m<(1<<a)&&num;m++){
            u x=lefts[m];
            u alive=~0ULL,s0=~0ULL,s1=0,s2=0,s3=0;
            int missing=0;u more[12]={~0ULL};
            if(best<=3){
                int j=0;
                for(;j<num;j++){
                    int i=active[j];u g=match[i+k][dig(x,i)];
                    if(best==0){s0&=g;if(!s0)break;}
                    else{
                        if(best==3)s3=(s3&g)|s2;
                        if(best>=2)s2=(s2&g)|s1;
                        s1=(s1&g)|s0;s0&=g;
                        if(!(s0|s1|s2|s3))break;
                    }
                }
                if(j<num)continue;
                missing=s0?0:s1?1:s2?2:3;
                alive=s0?s0:s1?s1:s2?s2:s3;
            }else{
                for(int j=0;j<num;j++){
                    int i=active[j];u g=match[i+k][dig(x,i)];
                    for(int h=min(j+1,best);h>0;--h)more[h]=(more[h]&g)|more[h-1];
                    more[0]&=g;
                }
                while(missing<=best&&!more[missing])missing++;
                if(missing>best)continue;
                alive=more[missing];
            }
            if(missing<best)count=0,best=missing;
            if(!count)at=m|(backwards(__builtin_ctzll(alive),b)<<a);
            count+=__builtin_popcountll(alive);
        }
        int errors=best+lost;
        y.bad+=errors>0;y.miss+=errors;y.fault[k]=errors;
        y.bonus+=bonuses[min(count,4095)];
        y.mask[k]=at;y.closecount[k]=count;
    }
    return y;
}
int edge(int i,int j){if(i>j)swap(i,j);return i*16+j;}
int randomedge(){
    int i=rng.r(L),j=rng.r(L-1);if(j>=i)j++;
    return edge(i,j);
}
void mutate(word&w,int kind=-1){
    int i=rng.r(N),j=rng.r(N-1);if(j>=i)j++;
    int e=w[i],a=e>>4,b=e&15;
    int z=kind<0?rng.r(100):kind;
    if(z<23){
        int c=rng.r(2)?a:b;
        int d=rng.r(L-1);if(d>=c)d++;
        w[i]=edge(c,d);
    }else if(z<44)w[i]=randomedge();
    else if(z<54)swap(w[i],w[j]);
    else if(z<75){
        if(z<61)e=randomedge();
        if(i<j)for(int h=i;h<j;h++)w[h]=w[h+1];else for(int h=i;h>j;h--)w[h]=w[h-1];
        w[j]=e;
    }else if(z<87){
        // exchange two labels in a contiguous time slice
        if(i>j)swap(i,j);
        int h=randomedge();a=h>>4;b=h&15;
        if(rng.r(3)==0)j=N-1;
        auto map=[&](int k){return k==a?b:k==b?a:k;};
        for(;i<=j;i++)w[i]=edge(map(w[i]>>4),map(w[i]&15));
    }else if(z<95){
        if(i>j)swap(i,j);
        reverse(w.begin()+i,w.begin()+j+1);
    }else{
        int d=a^b;
        for(int h=i+(rng.r(2)?1:-1);h>=0&&h<N;){
            int p=w[h]>>4,q=w[h]&15;
            if(p==a||p==b||q==a||q==b){
                if((p==a||p==b)&&(q==a||q==b))break;
                if(p==a||p==b)p^=d;else q^=d;
                w[h]=edge(p,q);break;
            }
            h+=h>i?1:-1;
        }
    }
}
word start(bool random=false){
    word w={};int z=0;
    for(int d=1;d<L;d*=2)for(int h=0;h+d<L;h++)if(!(h&d))w[z++]=edge(h,h+d);
    while(z>N){int i=rng.r(z--);for(;i<z;i++)w[i]=w[i+1];}
    while(z<N)w[z++]=randomedge();
    if(random)for(int i=0;i<N;i++)w[i]=randomedge();
    return w;
}
bool dup(const word&w){
    int last[12];fill(last,last+12,-1);
    for(int i=0;i<N;i++){int a=w[i]>>4,b=w[i]&15;if(last[a]==b)return true;last[a]=b;last[b]=a;}
    return false;
}
int main(int argc,char**argv){
    if(argc<6)return 2;
    if(argc>=7){if(!freopen(argv[6],"wx",stdout))return 3;setvbuf(stdout,nullptr,_IONBF,0);}
    L=atoi(argv[1]);K=atoi(argv[2]);N=atoi(argv[3]);rng.s=strtoull(argv[4],0,0)|1;
    double sec=atof(argv[5]);for(int i=0;i<4096;i++)bonuses[i]=log2(i+.5);
    time_t beg=time(nullptr);
    word best={};Test all;all.miss=1000;
    unsigned long long it=0;int last=0;
    for(int round=0;;round++){
        word w=start(round%4!=0);if(round%5==3&&all.miss<1000){w=best;for(int j=0;j<6;j++)mutate(w);}
        Test y=eval(w);
        double bw=rng.f()*.7,uw=rng.f()*1.4,sw=(rng.f()-.45)*.15;
        double heat=.9+.65*rng.f(),drop=sqrt(heat);
        double cost=y.f(bw,uw,sw);
        int span=3400+rng.r(7900);
        for(int t=0;t<span;t++){
            if(y.miss<all.miss||(y.miss==all.miss&&y.bad<all.bad)){
                all=y;best=w;printf("%llu %lld s ",it,(long long)(time(nullptr)-beg));all.log(best);
                if(!all.miss)goto finish;
            }
            word cand=w;
            mutate(cand);if(rng.r(6)==0)mutate(cand);
            if(dup(cand)||cand==w)continue;
            Test r=eval(cand);double f=r.f(bw,uw,sw);
            double temp=heat*exp(-3.65*t/span);
            if(f<=cost||rng.f()<exp((cost-f)/temp))w=cand,y=r,cost=f;
            if((++it&1023)==0){
                int now=int(time(nullptr)-beg);
                if(now>=sec)goto finish;
                if(now>=last+75){printf("progress %d sec %llu\n",now,it);all.log(best);last=now;}
            }
        }
    }
    finish:
    printf("final %llu %lld s ",it,(long long)(time(nullptr)-beg));all.log(best);
    #ifdef _WIN32
    PROCESS_MEMORY_COUNTERS info;GetProcessMemoryInfo(GetCurrentProcess(),&info,sizeof(info));
    printf("peak %llu\n",(unsigned long long)info.PeakWorkingSetSize);
    #endif
    return 0;
}
