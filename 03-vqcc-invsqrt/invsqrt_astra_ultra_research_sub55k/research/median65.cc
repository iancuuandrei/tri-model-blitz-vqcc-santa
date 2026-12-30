// SPDX-License-Identifier: Apache-2.0
// Controlled triangular shifts. Simultaneously satisfy classes 0,1,2
// by factoring an intermediate permutation on the transposition metric.
#define main shifted_experiment
#include "shift.cc"
#undef main
using Perm=array<uint8_t,12>;
Perm E{},P1{},P2[2]{};
struct Seed{Perm A;int kind,cost;};
vector<Seed> pool;
struct Item {word w,col;int size=0;void put(int gate,int k){w[size]=gate;col[size]=k;size++;}};
int length(const Perm&p){
    unsigned remain=(1u<<L)-1;int cycles=0;
    while(remain){
        int j=__builtin_ctz(remain);
        do{remain^=1u<<j;j=p[j];}while(remain>>j&1);
        cycles++;
    }
    return L-cycles;
}
Perm after(const Perm&D,const Perm&A){
    Perm p{};for(int j=0;j<L;j++)p[A[j]]=D[j];return p;
}
void enumerate(){
    for(int j=0;j<L;j++)E[j]=j,P1[j]=(j+1)%L,P2[0][j]=P2[1][j]=(j+2)%L;
    swap(P2[1][L-2],P2[1][L-1]);
    Perm a=E;int counts[2][24]={};
    do{
        int d=length(a);
        if(d> (N-(L-2)))continue;
        int e=length(after(P1,a));if(d+e>N-3)continue;
        for(int p=0;p<2;p++){
            int t=d+e+length(after(P2[p],a));
            if(t<=N){pool.push_back({a,p,t});counts[p][t]++;}
        }
    }while(next_permutation(a.begin(),a.begin()+L));
    for(int p=0;p<2;p++)for(int j=0;j<=N;j++)if(counts[p][j])printf("median P2=%d length=%d n=%d\n",p,j,counts[p][j]);
    printf("median library %llu records %zu bytes\n",(unsigned long long)pool.size(),pool.capacity()*sizeof(Seed));fflush(stdout);
}
void factor(Perm p,int color,Item&x){
    for(;;){
        int candidates[80],n=0;
        for(int a=0;a<L;a++)for(int b=p[a];b!=a;b=p[b]){
            if(a<b)candidates[n++]=edge(a,b);
        }
        if(!n)break;
        int g=candidates[rng.r(n)];x.put(g,color);
        swap(p[g>>4],p[g&15]);
    }
}
int relabel(int g,int ab){
    int a=ab>>4,b=ab&15;
    auto s=[&](int w){return w==a?b:w==b?a:w;};
    return edge(s(g>>4),s(g&15));
}
void cross(Item&x,int i){
    int a=x.col[i],b=x.col[i+1];
    if((a&b)!=0){
      if(a==b?rng.r(2):((a&b)==a))x.w[i]=relabel(x.w[i],x.w[i+1]);
      else x.w[i+1]=relabel(x.w[i+1],x.w[i]);
    }
    swap(x.w[i],x.w[i+1]);swap(x.col[i],x.col[i+1]);
}
void permute(Item&x,int count){
    for(int i=0;i<count;i++)cross(x,rng.r(N-1));
}
void mutate(Item&x){
    int r=rng.r(16);
    if(r==0||r==1){
        // Reorder all independent factors up to the nearest dependent one.
        int i=rng.r(N),step=rng.r(2)?1:-1,k=x.w[i];
        for(;i+step>=0&&i+step<N;i+=step){
           int t=x.w[i+step];cross(x,min(i,i+step));
           if(relabel(k,t)!=k)break;
        }
    }else if(r<6){
        int zeros[18],n=0;
        for(int j=0;j<N;j++)if(!x.col[j])zeros[n++]=j;
        if(!n){permute(x,1+rng.r(5));return;}
        int p=zeros[rng.r(n)],q=rng.r(N);
        int e=x.w[p];while(p!=q){int r=p+(p<q?1:-1);cross(x,min(r,p));p=r;}
        x.w[p]=rng.r(3)?randomedge():e;
    }else if(r==6){
        int i=rng.r(N-1);
        if(!x.col[i]||!x.col[i+1]||x.w[i]==x.w[i+1]){
            int k=x.col[i]^x.col[i+1];
            int t=x.col[i]?x.w[i]:x.w[i+1];
            x.w[i]=x.w[i+1]=t;
            x.col[i]=rng.r(4);x.col[i+1]=k^x.col[i];permute(x,4);
        }else permute(x,4);
    }else permute(x,r<11?1:1+rng.r(13));
}
Item fresh(){
    int key=rng.r(int(pool.size()));
    const auto &s=pool[key];Item x{};
    factor(s.A,3,x);factor(after(P1,s.A),1,x);factor(after(P2[s.kind],s.A),2,x);
    assert(x.size==s.cost);while(x.size<N)x.put(randomedge(),0);
    permute(x,40+rng.r(4*N*N));return x;
}
Test score(Item&x){
    Test y=eval(x.w,3);
    for(int j=0;j<N;j++)for(int i=1;i<=2;i++)if(x.col[j]&i)y.mask[i]|=1<<j;
    for(int i=1;i<=2;i++){
        int id[12];for(int j=0;j<L;j++)id[j]=j;
        for(int j=0;j<N;j++)if(y.mask[i]>>j&1)swap(id[x.w[j]>>4],id[x.w[j]&15]);
        for(int j=i;j<L;j++)assert(id[j]==j-i);
    }
    return y;
}
int main(int argc,char**argv){
    if(argc!=7)return 1;
    L=atoi(argv[1]);K=atoi(argv[2]);N=atoi(argv[3]);rng.s=strtoull(argv[4],0,0)|1;
    int seconds=atoi(argv[5]);if(!freopen(argv[6],"wx",stdout))return 2;setvbuf(stdout,nullptr,_IONBF,0);
    assert(L<=11&&N>=9&&N<=16);for(int i=0;i<4096;i++)bonuses[i]=log2(i+.5);
    enumerate();if(pool.empty())return 0;
    time_t beg=time(nullptr);
    Item best{};Test all;all.miss=1000;int last=0;
    unsigned long long it=0;
    for(int round=0;;round++){
        Item x=fresh();if(round%5==4&&all.miss<1000){x=best;permute(x,40);}
        Test y=score(x);
        double bw=rng.f()*.65,uw=rng.f()*1.25,sw=(rng.f()-.43)*.125;
        double heat=.4+.9*rng.f(),cost=y.f(bw,uw,sw);
        int span=1700+rng.r(8500);
        for(int t=0;t<span;t++){
            if(y.miss<all.miss||(y.miss==all.miss&&y.bad<all.bad)){
                all=y;best=x;printf("%llu %lld s ",it,(long long)(time(nullptr)-beg));all.log(best.w);if(!all.miss)goto stop;
            }
            Item z=x;mutate(z);if(rng.r(4)==0)mutate(z);
            if(z.w==x.w){x.col=z.col;continue;}
            if(dup(z.w)&&rng.r(10))continue;
            Test r=score(z);double f=r.f(bw,uw,sw);
            double temp=heat*exp(-3.65*t/span);
            if(f<=cost||rng.f()<exp((cost-f)/temp))x=z,y=r,cost=f;
            if((++it&1023)==0){
                int now=int(time(nullptr)-beg);
                if(now>=seconds)goto stop;
                if(now>=last+120){printf("progress %d sec %llu\n",now,it);all.log(best.w);last=now;}
            }
        }
    }
stop:
    printf("final %llu %lld s ",it,(long long)(time(nullptr)-beg));all.log(best.w);
    PROCESS_MEMORY_COUNTERS p{};GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof(p));
    printf("peak %llu\n",(unsigned long long)p.PeakWorkingSetSize);return 0;
}
