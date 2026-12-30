// Bit-parallel simulation of *all* the actual X/CX/CCX records.
// The only ideal data are the initial N, c and the targets for comparison.
#define UNIT
#include "pairs.cpp"
#include <fstream>
#include <sstream>
#include <immintrin.h>
#include <omp.h>
struct Block {size_t a,b;O reg,log;};
struct Dec {uint8_t a,b,t;};
O readVec(istream&f){int n;f>>n;O v(n);for(int&x:v)f>>x;return v;}
constexpr int L=12;
constexpr int NL=L*512;
struct alignas(64) Plane{u64 lanes[8*L];};
inline void run(Plane *q,const Dec *first,const Dec *end,bool back){
    auto apply=[&](Dec g){
        auto a=(const __m512i*)q[g.a].lanes;
        auto b=(const __m512i*)q[g.b].lanes;
        auto t=(__m512i*)q[g.t].lanes;
        #pragma GCC unroll 12
        for(int i=0;i<L;i++)t[i]=_mm512_ternarylogic_epi64(t[i],a[i],b[i],0x78);
    };
    if(!back)while(first!=end)apply(*first++);
    else while(first!=end)apply(*--end);
}
struct Point {int n,q,k;};
Point get(int x){
    int n=x,k=0;while(n<(1<<20))n<<=2,k++;
    if(x<=3){int r[]={0,4194301,1527887,1600561};k=8;n=r[x];}
    int q=int(sqrt(double(n)))>>5;
    return {n,q,k};
}
#ifndef REPLAY_LIB
int main(int argc,char**argv){
    assert(argc>=3);string dir=argv[1];
    ifstream in(dir+"/pair.map");string line;
    vector<Block> stages;
    while(getline(in,line)){
        if(line[0]!='S'&&line[0]!='E')continue;
        istringstream f(line);char tag;int j;u64 pos;
        f>>tag>>j>>pos;
        if(tag=='S')stages.push_back({pos,0,{},{}});
        else{
            auto&x=stages.back();x.b=pos;
            x.reg=readVec(f);x.log=readVec(f);
        }
    }
    assert(stages.size()==10);
    vector<Dec> code;
    code.reserve(stages.back().b);
    FILE*f=fopen((dir+"/pair.ops").c_str(),"rb");assert(f);
    Gate buf[8192];int count=0;u64 cc=0;
    while((count=fread(buf,4,8192,f))){
        for(int i=0;i<count;i++){
            Gate g=buf[i];
            assert(g.tag==17||g.tag==33||g.tag==49);
            if(g.tag==17)code.push_back({35,35,g.a});
            if(g.tag==33)code.push_back({g.a,35,g.b});
            if(g.tag==49)code.push_back({g.a,g.b,g.c}),++cc;
        }
    }
    fclose(f);assert(code.size()==stages.back().b);
    int limit=atoi(argv[2]);
    int step=argc>=4?atoi(argv[3]):1;
    auto tic=omp_get_wtime();
    printf("replaying %zu gates, %llu CCX per traversal, %d threads\n",code.size(),cc,omp_get_max_threads());fflush(stdout);
    int done=0;
    #pragma omp parallel for schedule(dynamic)
    for(int start=0;start<limit;start+=NL){
        int sz=min(NL,limit-start);
        alignas(64) Plane q[36]{};
        for(auto&v:q[35].lanes)v=~0ull;
        vector<int> xs(sz),A(sz),R(sz),H(sz);vector<u64> initial(sz);
        for(int i=0;i<sz;i++){
            int x=xs[i]=int(u64(start+i)*step%N)+1;
            auto [n,q0,k]=get(x);
            int c=(2*q0+1)<<4;
            int r=R[i]=n-c*c;
            u64 z=initial[i]=(r&131071)|((q0&31)<<17)|(k<<22);
            for(int j=0;j<35;j++)q[j].lanes[i>>6]|=((z>>j)&1)<<(i&63);
        }
        auto word=[&](int i){
            u64 z=0;
            for(int j=0;j<35;j++)z|=((q[j].lanes[i>>6]>>(i&63))&1)<<j;
            return z;
        };
        for(int p=0;p<10;p++){
            auto b=stages[p];
            run(q,code.data()+b.a,code.data()+b.b,false);
            for(int i=0;i<sz;i++){
                auto [n,q0,k]=get(xs[i]);int c=(2*q0+1)<<4;
                // Two independent single binary decisions, no ROM model.
                for(int s=0;s<2;s++){
                    int sign=R[i]<0;
                    H[i]=H[i]*2+sign;
                    A[i]+=(1-2*sign)*(1<<(19-2*p-s));
                    R[i]=n-B(c,A[i]);
                }
                u64 want=scatter(R[i],b.reg)|scatter(H[i]^(p==9?1<<19:0),b.log)|(initial[i]&~131071ull);
                u64 got=word(i);
                if(got!=want){fprintf(stderr,"mismatch x=%d pair=%d got %llx expected %llx diff %llx\n",xs[i],p,got,want,want^got);abort();}
            }
        }
        run(q,code.data(),code.data()+code.size(),true);
        for(int i=0;i<sz;i++)assert(initial[i]==word(i));
        int cur;
        #pragma omp atomic capture
        cur=++done;
        if(cur%64==0){printf("batches %d time %.2f\n",cur,omp_get_wtime()-tic);fflush(stdout);}
    }
    printf("{\"passed\":%d,\"step\":%d,\"pairs\":10,\"ops_forward\":%zu,\"CCX_one_way\":%llu,\"bad_boundaries\":0,\"bad_inverse\":0,\"seconds\":%.3f}\n",limit,step,code.size(),cc,omp_get_wtime()-tic);
}
#endif

