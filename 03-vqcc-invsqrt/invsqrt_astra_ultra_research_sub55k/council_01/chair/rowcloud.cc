// SPDX-License-Identifier: Apache-2.0
// Recompute all reachable masked divider outcomes on the k=0 class.
// A row is retained on low reference slack even for a single branch.
// All later upper bounds discard constraints, never invent a value for a gap.
#include "../../scratch/flowmath.hpp"
struct PairBit{unsigned care,expected;int P,y0,y1;};
struct Item{int at,n;};
static U u0cnt=0,cc=0,pairsall=0;
static PairBit bank[131072];int nb=0;
struct Tail{int y0,y1;bool live;};
static Tail T[1<<19];static int age[1<<19];
static bool keep;
inline Tail nextw(int P){
    int i=P&524287;
    if(age[i]!=x){
        age[i]=x;
        int a=2*P+H[(P>>7)+2048];int y0,v0,y1,v1;
        phaseword(u.q,a,0,y0,v0);phaseword(u.q,a^1,0,y1,v1);
        bool good=a>=-524288&&a<=524287&&(a^P)>=0&&(y0>>25)==1&&(y1>>25)==1;
        T[i]={y0,y1,good};cc++;
    }
    return T[i];
}
inline bool important(Tail q){
    if(!q.live)return false;
    for(int y:{q.y0,q.y1}){
        I a=I(rr.t)-I(y)*(1<<28);
        I r=I(rr.a)-std::abs(a);
        if(r<185000000)return true;
        I s=I(rr.a)-std::abs(a-(y%2?-(1<<27):(1<<27)));
        if(s<135000000)return true;
    }
    return false;
}
void branch(int j,int v,int D,unsigned care,unsigned bits){
    int r=u.root,t=1-(r>>1&1);
    for(;j<=17;j++){
        int s=v<0,p=j-4;
        int a=r>>(p-1)&1,b=r>>(p-2)&1;
        int c=(j==17||s!=t)?a:b;
        if(j!=17&&c!=a){
            int z=sx(v+(2*s-1)*((r>>p)+a),20-j);
            unsigned w=1u<<(j-7);
            branch(j+1,z,2*D+(z<0),care|w,bits|w);care|=w;
        }
        v=sx(v+(2*s-1)*((r>>p)+c),20-j);
        D=2*D+(v<0);
    }
    if(!bits)assert(u.D==D);
    auto&g=get(D);
    for(int r=0;r<g.n;r++){
        auto a=g.b[r];Tail q=nextw(a.val);
        if(!bits&&!a.bits)assert(a.val==u.P&&q.live);
        unsigned w=care|(a.cared<<10),p=bits|(a.bits<<10);
        if(important(q))keep=true;
        bank[nb++]={w,p,a.val,q.live?q.y0:0,q.live?q.y1:0};
        pairsall+=(1u<<(17-__builtin_popcount(w)));
    }
}
int main(int argc,char**argv){
    assert(argc==2);
    FILE*cfg=fopen("scratch/wild_exact12.bin","rb");assert(cfg);
    assert(fread(delta,8,33,cfg)==33&&fread(H,4,4096,cfg)==4096&&fread(weights,4,24,cfg)==24);fclose(cfg);
    FILE*fd=fopen("scratch/fz65.bin","rb"),*ref=fopen("scratch/targets.u64","rb"),*out=fopen(argv[1],"wb");assert(fd&&ref&&out);
    int base=1048575,mr=0;
    fseek(fd,sizeof(u)*base,SEEK_SET);fseek(ref,sizeof(rr)*base,SEEK_SET);
    for(x=base+1;x<=N;x++){
        assert(fread(&u,sizeof(u),1,fd)==1&&fread(&rr,sizeof(rr),1,ref)==1);assert(u.k==0);
        gidx=0;keep=false;nb=0;
        int r=u.root;
        branch(7,u.v+((((r>>1)^(r>>3))&1)<<1)+((r>>1^r>>2)&1),-((r>>6)&1)*64+(~r&63),0,0);
        if(keep){
            Item z{x,nb};
            assert(fwrite(&z,sizeof(z),1,out)==1&&fwrite(bank,sizeof(PairBit),nb,out)==unsigned(nb));
            u0cnt+=nb;mr++;
        }
    }
    fclose(out);assert(pairsall==U(N-base)*(1u<<17));
    PROCESS_MEMORY_COUNTERS p{};GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof(p));
    printf("cases %d designs %u outcomes %llu distinct %llu retained %d branches %llu peak %llu s %.2f\n",N-base,1u<<17,pairsall,cc,mr,u0cnt,(unsigned long long)p.PeakWorkingSetSize,clock()/double(CLOCKS_PER_SEC));return 0;
}
