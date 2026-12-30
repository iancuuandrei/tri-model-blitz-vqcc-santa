// End-to-end verifier for the emitted 35-wire binary. Read primitive streams
// directly. No numerical lookup files, domain state caches or reference circuits.
#define REPLAY_LIB
#include "replay.cpp"
#include <random>
#include <cstring>
struct Instr {int tag,c[3],b,cond;u64 angle;};
struct Part {vector<Instr> g;};
template<class T> T pop(const uint8_t*&p){T t;memcpy(&t,p,sizeof(t));p+=sizeof(t);return t;}
struct Compiled {
    Part region[3];vector<Dec> gate;
    int classical;u64 size,cc=0;
    void read(const string&name,int before,int middle,u64 span){
        FILE*f=fopen(name.c_str(),"rb");assert(f);
        fseek(f,0,SEEK_END);size_t bytes=ftell(f);rewind(f);
        vector<uint8_t> v(bytes);
        assert(fread(v.data(),1,bytes,f)==bytes);fclose(f);
        const uint8_t*p=v.data()+16;
        assert(pop<u32>(p)==2&&pop<u32>(p)==35);
        classical=pop<u32>(p);assert(pop<u32>(p)==1);
        size=pop<u64>(p);p+=8*8;
        const uint8_t*m[12],*end[12];
        for(int i=0;i<12;i++){
            assert(pop<u64>(p)==u64(i));u64 n=pop<u64>(p);
            m[i]=p;p+=n;end[i]=p;
        }
        assert(p==v.data()+bytes&&u64(end[1]-m[1])==size);
        assert(pop<u32>(m[0])==1&&pop<u32>(m[0])==22&&pop<uint8_t>(m[0])=='x');
        for(int i=0;i<22;i++)assert(pop<u32>(m[0])==u32(0x80000000+i));
        gate.reserve(span);
        for(u64 i=0;i<size;i++){
            int t=*m[1]++,op=t&127;
            Instr a={op,{-1,-1,-1},-1,-1,0};
            int n=(op>>4)&3;
            for(int j=0;j<n;j++){a.c[j]=pop<u32>(m[(n==3?2:n==2?5:7)+j]);assert(a.c[j]<35);}
            if(op&64){a.b=pop<u32>(m[8]);assert(a.b<classical);}
            if(t&128){a.cond=pop<u32>(m[9]);assert(a.cond<classical);}
            if(op==19){assert(pop<u64>(m[10])==0);a.angle=pop<u64>(m[10]);}
            if(i<u64(before))region[0].g.push_back(a);
            else if(i<u64(before)+span || (i>=u64(before+middle)+span&&i<u64(before+middle)+2*span)){
                assert(op==t&&(t==17||t==33||t==49));
                Dec u={uint8_t(n==1?35:a.c[0]),uint8_t(n<=2?35:a.c[1]),uint8_t(a.c[n-1])};
                if(i<u64(before)+span){gate.push_back(u);cc+=(n==3);}
                else{
                    auto rev=gate[u64(before+middle)+2*span-i-1];
                    assert(!memcmp(&u,&rev,sizeof(u)));
                }
            }else if(i<u64(before+middle)+span)region[1].g.push_back(a);
            else region[2].g.push_back(a);
        }
        for(int i=0;i<11;i++)assert(m[i]==end[i]);
        assert(pop<u64>(m[11])==0&&m[11]==end[11]);
    }
};
pair<u64,u64> target(int x){
    if(x<=4){
        constexpr u64 v[]={0,0,13043817825332782212ull,10650232656628343401ull,1ull<<63};
        constexpr u64 t[]={0,1ull<<40,777472127993ull,634803334273ull,1ull<<39};return {v[x],t[x]};
    }
    I128 a=I128(1)<<126;
    I128 n=(a/x)*16+((a%x)*16)/x;
    u64 y=u64(sqrtl((long double)n));
    while(I128(y)*y>n)--y;
    while(I128(y+1)*(y+1)<=n)++y;
    return {(y+1)>>1,y>>25};
}
struct Sim{
    Plane q[36]{},sgn{};
    vector<Plane> controls;
    u64 ph[NL]={};u64 cost=0,rf=0,tf=0;
    mt19937_64 rnd;
    int sz;
    Sim(int n,int start,int number):controls(number),rnd(1926157+start),sz(n){
        for(int i=0;i<n;i++)for(int j=0;j<22;j++)q[j].lanes[i>>6]|=u64(((i+start)>>j)&1)<<(i&63);
        for(auto&v:q[35].lanes)v=~0ull;
    }
    void go(const Part&region){
        Plane cond[12];int level=0;
        cond[0]=q[35];
        for(const Instr&a:region.g){
            if(a.tag==1&&a.cond<0){assert(level);--level;continue;}
            int op=a.tag;
            // Tag 129 has the same 7 low bits as POP and a nonnegative condition.
            if(op==1&&a.cond>=0){
                assert(level<11);
                for(int l=0;l<8*L;l++)cond[level+1].lanes[l]=cond[level].lanes[l]&controls[a.cond].lanes[l];
                ++level;continue;
            }
            for(int l=0;l<8*L;l++){
                u64 active=cond[level].lanes[l];
                if(a.cond>=0)active&=controls[a.cond].lanes[l];
                if(!active)continue;
                auto line=[&](int i)->u64&{return q[a.c[i]].lanes[l];};
                if((l+1)*64>sz)active&=l*64>=sz?0:((1ull<<(sz-l*64))-1);
                switch(op){
                    case 0:sgn.lanes[l]^=active;break;
                    case 16:sgn.lanes[l]^=line(0)&active;break;
                    case 17:line(0)^=active;break;
                    case 19:{
                        u64 z=line(0)&active;
                        while(z){int i=countr_zero(z);ph[64*l+i]+=a.angle;z&=z-1;}
                        if((a.angle&((1ull<<61)-1))!=0)rf+=popcount(active);
                        else if(a.angle>>61&1)tf+=popcount(active);
                        break;
                    }
                    case 32:sgn.lanes[l]^=line(0)&line(1)&active;break;
                    case 33:line(1)^=line(0)&active;break;
                    case 34:{u64 z=(line(0)^line(1))&active;line(0)^=z;line(1)^=z;break;}
                    case 48:sgn.lanes[l]^=line(0)&line(1)&line(2)&active;cost+=popcount(active);break;
                    case 49:line(2)^=line(0)&line(1)&active;cost+=popcount(active);break;
                    case 50:{u64 z=(line(1)^line(2))&line(0)&active;line(1)^=z;line(2)^=z;cost+=popcount(active);break;}
                    case 64:controls[a.b].lanes[l]&=~active;break;
                    case 66:controls[a.b].lanes[l]^=active;break;
                    case 80:{u64 u=rnd()&active;sgn.lanes[l]^=line(0)&u;line(0)&=~active;controls[a.b].lanes[l]=u;break;}
                    default:abort();
                }
            }
        }
        assert(!level);
    }
};
int main(int argc,char**argv){
    assert(argc==6);
    Compiled c;
    c.read(argv[1],atoi(argv[2]),atoi(argv[3]),atoll(argv[4]));
    int n=atoi(argv[5]);assert(n>0&&n<=N);
    fprintf(stderr,"KMB ops %llu, CCX per traversal %llu, HMR slots %d\n",c.size,c.cc,c.classical);
    double tic=omp_get_wtime();
    u64 cost=0,minmargin=~u64(0);
    int worst=N+1;
    #pragma omp parallel for schedule(dynamic) reduction(+:cost)
    for(int start=1;start<=n;start+=NL){
        int sz=min(NL,n-start+1);Sim sim(sz,start,c.classical);
        sim.go(c.region[0]);
        run(sim.q,c.gate.data(),c.gate.data()+c.gate.size(),false);
        sim.go(c.region[1]);
        run(sim.q,c.gate.data(),c.gate.data()+c.gate.size(),true);
        sim.go(c.region[2]);
        assert(sim.rf==33ull*sz&&sim.tf==u64(sz));
        cost+=2*sz*c.cc+sim.cost;
        for(int j=0;j<sz;j++){
            int x=start+j;
            for(int i=0;i<35;i++)assert((sim.q[i].lanes[j>>6]>>(j&63)&1)==((u64(x)>>i)&1));
            u64 ph=sim.ph[j]+((sim.sgn.lanes[j>>6]>>(j&63)&1)<<63);
            auto [g,t]=target(x);
            u64 err=min(ph-g,g-ph);assert(err<t);
            u64 margin=t-err;
            #pragma omp critical
            if(margin<minmargin||(margin==minmargin&&x<worst)){minmargin=margin;worst=x;}
        }
    }
    double p=double(cost)/n;
    printf("{\"passed\":%d,\"ops\":%llu,\"ccx_one_way\":%llu,\"min_margin\":%llu,\"minimum_x\":%d,\"mean_products\":%.9f,\"sampled_score\":%.7f,\"seconds\":%.3f}\n",n,c.size,c.cc,minmargin,worst,p,35*(p+.25+33*(.56*log2(ldexp(33.,64)/(M_PI*minmargin))+5.3)/4),omp_get_wtime()-tic);
}

