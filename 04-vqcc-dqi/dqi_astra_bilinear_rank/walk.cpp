// Characteristic-two flip graph search. No input/output outside the specified paths.
// Compile in WSL with g++ -std=c++20 -O3 -march=native walk.cpp -o walk
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <immintrin.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
using u32=uint32_t;
using u64=uint64_t;
using u128=__uint128_t;
using Term=array<u32,3>;
using Scheme=vector<Term>;
using Clock=chrono::steady_clock;

struct Random {
    u64 state;
    u64 operator()(){
        u64 z=state;
        z^=z>>12; z^=z<<25; z^=z>>27;
        state=z;
        return z*2685821657736338717ULL;
    }
    int pick(int bound){return (u64(u32((*this)()>>32))*bound)>>32;}
    bool chance(u32 threshold){return ((*this)()>>32)<threshold;}
};
static inline int first(u64 x){return __builtin_ctzll(x);}
static inline int first(u128 x){return u64(x)? first(u64(x)):64+first(u64(x>>64));}
static inline int countbits(u64 x){return __builtin_popcountll(x);}
static inline int countbits(u128 x){return countbits(u64(x))+countbits(u64(x>>64));}
static inline int kth(u64 m,int k){return first(u64(_pdep_u64(u64(1)<<k,m)));}
static inline int kth(u128 m,int k){int a=countbits(u64(m));return k<a?kth(u64(m),k):64+kth(u64(m>>64),k-a);}
static void require(bool test,const string& msg){if(!test)throw runtime_error(msg);}

template<int B> struct Field {
    static constexpr int q=1<<B;
    static constexpr int poly=B==3?11:B==2?7:3;
    u32 inv[q]{},times[q][q]{};
    alignas(64) uint16_t lut[q][4096]{};
    Field(){
        for(int i=0;i<q;i++)for(int j=0;j<q;j++){
            int a=i,z=0;
            for(int t=j;t;t>>=1){
                if(t&1)z^=a;
                a<<=1;
                if(a&q)a^=poly;
            }
            times[i][j]=z;
            if(z==1)inv[i]=j;
        }
        for(int c=0;c<q;c++)for(int i=1;i<4096;i++)
            lut[c][i]=times[c][i&(q-1)]|(lut[c][i>>B]<<B);
    }
    inline u32 product(u32 a,u32 b) const {if constexpr(B==1)return a&b;else return times[a][b];}
    inline u32 scale(u32 x,u32 c) const {
        if constexpr(B==1)return c?x:0;
        else return lut[c][x&4095]|(u32(lut[c][x>>12])<<12);
    }
    inline u32 lead(u32 x)const{return B==1?1:(x>>((__builtin_ctz(x)/B)*B))&(q-1);}
    inline u32 normalize(u32 z,u32& coef)const {
        if constexpr(B==1)return z;
        u32 a=lead(z);
        coef=product(coef,a);
        return scale(z,inv[a]);
    }
    vector<u32> tensor(const Scheme &s,int n)const{
        vector<u32> t(n*n,0);
        for(auto [u,v,w]:s){
            for(int i=0;i<n;i++)for(int j=0;j<n;j++)
                t[i*n+j]^=scale(w,product((u>>(i*B))&(q-1),(v>>(j*B))&(q-1)));
        }
        return t;
    }
};

struct Totals {
    u64 flips=0,plus=0,splits=0,merges=0,gauss=0,restarts=0,tabu=0,reject=0,checks=0;
    u64 linked=0,cross=0,at_base=0,distinct_base=0;
    int peak=0,best=999;
    u64 moves()const{return flips+plus+splits+merges+gauss;}
};
struct Seed {string name;int b,n;Scheme s;};
Seed parse(const string& path){
    ifstream f(path);int b,n,r;
    require(bool(f>>b>>n>>r) && b>=1&&b<=3&&n>0&&n<=24/b&&r>1&&r<=100,"bad header "+path);
    Scheme a(r);
    for(auto& row:a)for(auto& x:row)
        require(bool(f>>hex>>x)&&x&&x<(1u<<(b*n)),"bad factor "+path);
    string extra; require(!(f>>extra),"trailing fields "+path);
    return {filesystem::path(path).stem().string(),b,n,move(a)};
}
void save(const string& path,const Scheme& s,int b,int n){
    ofstream f(path,ios::trunc);f<<b<<' '<<n<<' '<<s.size()<<'\n'<<hex;
    for(auto [x,y,z]:s)f<<x<<' '<<y<<' '<<z<<'\n';
    f.flush();require(f.good(),"save "+path);
}

// Each bit is a stable term slot. Scan packed projective coordinates with AVX-512.
// The only mutable metadata are symmetric pair adjacency masks and their nonempty sets.
template<int B,int W> struct Graph : Field<B> {
    using Mask=conditional_t<(W<=64),u64,u128>;
    using F=Field<B>;
    using F::q;using F::inv;using F::scale;using F::normalize;using F::product;
    alignas(64) u32 x[3][W]{},s[W]{};
    Mask peer[3][W]{},active=0,shared[3]{};
    int r=0,mergei=-1,mergej=-1;
    static constexpr Mask bit(int i){return Mask(1)<<i;}
    inline Mask matches(int d,u32 value)const{
        auto want=_mm512_set1_epi32(value);
        Mask z=0;
        #pragma GCC unroll 8
        for(int i=0;i<W;i+=16)
            z|=Mask(_mm512_cmpeq_epi32_mask(_mm512_load_si512(x[d]+i),want))<<i;
        return z&active;
    }
    inline void unlink(int d,int i){
        Mask &a=shared[d];a&=~bit(i);
        for(Mask t=peer[d][i];t;t&=t-1){
            int j=first(t);
            peer[d][j]&=~bit(i);
            if(!peer[d][j])a&=~bit(j);
        }
        peer[d][i]=0;
    }
    inline void link(int d,int i,Mask p){
        peer[d][i]=p;
        if(!p)return;
        shared[d]|=p|bit(i);
        for(Mask t=p;t;t&=t-1)peer[d][first(t)]|=bit(i);
        Mask m=p&(peer[(d+1)%3][i]|peer[(d+2)%3][i]);
        if(m){mergei=i;mergej=first(m);}
    }
    inline void set(int d,int i,u32 value,Mask p){
        unlink(d,i);x[d][i]=value;link(d,i,p&~bit(i));
    }
    void remove(int i){
        for(int d=0;d<3;d++)unlink(d,i);
        active&=~bit(i);--r;
    }
    void add(Term a,u32 coef=1){
        int i=first(~active);
        if(i>=W)throw runtime_error("slot overflow");
        for(int d=0;d<3;d++){
            if(!a[d])throw runtime_error("zero term");
            x[d][i]=normalize(a[d],coef);
            link(d,i,matches(d,x[d][i]));
        }
        s[i]=coef;
        active|=bit(i);++r;
    }
    Term term(int i)const{return {x[0][i],x[1][i],scale(x[2][i],s[i])};}
    Scheme terms()const{
        Scheme a;a.reserve(r);
        for(Mask t=active;t;t&=t-1)a.push_back(term(first(t)));
        return a;
    }
    void reset(const Scheme& a){
        active=0;r=0;mergei=-1;
        for(int d=0;d<3;d++){shared[d]=0;fill_n(peer[d],W,Mask(0));}
        for(auto term:a)add(term);
    }
    bool find_merge(){
        for(Mask m=shared[0]|shared[1];m;m&=m-1){
            int i=first(m);
            Mask a=peer[0][i],b=peer[1][i],c=peer[2][i];
            Mask p=(a&b)|((a|b)&c);
            if(p){mergei=i;mergej=first(p);return true;}
        }
        return false;
    }
    bool merge(){
        int i=mergei,j=mergej;
        mergei=-1;
        if(i<0||!(active&bit(i))||!(active&bit(j)))return false;
        int d=-1;
        for(int k=0;k<3;k++)if(x[k][i]!=x[k][j]){
            if(d!=-1)return false;
            d=k;
        }
        if(d<0)d=2;
        u32 v=scale(x[d][i],s[i])^scale(x[d][j],s[j]);
        remove(j);
        if(!v)remove(i);
        else{
            u32 c=1;v=normalize(v,c);
            set(d,i,v,matches(d,v)&~bit(i));s[i]=c;
        }
        return true;
    }
    // Dependence among more than two terms sharing any one factor.
    bool gaussian(){
        for(int a=0;a<3;a++)for(Mask m=shared[a];m;){
            int i=first(m);Mask group=bit(i)|peer[a][i];m&=~group;
            if(countbits(group)<3)continue;
            for(int b:{(a+1)%3,(a+2)%3}){
                const int c=3-a-b;
                u32 piv[24]{},combo[24][25];
                int idx[25],h=0;
                for(Mask t=group;t;t&=t-1){
                    int j=first(t);idx[h]=j;
                    u32 v=x[b][j],coef[25]{};coef[h]=1;
                    while(v){
                        int d=__builtin_ctz(v)/B;u32 z=F::lead(v);
                        if(!piv[d]){
                            piv[d]=scale(v,inv[z]);
                            for(int l=0;l<=h;l++)combo[d][l]=product(coef[l],inv[z]);
                            for(int l=h+1;l<25;l++)combo[d][l]=0;
                            break;
                        }
                        v^=scale(piv[d],z);
                        for(int l=0;l<h;l++)coef[l]^=product(z,combo[d][l]);
                    }
                    if(!v){
                        u32 src=scale(x[c][j],s[j]);
                        remove(j);
                        for(int l=0;l<h;l++)if(coef[l]){
                            int k=idx[l];
                            u32 z=scale(x[c][k],s[k])^scale(src,coef[l]);
                            if(!z)remove(k);
                            else{
                                u32 u=1;z=normalize(z,u);
                                set(c,k,z,matches(c,z)&~bit(k));s[k]=u;
                            }
                        }
                        return true;
                    }
                    ++h;
                }
            }
        }
        return false;
    }
    void check(const vector<u32>& reference,int n)const{
        require(r==countbits(active),"slot count");
        for(int d=0;d<3;d++){
            Mask mask=0;
            for(Mask t=active;t;t&=t-1){
                int i=first(t);
                Mask m=matches(d,x[d][i])&~bit(i);
                if(!x[d][i]||!s[i]||peer[d][i]!=m){
                    cerr<<"peer axis "<<d<<" slot "<<i<<" expected "<<u64(m)<<" actual "<<u64(peer[d][i])<<'\n';
                    throw runtime_error("peer mismatch");
                }
                if(m)mask|=bit(i);
            }
            require(shared[d]==mask,"shared mismatch");
        }
        require(F::tensor(terms(),n)==reference,"3D tensor mismatch");
    }
};
template<int B,int W> struct Walk : Graph<B,W> {
    using G=Graph<B,W>;
    using Mask=typename G::Mask;
    using G::active;using G::r;using G::x;using G::s;using G::peer;using G::shared;
    using G::product;using G::normalize;using G::scale;using G::inv;using G::matches;
    using G::bit;using G::q;using G::set;using G::add;using G::mergei;
    Random rng;
    Totals st;
    // Inverse moves are tabu for the last four accepted flips except on random restarts.
    u64 tabu[4]{};
    u32 cursor=0;
    int style=0;
    int n=0;
    vector<u32> ref;
    Walk(u64 seed):rng{seed}{}
    inline int pick(Mask t){return kth(t,rng.pick(countbits(t)));}
    inline u32 nz(){if constexpr(B==1)return 1;else return 1+rng.pick(q-1);}
    inline bool flip(int a,int i,int j,int b,u32 lambda,u32 accept,bool forced=false){
        int c=3-a-b;
        u32 mu=product(product(s[i],lambda),inv[s[j]]);
        u32 y=x[b][i]^scale(x[b][j],lambda),z=x[c][j]^scale(x[c][i],mu);
        if(!y||!z)return false;
        u32 si=s[i],sj=s[j]; y=normalize(y,si);z=normalize(z,sj);
        Mask p=matches(b,y),t=matches(c,z);
        // Fingerprint the endpoints symmetrically so the reverse move has the same key.
        u64 key=(u64(x[b][i]^y)<<32)|(x[c][j]^z);
        key^=u64(i+128*j+16384*a+65536*b)*0x9e3779b97f4a7c15ULL;
        if(!forced && style){
            if((key==tabu[0]||key==tabu[1]||key==tabu[2]||key==tabu[3])&&rng.pick(16)){
                st.tabu++;return false;
            }
            if(style>=2&&countbits(p)+countbits(t)<countbits(peer[b][i])+countbits(peer[c][j])
               && !rng.chance(accept)){st.reject++;return false;}
        }
        tabu[cursor++&3]=key;
        set(b,i,y,p);s[i]=si;
        set(c,j,z,t);s[j]=sj;
        st.flips++;
        return true;
    }
    bool random_flip(u32 accept,bool forced){
        int a=rng.pick(3);
        if(!shared[a])a=(a+1)%3;
        if(!shared[a])a=(a+1)%3;
        if(!shared[a])return false;
        int i=pick(shared[a]),j=pick(peer[a][i]);
        int b=(a+1+rng.pick(2))%3;
        return flip(a,i,j,b,nz(),accept,forced);
    }
    void grow(){
        // Generalized plus. Over F2 this is the three-term adaptive plus identity.
        // Over F4/F8 vary both nonzero coefficients and keep projective scalars.
        int a=0,b=0,c=0,i=0,j=0;
        u32 lam=0,mu=0,y=0,z=0,w=0,sy=0,sz=0,sw=0;
        Mask p=0,t=0,h=0;
        int probes=style==3?7:style==2?3:1;
        for(int pnum=0;;pnum++){
            i=pick(active);j=pick(active&~bit(i));
            a=rng.pick(3); b=(a+1+rng.pick(2))%3; c=3-a-b;
            lam=nz(); mu=nz();
            y=x[b][i]^scale(x[b][j],lam);
            z=x[c][j]^scale(x[c][i],mu);
            w=scale(x[a][i],product(s[i],lam))^scale(x[a][j],product(s[j],mu));
            if(!y||!z||!w){
                if(pnum>64)throw runtime_error("degenerate input graph");
                continue;
            }
            sy=s[i];sz=s[j];sw=1;
            y=normalize(y,sy);z=normalize(z,sz);w=normalize(w,sw);
            p=matches(b,y);t=matches(c,z);h=matches(a,w);
            if(p||t||h||pnum+1>=probes)break;
        }
        if(p||t||h)st.linked++;
        if((rng()&7)==0 && x[a][i]!=x[a][j] && x[c][i]!=x[c][j] && x[b][i]!=x[b][j]){
            // Split the b factor and then flip with a distinct term sharing that factor.
            // This branch executes the two moves explicitly, including the intermediate rank.
            Term v={x[0][i],x[1][i],x[2][i]};
            v[b]=x[b][j];
            u32 vcoef=product(s[i],lam);
            set(b,i,y,p);s[i]=sy;
            int k=first(~active);add(v,vcoef);
            st.splits++;
            if(!flip(b,k,j,a,product(product(s[j],mu),inv[vcoef]),0,true))
                throw runtime_error("split flip failed");
        }else{
            Term v{};v[a]=w;v[b]=x[b][j];v[c]=x[c][i];
            set(b,i,y,p);s[i]=sy;set(c,j,z,t);s[j]=sz;
            add(v,sw);st.plus++;
        }
        st.peak=max(r,st.peak);
    }
    void reduce(bool gaussian){
        if(mergei>=0){
            do{if(G::merge())st.merges++;}while(G::find_merge());
        }
        if(gaussian && G::gaussian()){
            st.gauss++;
            while(G::find_merge()){G::merge();st.merges++;}
        }
    }
    void validate(){
        G::check(ref,n);st.checks++;
    }
    void run(const vector<Seed>& pool,u64 budget,const string& prefix,u64 seed,int audit,int ceiling){
        int start=pool.front().s.size();
        st.best=st.peak=start;
        int hit=0;
        auto t0=Clock::now();
        vector<vector<u32>> refs;
        for(auto& e:pool){
            require(e.b==B && e.s.size()==size_t(start)&&e.n==pool.front().n,"incompatible seed pool");
            refs.push_back(G::tensor(e.s,e.n));
        }
        n=pool.front().n;
        u64 nextcheck=audit,nextlog=100000000;
        int lastseed=-1;
        vector<Scheme> bests(pool.size());
        for(size_t k=0;k<pool.size();k++)bests[k]=pool[k].s;
        vector<u64> starts(pool.size(),0);
        const u32 table[8]={3790000000U,3450000000U,3100000000U,2790000000U,2250000000U,1700000000U,1000000000U,440000000U};
        while(st.moves()<budget){
            int id=st.restarts<pool.size()?int(st.restarts):rng.pick(pool.size());
            lastseed=id;
            const auto& init=pool[id];ref=refs[id];starts[id]++;
            G::reset((rng()&3)?bests[id]:init.s);
            st.restarts++;
            style=rng.pick(4);
            fill_n(tabu,4,0);
            int slack=1+rng.pick(min(ceiling,W-start-1));
            const int cap=int(bests[id].size())+slack;
            int epoch=64<<rng.pick(6);
            const int wait=3+rng.pick(22);
            int cold=0,stall=0,back=0;
            bool seed_changed=false;
            u64 epoch_start=st.moves();
            // Always inspect the raw seed for reductions before a plus or a flip.
            reduce(true);
            for(int step=0;step<epoch && st.moves()<budget;step++){
                if(r<st.best){
                    validate();st.best=r;
                    string path=prefix+"_"+init.name+".r"+to_string(r)+".txt";
                    save(path,G::terms(),B,n);
                    cerr<<"verified against seed "<<init.name<<" at "<<st.moves()<<" moves, r="<<r<<" -> "<<path<<endl;
                    hit++;
                }
                if(r<int(bests[id].size()))bests[id]=G::terms();
                if(r<=1)break;
                if(st.moves()>=nextcheck){
                    validate();nextcheck=st.moves()+audit;
                }
                const bool can_flip=shared[0]||shared[1]||shared[2];
                if(r<cap&&(!can_flip||cold>=wait||((rng()&63)==0))){
                    grow();cold=0;stall=0;
                }else if(!can_flip)break;
                else{
                    u32 accept=table[(step*8)/epoch];
                    if(!random_flip(accept,stall>4)){stall++;continue;}
                    cold++;stall=0;
                }
                int before=r;
                reduce((step&15)==15);
                if(r<before){
                    cold=0;back=0;
                    if(r<=start){
                        st.at_base++;
                        if(!seed_changed){
                            auto candidate=G::terms(),initial=init.s;
                            // Canonical projective form before comparing, not input ordering.
                            auto canon=[this](Scheme& v){
                                for(auto& t:v){u32 k=1;t[0]=normalize(t[0],k);t[1]=normalize(t[1],k);t[2]=scale(t[2],k);}
                                sort(v.begin(),v.end());
                            };
                            canon(candidate);canon(initial);
                            if(candidate!=initial){
                                seed_changed=true;st.distinct_base++;
                                if(st.distinct_base==1){
                                    validate();save(prefix+"_sample_"+init.name+".txt",candidate,B,n);
                                }
                                if(candidate.size()<=bests[id].size() && rng.pick(2))bests[id]=candidate;
                            }
                        }
                    }
                }else if(r==cap && ++back>max(16,epoch/3))break;
            }
            if(r<st.best){
                validate();st.best=r;hit++;
                save(prefix+"_"+init.name+".r"+to_string(r)+".txt",G::terms(),B,n);
            }
            if(r<int(bests[id].size()))bests[id]=G::terms();
            if(st.moves()==epoch_start)throw runtime_error("no legal move");
            if(st.moves()>=nextlog){
                validate();
                cerr<<prefix<<" "<<st.moves()<<" moves, best "<<st.best<<" in "
                    <<chrono::duration<double>(Clock::now()-t0).count()<<"s"<<endl;
                nextlog+=100000000;
            }
        }
        validate();
        double sec=chrono::duration<double>(Clock::now()-t0).count();
        ofstream out(prefix+".json");
        out<<setprecision(10)<<"{\n"
           <<"  \"base_bits\": "<<B<<", \"dimension\": "<<n<<", \"initial_rank\": "<<start<<", \"best_rank\": "<<st.best<<",\n"
           <<"  \"rng_seed\": "<<seed<<", \"budget\": "<<budget<<", \"moves\": "<<st.moves()<<", \"seconds\": "<<sec<<",\n"
           <<"  \"flips\": "<<st.flips<<", \"plus\": "<<st.plus<<", \"splits\": "<<st.splits<<", \"pair_merges\": "<<st.merges<<", \"linear_reductions\": "<<st.gauss<<",\n"
           <<"  \"restarts\": "<<st.restarts<<", \"peak_rank\": "<<st.peak<<", \"tabu_rejections\": "<<st.tabu<<", \"annealing_rejections\": "<<st.reject<<",\n"
           <<"  \"growth_with_extra_collision\": "<<st.linked<<", \"returns_to_base_or_lower\": "<<st.at_base<<", \"epochs_with_changed_base\": "<<st.distinct_base<<",\n"
           <<"  \"new_global_bests\": "<<hit<<", \"tensor_audits\": "<<st.checks<<", \"audit_interval\": "<<audit<<", \"max_slack\": "<<ceiling<<",\n"
           <<"  \"last_seed\": \""<<pool[lastseed].name<<"\", \"starts\": {";
        for(size_t k=0;k<pool.size();k++)out<<(k?",":"")<<"\n    \""<<pool[k].name<<"\": "<<starts[k];
        out<<"\n  }\n}\n";
        out.flush();require(out.good(),"cannot write log");
        cerr<<prefix<<": "<<st.moves()<<" moves, best "<<st.best<<" in "<<sec<<"s, "<<(st.moves()/sec/1.e6)<<" M/s\n";
    }
};
int main(int argc,char** argv){
    try{
        if(argc<7)throw runtime_error("usage: walk OUTPUT_PREFIX MOVES RNG_SEED AUDIT_INTERVAL MAX_SLACK SEEDS...");
        u64 budget=stoull(argv[2]),seed=stoull(argv[3]);
        int audit=stoi(argv[4]),cap=stoi(argv[5]);
        require(budget>0&&seed>0&&audit>0&&cap>0&&cap<=20,"invalid parameters");
        vector<Seed> pool;
        for(int i=6;i<argc;i++)pool.push_back(parse(argv[i]));
        auto call=[&]<int B,int W>(){
            require(pool[0].s.size()+1<W,"too many terms");
            Walk<B,W> g(seed);
            g.run(pool,budget,argv[1],seed,audit,cap);
        };
        if(pool.front().b==1){
            if(pool.front().s.size()>60)call.operator()<1,112>();else call.operator()<1,64>();
        }else if(pool.front().b==2){
            if(pool.front().s.size()<=20)call.operator()<2,32>();else call.operator()<2,64>();
        }else call.operator()<3,32>();
    }catch(const exception& e){cerr<<e.what()<<'\n';return 1;}
}
