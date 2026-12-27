#include "dictionary.hpp"
#include "beam.hpp"
#ifdef USE_CUDA
#include "cuda_host.hpp"
#endif
struct Stats {
    U roots=0,probes=0,cand=0,saved=0;
};
Stats search_cpu(Graph& g,Table& pairs){
    int initial=g.incumbent;Stats st;
    Rows leaf,pv;
    schedule::accept(g,{},"deduplicate",50000);
    for(;;){
        bool restart=false;
        for(auto& c:g.cones(3)){
            st.roots++;
            U target=g.nodes[c.r].v;
            pairs.build(c.leaf,g.L);
            leaf.prepare(c.leaf,g.L);
            vector<pair<string,Path>> candidates;
            if(auto r=pairs.find(target))candidates.push_back({"one",{*r}});
            st.probes+=scan(pairs,target,leaf,g.L,[&](U a,Recipe p){
                candidates.push_back({"H2",{p,derive(target,p.z,a)}});
            });
            if(c.cut.size()>=4){
                pv.prepare(pairs.val,g.L);
                st.probes+=scan(pairs,target,pv,g.L,[&](U a,Recipe p){
                    if(p.z<=a)candidates.push_back({"split11",{*pairs.find(a),p,derive(target,p.z,a)}});
                });
                for(U a:c.leaf)ops(target,a,g.L,[&](U y){
                    if(target==y)return;
                    st.probes+=scan(pairs,y,leaf,g.L,[&](U b,Recipe p){
                        candidates.push_back({"H3",{p,derive(y,p.z,b),derive(target,y,a)}});
                    });
                });
            }
            st.cand+=candidates.size();
            for(auto& [label,p]:candidates)if(schedule::accept(g,p,label,800)){
                restart=true;break;
            }
            if(restart)break;
        }
        if(!restart)break;
    }
    st.saved=initial-g.incumbent;return st;
}
void test_cpu(){
    mt19937_64 rng(429009);
    constexpr U L=1000000000000000000ULL;
    vector<U> edge={1,2,3,7,9,10,64,256,1ULL<<32,1ULL<<63,L,L-1,~0ULL};
    U tests=0;
    auto test=[&](U n,U d){
        U actual=Magic(d).div(n);tests++;
        if(actual!=(n%d?0:n/d))throw runtime_error("arithmetic");
    };
    for(U d:edge)for(U x:edge)test(x,d);
    for(U j=0;j<1000000;j++){
        U d=1+rng()%L;test(rng(),d);test(d*(1+rng()%(L/d)),d);
    }
    auto d=make_unique<Table>();
    int scans=0;
    for(int rep=0;rep<12;rep++){
        vector<U> a={1,2,3,5,7,L,L-1};
        for(int i=0;i<64+rep;i++)a.push_back(1+rng()%(i%2?10000:L));
        d->build(a,L);
        set<U> ref;
        for(U x:a)for(U y:a)ops(x,y,L,[&](U v){ref.insert(v);});
        for(U v:a)ref.erase(v);
        if(ref.size()!=d->val.size())throw runtime_error("dictionary size");
        for(U v:ref)if(!d->find(v)||!valid(*d->find(v),L))throw runtime_error("pair");
        Rows r;r.prepare(a,L);
        for(U z:a){
            multiset<pair<U,U>> want,got;
            for(U x:a)ops(x,z,L,[&](U y){if(ref.count(y))want.emplace(x,y);});
            scan(*d,z,r,L,[&](U x,Recipe y){got.emplace(x,y.z);});
            if(want!=got)throw runtime_error("AVX mismatch");
            scans++;
        }
    }
    // Probe trace is built before starting the timer. Count actual legal probes.
    vector<U> a;for(int i=0;i<223;i++)a.push_back(1+rng()%(i%2?1000000:L));
    d->build(a,L);Rows v;v.prepare(d->val,L);
    U probes=0,hits=0;
    double start=secs();
    for(int j=0;j<1536;j++)probes+=scan(*d,1+rng()%L,v,L,[&](U x,Recipe y){hits+=x^y.z;});
    double t=secs()-start;
    cout<<"SELFTEST div="<<tests<<" AVX_scans="<<scans<<" errors=0 probes="<<probes<<" seconds="<<t<<" Mprobes_per_s="<<probes*1e-6/t<<" checksum="<<hits<<endl;
}
int main(int argc,char** argv){
    ios::sync_with_stdio(false);cin.tie(nullptr);
    string mode=argc>1?argv[1]:"test";
    if(mode=="test"){test_cpu();return 0;}
    int first=argc>2?stoi(argv[2]):1,last=argc>3?stoi(argv[3]):300;
    if(first<1||last>1000||first>last)throw runtime_error("rank range");
    filesystem::create_directories("wins");
    ifstream f(argc>4?argv[4]:"cases.txt");
    vector<Graph> a;
    for(int i=1;i<=last;i++){
        Graph g;if(!g.read(f,i))throw runtime_error("missing cases");
        if(i>=first)a.push_back(move(g));
    }
#ifdef USE_CUDA
    if(mode=="gpu"||mode=="deep"||mode=="checkgpu"){gpu_run(a,mode);return 0;}
#endif
    if(mode!="cpu")throw runtime_error("mode");
    atomic<int> index=0;
    auto run=[&](){
        auto t=make_unique<Table>();
        for(;;){
            size_t i=index++;if(i>=a.size())break;
            auto& g=a[i];double start=secs();
            Stats s=search_cpu(g,*t);
            osyncstream(cout)<<"CPU "<<g.rank<<" "<<g.id<<" "<<s.roots<<" "<<s.probes<<" "<<s.cand<<" "<<s.saved<<" "<<secs()-start<<endl;
        }
    };
    int workers=clamp(atoi(getenv("SNIPER_WORKERS")?getenv("SNIPER_WORKERS"):"2"),1,3);
    vector<jthread> threads;
    for(int i=1;i<workers;i++)threads.emplace_back(run);
    run();
}
