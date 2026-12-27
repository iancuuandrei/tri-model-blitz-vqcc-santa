// Integrate an unchanged GC transition kernel with a separate physical
// incumbent, min-cut recipe crossover and warm-started register scheduling.
#include <bits/stdc++.h>
#include <x86intrin.h>
#include "beam.hpp"
#pragma GCC diagnostic ignored "-Wreturn-type"
#define main unused_library_main
namespace {
#include "gcg.cpp"
}
#undef main
#include "fusion.hpp"
#ifdef REGENERATE
#include "regenerate.hpp"
#endif
struct Search {
    Graph base;
    Puzzle p;
    int start,low=9999,mixed=9999,peak=0,probes=0,packed=0,beam=0,cold=0,snap=0,admitted=0;
    int bestExcess=100000;
    u64 key;
    unique_ptr<GC> sched,copySet;
    unordered_map<U,int> attempts;
    double packing=0,elapsed=0,wallStart=0;
    vector<u64> values(const Graph& g){
        vector<u64> v;
        for(int i=g.nstart;i<(int)g.nodes.size();i++)v.push_back(g.nodes[i].v);
        return v;
    }
    void init(u64 seed){
        p.id=base.id;p.L=base.L;
        start=base.incumbent;low=mixed=start;
        for(int i=0;i<(int)base.nodes.size();i++){
            auto d=base.nodes[i];if(d.target)p.targets.push_back(d.v);
            if(i<base.nstart)p.start.push_back(d.v);
        }
        key=seed+stoll(p.id.substr(7))*7919;
        sched=make_unique<GC>(p,key+1);copySet=make_unique<GC>(p,key+5);
        wallStart=clk();
    }
    void accept(const Program& out,string method){
        vector<Ins> phys;
        auto r=p.start;r.resize(48);
        Graph next;next.id=p.id;next.L=p.L;next.regs=48;next.nstart=base.nstart;next.rank=base.rank;next.incumbent=out.size();
        if(next.incumbent>=base.incumbent)throw runtime_error("cost");
        for(int j=0;j<next.nstart;j++){next.nodes.push_back({r[j]});next.ix.emplace(r[j],j);}
        for(auto [o,x,y,d]:out){
            phys.push_back({o,x,y,d});
            u64 u=r[x],v=r[y];r[d]=o=='+'?u+v:o=='-'?u-v:o=='*'?u*v:u/v;
            if(!next.ix.count(r[d])){
                int a=next.ix.at(u),b=next.ix.at(v);
                next.ix[r[d]]=next.nodes.size();next.nodes.push_back({r[d],a,b,o});
            }
        }
        if(validateProg(p,phys)!=(int)out.size())throw runtime_error("emission");
        for(auto t:p.targets)next.nodes[next.ix.at(t)].target=true;
        next.users();
        cout<<"R "<<p.id<<" "<<base.incumbent<<" "<<out.size()<<"\n";
        for(auto [o,x,y,d]:out)cout<<o<<" "<<x<<" "<<y<<" "<<d<<"\n";
        cout.flush();
        cerr<<"W "<<p.id<<" "<<base.incumbent<<" "<<out.size()<<" "<<method<<" "<<clk()-wallStart<<endl;
        base=move(next);++admitted;attempts.clear();
    }
    bool warm(Graph& h,int iters,double budget,Program& out){
        auto& e=*sched;
        if(!e.loadSet(values(h)))throw runtime_error("warm failed");
        e.schedBuild();
        auto& S=e.sc;Sched2 a(e);
        a.k=S.k;a.N=S.N;a.n=a.N-a.k;
        a.ch.assign(a.N,-1);a.isT.resize(a.N);
        int ids[MV];
        for(int i=0;i<S.N;i++){ids[S.slotOf[i]]=i;a.isT[i]=e.isT[S.slotOf[i]];}
        for(int i=h.nstart;i<(int)h.nodes.size();i++){
            auto d=h.nodes[i];int u=ids[e.look(d.v)],l=ids[e.look(h.nodes[d.a].v)],r=ids[e.look(h.nodes[d.b].v)];
            a.seq.push_back(u);
            for(int j=0;j<(int)S.opts[u].size();j++){
                auto o=S.opts[u][j];
                if((o.p==l&&o.q==r)||((o.op=='+'||o.op=='*')&&o.p==r&&o.q==l)){a.ch[u]=j;break;}
            }
            if(a.ch[u]<0)throw runtime_error("warm recipe");
        }
        vector<Ins> o;
        double end=clk()+budget;
        bool ok=a.anneal(iters,.95,.055,end);
        if(!ok){
            a.full();bestExcess=min(bestExcess,a.ov);
            if(a.ov<=10&&clk()<end)ok=a.anneal(30000,1.8,.15,end);
        }
        if(ok){a.exportOrder();ok=e.schedEmit(o);}
        if(!ok){
#ifdef REGENERATE
            if(h.incumbent+1<base.incumbent){
                a.full();
                if(a.ov<=500){
                    Regenerate repair(a);
                    return repair.split(base.incumbent,clk()+.002,out);
                }
            }
#endif
            return false;
        }
        out.clear();for(auto r:o)out.push_back({r.op,r.a,r.b,r.d});return true;
    }
    bool probe(Crossover& c,const vector<char>& choose,bool final,double stop){
        int dist=0;U code=0;
        auto cand=c.mix(choose,base.incumbent,dist,code);if(!cand)return false;
        auto& h=*cand;mixed=min(mixed,h.incumbent);
        if(attempts[code]++>=(final?3:1))return false;
        probes++;
        Program out;
        if(h.schedule(out,3)){accept(out,"direct");return true;}
        if(clk()>stop)return false;
        double dur=final?.034:dist>35?.003:.009;
        if(warm(h,final?72000:dist>35?6500:18000,min(stop-clk(),dur),out)){
            packed++;accept(out,(int)out.size()>h.incumbent?"regenerate":"warm");return true;
        }
        if(h.nodes.size()<=320&&clk()<stop&&(dist<=9||final)){
            schedule::Beam pack(h);
            if(pack.solve<true>(128,36,0,out)==h.incumbent||pack.solve<false>(128,32,0,out)==h.incumbent){
                beam++;accept(out,"beam");return true;
            }
        }
        return false;
    }
    void inspect(const vector<u64>& v,double budget,bool final){
        double t0=clk(),stop=t0+budget;snap++;
        auto& q=*copySet;
        if(!q.loadSet(v))throw runtime_error("lost closure");
        q.pruneAll(-1);low=min(low,q.cost());
        for(int turn=0;turn<4;turn++){
            Crossover c(base,q);bool win=false;
            auto test=[&](auto x){return probe(c,x,final,stop);};
            // Favor localized substitutions before attempting the entire new DAG.
            for(int w:{27,10,3,1,0}){
                if(clk()>=stop)break;
                if(test(c.choose(w))){win=true;break;}
            }
            if(!win&&clk()<stop)win=test(vector<char>(c.a.size(),1));
            if(!win&&clk()<stop){
                for(int i=c.diff.size();i>1;i--)swap(c.diff[i-1],c.diff[q.rng(i)]);
                int tries=0;
                for(int x:c.diff){
                    if(clk()>=stop||++tries>(final?64:12))break;
                    vector<char> pick(c.a.size(),0);pick[x]=1;
                    if(test(pick)||test(c.choose(24,x))||test(c.choose(6,-1,x))){win=true;break;}
                }
            }
            if(!win||clk()>=stop)break;
        }
        if(q.cost()<base.incumbent&&stop-clk()>.002){
            vector<Ins> out;
            if(q.place(out,stop-clk(),final?6:1)&&validateProg(p,out)==(int)out.size()&&(int)out.size()<base.incumbent){
                Program pr;for(auto r:out)pr.push_back({r.op,r.a,r.b,r.d});cold++;accept(pr,"cold");
            }
        }
        packing+=clk()-t0;
    }
    void run(Cfg& cfg,double sec,double rb,double step,vector<vector<u64>>& imports){
        for(auto& v:imports)inspect(v,.32,true);
        if(sec<=0)return;
        auto w=make_unique<GC>(p,key);auto v=values(base);
        w->reuseRm=false;w->rbShare=rb;w->cap=3;w->rbUpP=.1;w->jobSeed=key;
        w->setCfg(cfg);w->shrShare=0; // whole-set shrink replaced by inspect(), using a separate GC copy
        if(!w->loadSet(v))throw runtime_error("initial "+p.id);
        w->best=w->startLen=w->cost();w->bestSet=v;
        peak=w->cost();
        // One geometric cooling curve. Keep the same live value set, incidence
        // matrix, pair table, rebuild statistics, and RNG across all samples.
        int slices=max(1,int(ceil(sec/step)));
        vector<u64> bestRaw;
        auto heat=[&](int j){return w->shi*pow(w->slo/w->shi,double(j)/slices);};
        for(int j=0;j<slices;j++){
            double t=clk();
            w->coolLoop(t,sec/slices,heat(j),heat(j+1));
            elapsed+=clk()-t;peak=max(peak,w->cost());
            int old=low;
            inspect(w->curSetOrdered(),min(.038,step*.19),false);
            if(low<old||bestRaw.empty())bestRaw=copySet->curSetOrdered();
        }
        w->gcMode=false;w->pruneAll(-1);
        inspect(w->curSetOrdered(),min(.19,sec*.13),true);
        if(!bestRaw.empty()&&low<base.incumbent)inspect(bestRaw,min(.28,sec*.12),true);
        if(low<base.incumbent&&!bestRaw.empty()){
            cout<<"V "<<p.id<<" "<<bestRaw.size();for(auto x:bestRaw)cout<<" "<<x;cout<<"\n"<<flush;
        }
    }
};
#ifndef WAVE_LIBRARY
int main(int argc,char** argv){
    ios::sync_with_stdio(false);cin.tie(nullptr);cerr<<nounitbuf;gCpuClk=true;
    if(argc<6)throw runtime_error("wave config secs seed rb sample [raw files to recover] < cases");
    ifstream cfgFile(argv[1]);Cfg cfg;string s;cfgFile>>cfg.name;
    while(cfgFile>>s){size_t k=s.find('=');cfg.kv[s.substr(0,k)]=stod(s.substr(k+1));}
    if(!cfg.kv.count("shi")||!cfg.kv.count("slo"))throw runtime_error("config");
    map<string,vector<vector<u64>>> imports;
    for(int k=6;k<argc;k++){
        ifstream f(argv[k]);string line;
        while(getline(f,line)){
            istringstream a(line);string tag,id;int n,old;
            if(!(a>>tag>>id))continue;
            if(tag=="V")a>>n;else if(tag=="U")a>>old>>n;else continue;
            if(n<1||n>500)continue;
            vector<u64> v(n);for(auto& x:v)a>>x;
            if(a)imports[id].push_back(move(v));
        }
    }
    for(int k=1;;k++){
        Search h;if(!h.base.read(cin,k))break;
        h.init(stoull(argv[3]));
        h.run(cfg,stod(argv[2]),stod(argv[4]),stod(argv[5]),imports[h.p.id]);
        cerr<<"F "<<h.p.id<<" "<<h.start<<" "<<h.base.incumbent<<" "<<h.low<<" "<<h.mixed<<" "<<h.peak<<" "<<h.probes<<" "<<h.packed<<" "<<h.beam<<" "<<h.cold<<" "<<h.snap<<" "<<h.bestExcess<<" "<<h.elapsed<<" "<<h.packing<<" "<<clk()-h.wallStart<<endl;
    }
}
#endif
