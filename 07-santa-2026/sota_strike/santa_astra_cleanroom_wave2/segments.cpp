// Shorter targeted walks in a cut-out part of the current scheduled graph.
// All operands required at the far boundary must be recreated inside the cut.
// A trial is evaluated on the *whole* graph, including both untouched sides.
#define WAVE_LIBRARY
#include "wave.cpp"
struct Pieces:Search {
    int windows=0,positive=0;
    void fit(double sec,Cfg cfg,double rb,double sample){
        Rng rng(key);
        const double deadline=clk()+sec;
        int offset=0;
        while(clk()<deadline){
            const auto g=base;
            const int n=g.nstart,m=g.nodes.size();
            int last[MV];fill(last,last+m,-1);
            for(int j=n;j<m;j++)last[g.nodes[j].a]=last[g.nodes[j].b]=j;
            // Keep each cut contiguous in the incumbent feasible order. Alternate
            // suffixes with prefixes, interiors, and one near-global window.
            int width=min<int>(m-n,64+rng(95));
            int left=n+rng(m-n-width+1);
            int type=(windows+offset)%6;
            if(type==0||type==4)left=m-width;
            if(type==1)left=n;
            if(type==5){
                left=n+rng(40);
                width=max(1,m-left-int(rng(40)));
            }
            int right=left+width;
            Puzzle sub;sub.id=p.id;sub.L=p.L;
            vector<u64> before,after,startset;
            for(int j=0;j<left;j++){
                if(last[j]>=left||(type==5&&j<n))sub.start.push_back(g.nodes[j].v);
                if(j>=n)before.push_back(g.nodes[j].v);
            }
            for(int j=left;j<right;j++){
                startset.push_back(g.nodes[j].v);
                if(g.nodes[j].target||last[j]>=right)sub.targets.push_back(g.nodes[j].v);
            }
            for(int j=right;j<m;j++)after.push_back(g.nodes[j].v);
            ++windows;
            if(sub.targets.empty()||sub.start.empty())continue;
            auto w=make_unique<GC>(sub,rng.next());
            w->reuseRm=false;w->rbShare=type==5?.61:rb;w->cap=3;w->rbUpP=.10;w->jobSeed=rng.next();
            w->setCfg(cfg);w->shrShare=0;
            if(!w->loadSet(startset))throw runtime_error("invalid window "+p.id);
            w->best=w->startLen=w->cost();w->bestSet=startset;
            double tim=min(deadline-clk(),type==5?.83:(.33+.52*rng.u()));
            if(tim<=0)break;
            int slices=max(1,int(ceil(tim/sample)));
            double hi=type==0?.45:type==1?1.6:type==2?.91:type==3?w->shi:type==4?3.5:.33;
            auto heat=[&](int j){return hi*pow(.012/hi,double(j)/slices);};
            int old=base.incumbent;
            for(int j=0;j<slices&&clk()<deadline;j++){
                double t=clk();
                w->coolLoop(t,tim/slices,heat(j),heat(j+1));
                elapsed+=clk()-t;peak=max(peak,w->cost()+int(before.size()+after.size()));
                if(j+1==slices){w->gcMode=false;w->pruneAll(-1);}
                vector<u64> snap=before,mid=w->curSetOrdered();
                snap.insert(snap.end(),mid.begin(),mid.end());snap.insert(snap.end(),after.begin(),after.end());
                inspect(snap,(j+1==slices)?.045:.017,false);
            }
            if(base.incumbent<old){positive++;if(type==0||type==4)offset--;}
        }
    }
};
int main(int argc,char**argv){
    ios::sync_with_stdio(false);cin.tie(nullptr);cerr<<nounitbuf;gCpuClk=true;
    if(argc!=6)return 2;
    ifstream f(argv[1]);Cfg cfg;string s;f>>cfg.name;
    while(f>>s){size_t k=s.find('=');cfg.kv[s.substr(0,k)]=stod(s.substr(k+1));}
    if(!cfg.kv.count("shi"))return 3;
    for(int k=1;;k++){
        Pieces h;if(!h.base.read(cin,k))break;
        h.init(stoull(argv[3]));
        if(h.start<110)throw runtime_error("short row");
        h.fit(stod(argv[2]),cfg,stod(argv[4]),stod(argv[5]));
        cerr<<"F "<<h.p.id<<" "<<h.start<<" "<<h.base.incumbent<<" "<<h.low<<" "<<h.mixed<<" "<<h.peak<<" "<<h.probes<<" "<<h.packed<<" "<<h.beam<<" "<<h.cold<<" "<<h.snap<<" "<<h.bestExcess<<" "<<h.elapsed<<" "<<h.packing<<" "<<clk()-h.wallStart<<" "<<h.windows<<" "<<h.positive<<endl;
    }
}
