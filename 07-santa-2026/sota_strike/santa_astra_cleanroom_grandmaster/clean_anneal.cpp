#define main gc_upstream
#include "gcg.cpp"
#undef main
int main(int argc,char** argv){
    ios::sync_with_stdio(false);cin.tie(nullptr); cerr<<nounitbuf;
    if(argc!=9){cerr<<"clean_anneal puzzles seconds threads shi slo rb rng tries < jobs\n";return 1;}
    auto puzzles=loadPuzzles(argv[1]);
    double sec=stod(argv[2]),hi=stod(argv[4]),lo=stod(argv[5]),rb=stod(argv[6]); int nth=stoi(argv[3]),tries=stoi(argv[8]);u64 seed=stoull(argv[7]);
    if(nth<1||nth>3||sec<=0) return 2;
    vector<Job> jobs;string tag,op;
    while(cin>>tag&&tag=="J"){
        Job j; int n;cin>>j.id>>j.secs>>j.seed>>n;j.prog.resize(n);
        for(auto& x:j.prog){cin>>op>>x.a>>x.b>>x.d;x.op=op[0];}
        if(!cin||validateProg(puzzles.at(j.id),j.prog)!=n) throw runtime_error("invalid input "+j.id);
        jobs.push_back(move(j));
    }
    gCpuClk=true;tscHz();
    atomic<int> idx=0;mutex out;
    auto run=[&](){
        for(;;){
            size_t k=idx++;if(k>=jobs.size())break;
            auto& j=jobs[k]; auto& p=puzzles.at(j.id); double t=clk();
            vector<u64> r=p.start,v;r.resize(48);
            for(auto& [op,a,b,d]:j.prog){
                u64 x=r[a],y=r[b]; r[d]=op=='+'?x+y:op=='-'?x-y:op=='*'?x*y:x/y; v.push_back(r[d]);
            }
            if(v.size()+p.start.size()+15>=MV)continue;
            int lim=j.prog.size(),raw=lim;vector<Ins> best;
            auto w=make_unique<GC>(p,j.seed*7919+seed);
            if(!w->loadSet(v))throw runtime_error("load "+j.id);
            w->reuseRm=false;w->rbShare=rb;w->cap=3;w->rbUpP=.075;w->oDeep=1;w->oH=1;w->oM=150;w->oRmCap=9;
            w->best=lim;w->startLen=lim;w->jobSeed=j.seed;w->shrShare=0;w->gHot=.67;
            auto test=[&](GC& s,double budget){
                s.gcMode=false;s.pruneAll(-1);int c=s.cost();raw=min(raw,c);
                if(c>=lim)return;
                vector<Ins> o;
                if(s.place(o,budget,4)&&validateProg(p,o)==(int)o.size()&&(int)o.size()<lim){
                    lim=o.size();best=move(o);
                }
            };
            test(*w,0.013);
            for(int q=0;q<tries;q++){
                if(q&& !w->loadSet(v))throw runtime_error("restart");
                w->coolLoop(clk(),sec*j.secs,hi,lo);
                test(*w,min(.065,sec*.17));
            }
            lock_guard<mutex> lk(out);
            if(!best.empty()){
                cout<<"R "<<j.id<<" "<<j.prog.size()<<" "<<best.size()<<"\n";
                for(auto& [op,a,b,d]:best)cout<<op<<" "<<a<<" "<<b<<" "<<d<<"\n";
                cout.flush();
            }
            cerr<<j.id<<" "<<j.prog.size()<<" "<<lim<<" "<<raw<<" adds "<<w->nAdd<<" rb "<<w->nRb<<" cpu "<<clk()-t<<endl;
        }
    };
    vector<thread> th;for(int i=1;i<nth;i++)th.emplace_back(run);run();for(auto& x:th)x.join();
}