// Local batch frontend for the installed slow-cooling engine. Same gcg
// cooling and configs. Limit the final schedule phase and keep the input on
// an equal cost. An unscheduled value set is never published as a program.
#define main archived_gcg_main
#include "gcg.cpp"
#undef main
int main(int argc,char**argv){
    if(argc!=9){cerr<<"bounded puzzles jobs cfg seconds threads output log schedule_seconds\n";return 1;}
    auto all=loadPuzzles(argv[1]);ifstream file(argv[2]),conf(argv[3]);
    double sec=stod(argv[4]);int nt=stoi(argv[5]);ofstream out(argv[6]),log(argv[7]);
    double packSec=stod(argv[8]);
    if(nt<1||nt>3||!file||!conf||!out||!log)return 2;
    Cfg cfg;conf>>cfg.name;string word;
    while(conf>>word){
        auto at=word.find('=');cfg.kv[word.substr(0,at)]=stod(word.substr(at+1));
    }
    vector<Job> jobs;
    while(file>>word){
        if(word!="J")return 3;
        Job j;int n;file>>j.id>>j.secs>>j.seed>>n;j.prog.resize(n);
        for(auto& x:j.prog)file>>x.op>>x.a>>x.b>>x.d;
        if(!file||!all.count(j.id)||validateProg(all.at(j.id),j.prog)!=n)return 4;
        jobs.push_back(move(j));
    }
    atomic<int> work{0};int total=0,saved=0,count=0,wins=0;
    mutex mu;
    log<<"id,source,raw,best,unfit,elapsed\n";
    auto worker=[&]{
        while(true){
            auto idx=work++;if(idx>=(int)jobs.size())break;
            const auto& j=jobs[idx];const auto &p=as_const(all).at(j.id);
            double t=nowSec();u64 r[48]={};
            copy(p.start.begin(),p.start.end(),r);
            vector<u64> s;for(auto x:j.prog){
                u64 a=r[x.a],b=r[x.b];r[x.d]=x.op=='+'?a+b:x.op=='-'?a-b:x.op=='*'?a*b:a/b;
                s.push_back(r[x.d]);
            }
            auto w=make_unique<GC>(p,j.seed*7919+13);
            w->jobSeed=j.seed;w->rbShare=.74;w->reuseRm=false;w->split2P=.25;w->multiP=.30;
            w->evMode=true;w->gcm=true;w->keepBest=true;w->setCfg(cfg);w->cap=3;w->rbUpP=.1;
            if(!w->loadSet(s))throw runtime_error(p.id);
            w->best=w->cost();w->bestSet=w->curSetOrdered();w->startLen=w->best;
            w->coolLoop(clk(),sec,w->shi,w->slo);
            w->gcMode=false;w->pruneAll(-1);
            int raw=w->cost();vector<Ins> ans;bool missed=false;
            if(w->shrBest<(int)s.size()&&validateProg(p,w->shrProg)==w->shrBest)ans=w->shrProg;
            if(raw<(ans.empty()?s.size():ans.size())){
                vector<Ins>b;
                if(w->place(b,packSec,4)&&validateProg(p,b)==(int)b.size()&&b.size()<(ans.empty()?s.size():ans.size()))ans=move(b);
                else missed=true;
            }
            lock_guard<mutex> lk(mu);
            total+=s.size();
            int score=ans.empty()?s.size():ans.size();
            if(score<(int)s.size()){
                saved+=s.size()-score;wins++;
                out<<"R "<<p.id<<' '<<s.size()<<' '<<score<<'\n';
                for(auto&x:ans)out<<x.op<<' '<<x.a<<' '<<x.b<<' '<<x.d<<'\n';
            }
            log<<p.id<<','<<s.size()<<','<<raw<<','<<score<<','<<missed<<','<<nowSec()-t<<'\n';
            if(++count%50==0){log.flush();out.flush();cerr<<count<<" jobs, "<<wins<<" improved, "<<saved<<" saved\n";}
        }
    };
    vector<thread> threads;for(int i=1;i<nt;i++)threads.emplace_back(worker);
    worker();for(auto&th:threads)th.join();
    cerr<<count<<" jobs finished. "<<total<<" -> "<<total-saved<<'\n';
}
