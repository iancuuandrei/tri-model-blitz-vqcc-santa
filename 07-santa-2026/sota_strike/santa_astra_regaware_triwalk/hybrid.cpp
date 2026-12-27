// Re-schedule and continue annealing an alternate seed against the original
// reference length. Provenance stays explicit even if the schedule changes.
#define REG_LIB
#include "reg_triwalk.cpp"
struct Hybrid:RegWalk{
    using RegWalk::RegWalk;
    tuple<int,int,int> metric(){
        auto c=profile();int freq=0,sum=0;
        for(int i=0;i<p.n;++i){freq+=need[i]==c.peak;sum+=need[i];}
        return {c.peak,freq,sum};
    }
    void refine(int rounds){
        auto low=metric(),orig=low;
        Plan ans=p;
        for(int k=0;k<rounds;++k){
            p=ans;int target=max(1,get<0>(low)-1);
            if(k%3==2&&p.n>=16){
                profile();int h=0,n=0;
                for(int i=0;i<p.n;++i)if(need[i]>=target+1&&rng(++n)==0)h=i;
                int l=clamp(h-6,0,p.n-13);
                if(k%2)window(l,l+13);
                else cut(max(0,h-20),min(p.n,h+25),h,24);
            }
            optimize(12000+rng(9000),k%3?.48:2.5,.015,target,.04);
            auto z=metric();
            if(z<low){low=z;ans=p;}
        }
        p=ans;
        if(!emit(bestProg))throw runtime_error("invalid hybrid");
        best=p.n;
        if(p.n<(int)P.prog.size())save(prefix+"_"+P.id+".win");
        cout<<P.id<<","<<P.prog.size()<<","<<p.n<<","<<get<0>(orig)<<","<<get<1>(orig)<<","<<get<2>(orig)
            <<","<<get<0>(low)<<","<<get<1>(low)<<","<<get<2>(low)<<endl;
    }
};
int main(int argc,char**argv){
    if(argc<5)return 2;
    CPU_CLOCK=true;Puzzle p,alt;
    cerr<<nounitbuf;
    ifstream is(argv[1]);unordered_map<string,Puzzle> altP;
    while(readPuzzle(is,alt))altP[alt.id]=alt;
    if(altP.empty())throw runtime_error("no alternative rows");
    vector<Puzzle> jobs;
    while(readPuzzle(cin,p))if(altP.count(p.id))jobs.push_back(p);
    stable_partition(jobs.begin(),jobs.end(),[&](const Puzzle& a){return altP[a.id].prog.size()<a.prog.size();});
    cout<<"id,base,seed,old_peak,old_at_peak,old_area,new_peak,new_at_peak,new_area"<<endl;
    for(auto& q:jobs){
        rng.s=hsh(47939)^hash<string>{}(q.id);
        auto h=make_unique<Hybrid>(q);
        h->prefix=argv[2];
        auto &d=altP.at(q.id);
        if(q.start!=d.start||q.targets!=d.targets||q.L!=d.L||q.regs!=d.regs)throw runtime_error("puzzle mismatch");
        if(!h->init(d.prog)||!h->check())throw runtime_error("init");
        bool shorter=d.prog.size()<q.prog.size();
        if(shorter)h->refine(stoi(argv[3]));
        h->anneal(stod(argv[4])*(shorter?6:1),700,1);
    }
}