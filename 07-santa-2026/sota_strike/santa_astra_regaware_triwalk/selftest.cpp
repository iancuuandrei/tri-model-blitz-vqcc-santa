#define DEMAND_LIB
#include "demand.cpp"
#include "ideal.hpp"
#define require(b) do{if(!(b))throw runtime_error("selftest failed at "+to_string(__LINE__)+" " #b);}while(0)
static void checkTiny(){
    Puzzle t{"toy",{3,5,7},{9,59,13},5000,48,
        {{'+',0,1,3},{'*',0,0,4},{'*',2,3,5},{'+',0,5,6},{'+',1,3,7},{'*',3,4,8},{'/',8,3,9}}};
    // The duplicate final 9 collapses; use a different division for full n.
    t.prog.back()={'/',8,0,9};t.targets.push_back(24);
    auto h=make_unique<Ideal>(t);auto& s=*h;require(s.init(t.prog)&&s.check());
    Plan old=s.p; int n=s.p.n, checked=0;
    for(int l=0;l<n;++l)for(int r=l+1;r<=n;++r){
        s.p=old;s.profile();s.rebuildUsers();
        int bestCut=999;
        // Exact crossing number of all ideals consistent with [l,r).
        for(int mask=0;mask<(1<<(r-l));++mask){
            auto fixed=[&](int x){
                int j=s.ix[x];return j<l||(j<r&&bool(mask&(1<<(j-l))));
            };
            int nlive=0;bool ok=true;
            for(int j=0;j<s.nal;++j){
                int x=s.al[j];bool cross=false;
                for(int y:s.users[x]){if(fixed(y)&&!fixed(x))ok=false;cross|=!fixed(y);}
                nlive+=fixed(x)&&cross;
            }
            if(ok)bestCut=min(bestCut,nlive);
        }
        int cut=s.cut(l,r,(l+r)/2,0);
        require(cut==bestCut&&s.check());
        s.p=old;
        tuple<int,int,int> opt={999,999,999};
        sort(s.p.q+l,s.p.q+r);
        do{
            if(!s.check())continue;
            s.profile();int m=0,o=0,w=0;
            for(int i=l;i<r;++i){m=max(m,(int)s.need[i]);o+=max(0,s.need[i]-48);w+=s.need[i]>=48;}
            opt=min(opt,tuple{m,o,w});
        }while(next_permutation(s.p.q+l,s.p.q+r));
        s.p=old;auto ans=s.window(l,r);
        require(s.check()&&make_tuple(ans.peak,ans.over,ans.wall)==opt);
        for(int cap=1;cap<=n+2;++cap){
            s.p=old;s.profile();bool should=s.before[l]<=cap&&get<0>(opt)<=cap;
            int feasible=s.solve(l,r,cap,100000);
            require(feasible==(int)should);++checked;
        }
    }
    cout<<"PASS cut/window vs permutations and feasibility checks "<<checked<<endl;
}
static void checkReplay(Puzzle& P){
    auto h=make_unique<Demand>(P);auto& s=*h;
    require(s.init(P.prog)&&s.check());Cost c=s.profile();
    if(s.p.n==(int)P.prog.size()){
        Prog out;require(c.peak<=48&&s.emit(out)&&out.size()==P.prog.size());
        require(s.init(out)&&s.check());
    }else{
        require(P.id=="scored_0051"&&s.p.n==258&&c.peak==49&&c.over==7);
        s.findRoots();s.bankOffers();
        bool found=false;
        for(auto b:s.bank)if(b.w==15734&&s.val[b.u]==34911)found=true;
        cerr<<"inverse match "<<found<<" bank "<<s.bank.size()<<" crit "<<s.crit[s.look(34911)]<<endl;require(found);
        Plan save=s.p;int u=s.look(34911),v=s.look(828432153657958932ULL);
        for(u64 w:{15734ULL,24847023028ULL}){s.enumerate(w);s.addLight(w);}
        bool valid=s.warm(save,u,v,2,s.look(24847022886ULL));
        cerr<<"pair valid "<<valid<<" n "<<s.p.n<<" check "<<s.check()<<" calls "<<s.calls<<endl;
        require(valid&&s.p.n==257&&s.check());
        cout<<"PASS inverse division and joint substitution for "<<P.id<<" raw "<<s.p.n<<" peak "<<s.profile().peak<<endl;
    }
}
int main(){
    checkTiny();
    int n=0;Puzzle p;
    while(readPuzzle(cin,p)){checkReplay(p);++n;}
    cout<<"PASS source DAG, operand legality and emission "<<n<<endl;
}