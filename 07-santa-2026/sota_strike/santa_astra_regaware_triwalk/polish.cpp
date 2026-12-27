#define REG_LIB
#include "reg_triwalk.cpp"
int main(int argc,char** argv){
    if(argc<5)return 2;
    Puzzle P;readPuzzle(cin,P);
    CPU_CLOCK=true;
    rng.s=hsh(stoull(argv[2]));
    auto h=make_unique<RegWalk>(P);auto& s=*h;
    if(!s.init(P.prog))return 2;
    s.prefix=argv[3];s.getDAG(argv[1]);s.trace=true;
    double st=now(),secs=stod(argv[4]);Plan seed=s.p,low=s.p;auto c0=s.profile();s.record(c0);
    for(int k=0;now()-st<secs;++k){
        s.p=(k%4==0?seed:low);
        if(k%3==0)s.repair(5,5000);
        double t=k%4==0?1+rng.u()*8:.12+rng.u()*.93;
        s.optimize(30000+rng(180000),t,.015,48,.003*pow(2,rng(6)));
        auto c=s.profile();
        if(!s.check())throw runtime_error("polish invalid");
        if(c.score()<c0.score()||k%75==0)cerr<<"iter "<<k<<" "<<c.peak<<" "<<c.over<<" "<<c.wall<<" "<<now()-st<<endl;
        if(c.score()<c0.score()){low=s.p;c0=c;s.putDAG(s.prefix+".polished");}
        if(c.peak<=48){s.record(c);return 0;}
    }
    return 0;
}