#include "pack.hpp"
int main(int argc,char**argv){
    Puzzle P;readPuzzle(cin,P);
    rng.s=stoull(argv[1])*0x9E3779B97F4A7C15ULL;
    auto h=make_unique<Solver>(P);auto &s=*h;if(!s.init(P.prog))return 2;
    double start=now();Plan low=s.p;Cost m=s.profile();
    cerr<<P.id<<" merged "<<s.p.n<<" initial peak "<<m.peak<<" over "<<m.over<<" wall "<<m.wall<<endl;
    for(int k=0;now()-start<atof(argv[2]);++k){
        s.p=(k%3?low:s.seed);
        double warm=.005*pow(2.,rng(6));
        double t= k%3? .1+2.0*rng.u():3.0+15*rng.u();
        int it=30000*(1+rng(15));
        s.optimize(it,t,.01,48,warm);
        auto c=s.profile();
        if(c.score()<m.score()||k%100==0)cerr<<"iter "<<k<<" ms "<<(now()-start)*1000<<" peak "<<c.peak<<" over "<<c.over<<" wall "<<c.wall<<" steps "<<s.steps<<endl;
        if(!s.check())return 3;
        if(c.score()<m.score()){m=c;low=s.p;}
        if(c.peak<=48){s.save(string(argv[3])+".win");return 0;}
    }
    return 1;
}
