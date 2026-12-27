#include "ideal.hpp"
int main(int argc,char** argv){
    if(argc<4)return 2;
    Puzzle P;readPuzzle(cin,P);
    CPU_CLOCK=true;
    auto h=make_unique<Ideal>(P);auto& s=*h;
    if(!s.init(P.prog))return 2;
    if(argc>=5)s.getDAG(argv[4]);
    auto c=s.profile();int l=s.p.n,r=0;
    for(int i=0;i<s.p.n;++i)if(s.need[i]>48){l=min(l,i);r=max(r,i+1);}
    if(l>=r){if(s.p.n<(int)P.prog.size())s.save(string(argv[1])+".win");return 0;}
    int bound=stoi(argv[2]);double t=now();
    for(int a=l;a>=0;a--){
        if(s.before[a]>48)continue;
        int ret=s.solve(a,s.p.n,48,bound);
        cout<<P.id<<" from "<<a<<" status "<<(ret>0?"yes":ret<0?"unknown":"no")<<" states "<<s.states<<" farthest "<<s.depthBest<<" sec "<<now()-t<<endl;
        if(ret>0){
            if(s.p.n<(int)P.prog.size())s.save(string(argv[1])+".win");return 0;
        }
        if(now()-t>=stod(argv[3]))break;
    }
    return 0;
}