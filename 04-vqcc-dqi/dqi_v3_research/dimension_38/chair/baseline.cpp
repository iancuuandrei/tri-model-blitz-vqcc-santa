// SPDX-License-Identifier: Apache-2.0
#include "../common/dataset.hpp"
#include <chrono>
using namespace r38;
int main(int argc,char**argv){
    assert(argc==3);
    auto ps=read_parents();auto cases=panel(ps,std::stoull(argv[1]));
    std::ofstream f(argv[2]);assert(f);
    f<<"i pid rep target rank base k seed a b c d0 d1 d2 dmax ab area first used attempts skips result\n";
    int total=0;
    auto s=std::chrono::steady_clock::now();
    for(auto c:cases){
        const auto&p=ps[c.pid];
        Term t[16]{},out[16]{};int idx[16]{};
        pick(c,p,t,idx,windows37::select);
        int j=0,count=0,skips=0,first=-4;
        Profile r(t,c.k);
        int n=legacy(t,c.k,out,j,count,skips,first);
        if(n>=0)assert(n<c.k&&n>=r.dmax&&same(t,c.k,out,n));
        assert((first==-3)==(r.ab>13));
        f<<total++<<' '<<c.pid<<' '<<c.rep<<' '<<p.id<<' '<<p.n<<' '<<p.base<<' '<<c.k<<' '<<c.seed<<' ';
        for(int v:r.r)f<<v<<' ';
        for(int v:r.d)f<<v<<' ';
        f<<r.dmax<<' '<<r.ab<<' '<<r.area<<' '<<first<<' '<<j<<' '<<count<<' '<<skips<<' '<<n<<'\n';
    }
    std::cout<<"inputs="<<total<<" elapsed="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-s).count()<<std::endl;
}
