// SPDX-License-Identifier: Apache-2.0
#include "rescue.h"
#include "panels.hpp"
#include <map>
#include <chrono>
#include <random>
using namespace r38;
static void check(){
    constexpr int N=1<<18;
    std::vector<uint8_t> d(N,255);d[0]=0;
    std::vector<unsigned> moves;
    for(int u=1;u<4;++u)for(int v=1;v<8;++v)for(int w=1;w<8;++w){
        unsigned x=0;
        for(int i=0;i<2;++i)for(int j=0;j<3;++j)if((u>>i)&(v>>j)&1)x|=w<<(3*(3*i+j));
        moves.push_back(x);
    }
    for(int k=0;k<6;++k)for(int x=0;x<N;++x)if(d[x]==k)
        for(auto v:moves)if(d[x^v]==255)d[x^v]=k+1;
    int yes=0,no=0,unk=0;std::map<int,int> routes;
    for(int x=1;x<N;++x){
        Term terms[16]{},out[16]{};int k=0;
        for(int i=0;i<2;++i)for(int j=0;j<3;++j){
            U w=(x>>(3*(3*i+j)))&7;
            if(w)terms[k++]={{1ULL<<i,1ULL<<j,w}};
        }
        assert(d[x]<=k);
        Proof38 ev;
        int n=rescue38(terms,k,out,ev,20000);
        if(n>=0){assert(n<k&&n>=d[x]&&same(terms,k,out,n));++yes;}
        else if(n==PROVED){assert(d[x]==k);++no;}else ++unk;
        ++routes[ev.route+10*ev.projected];
    }
    std::cout<<"bfs2x3x3 nonzero="<<N-1<<" yes="<<yes<<" no="<<no<<" unk="<<unk;
    for(auto [i,n]:routes)std::cout<<" route"<<i<<"="<<n;
    std::cout<<std::endl;
}
int main(int argc,char**argv){
    if(argc==1){check();return 0;}
    assert(argc==4);
    std::string name=argv[1],prefix=argv[2];long long cap=std::stoll(argv[3]);
    auto ps=read_parents(name.ends_with("38601")?"common/newparents.txt":"common/parents.txt");
    std::ifstream src("results/"+name+".tsv");std::ofstream f("results/"+prefix+name+".tsv"),g("results/"+prefix+name+".wins");
    assert(f&&g&&src);
    f<<"i pid k result route proj axis tested profiles nodes elapsed_ns\n";
    int cases=0,yes=0,no=0,bad=0,known=0;std::map<int,int> route;
    std::string l;std::getline(src,l);
    while(std::getline(src,l)){
        std::istringstream s(l);
        long long val[16];for(auto& u:val)s>>u;
        U seed;std::string str;s>>seed>>str;assert(s);
        int k=val[3],pid=val[1],old=val[7];
        if(old==PROVED)continue;
        int idx[16]{};std::replace(str.begin(),str.end(),',',' ');std::istringstream it(str);
        auto& p=ps[pid];Term in[16]{},out[16]{};
        for(int j=0;j<k;++j){it>>idx[j];assert(it&&idx[j]>=0&&idx[j]<p.n);in[j]=p.terms[idx[j]];}
        Proof38 ev;
        auto t=std::chrono::steady_clock::now();
        int n=cascade38(in,k,out,ev,old>=0?2000:cap);
        auto elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-t).count();
        if(n>=0)assert(n<k&&same(in,k,out,n));
        if(old>=0){
            ++known;if(n==PROVED){std::cerr<<"false negative on "<<name<<" index "<<val[0]<<std::endl;return 5;}
            continue;
        }
        ++cases;route[ev.route+10*ev.projected]++;
        if(n>=0){
            ++yes;g<<val[0]<<" "<<pid<<" "<<k<<" "<<n;
            for(int j=0;j<k;++j)g<<" "<<idx[j];
            for(int j=0;j<n;++j)for(auto x:out[j].m)g<<" "<<x;
            g<<"\n";
            if(p.n-k+n<p.base)std::cout<<"RECORD "<<name<<" "<<p.id<<" "<<val[0]<<std::endl;
        }else if(n==PROVED)++no;else ++bad;
        f<<val[0]<<" "<<pid<<" "<<k<<" "<<n<<" "<<ev.route<<" "<<ev.projected<<" "<<ev.mode<<" "<<ev.tested<<" "<<ev.profiles<<" "<<ev.nodes<<" "<<elapsed<<"\n";
    }
    std::cout<<name<<" preexisting="<<known<<" remaining="<<cases<<" yes="<<yes<<" no="<<no<<" unk="<<bad;
    for(auto [k,v]:route)std::cout<<" route"<<k<<"="<<v;
    std::cout<<std::endl;
}
