// SPDX-License-Identifier: Apache-2.0
#include "pipeline.hpp"
#include "panels.hpp"
#include <chrono>
#include <map>
#include <set>
#include <string>
#include <ctime>
#include <cstring>
#include <iomanip>
using namespace r38;
using Timer=std::chrono::steady_clock;
static uint64_t nanos(){return std::chrono::duration_cast<std::chrono::nanoseconds>(Timer::now().time_since_epoch()).count();}
static void print_terms(std::ostream& f,Term* t,int k){
    for(int i=0;i<k;++i)for(int j=0;j<3;++j)f<<" "<<t[i].m[j];
}
int main(int argc,char**argv){
    assert(argc>=5);
    int which=std::stoi(argv[1]);int policy=std::stoi(argv[2]);U key=std::stoull(argv[3]);
    std::string name=argv[4];auto ps=read_parents(argc>=6?argv[5]:"common/parents.txt");
    auto cases=cases38(ps,key);
    std::ofstream f("results/"+name+".tsv"),g("results/"+name+".wins");
    assert(f&&g);f<<"i pid rep k ab d before result lane peeled locald h branch tests elapsed_ns selector_ns seed indices\n";
    int total=0,yes=0,no=0,unk=0,newrecord=0,terms=0;
    uint64_t overall=nanos(),selection=0,runtime=0;
    for(auto c:cases){
        auto&p=ps[c.pid]; Term t[16]{},out[16]{};int idx[16]{};
        Trace trace;uint64_t s=nanos();
        pick(c,p,t,idx,which==1?choose38:windows37::select);
        uint64_t dt=nanos()-s;selection+=dt;
        s=nanos();int n;
        if(policy==-1){
            int used=0,count=0,skips=0,first;
            n=legacy(t,c.k,out,used,count,skips,first);
        }else n=solve38(t,c.k,out,trace,policy);
        uint64_t tns=nanos()-s;runtime+=tns;
        Profile pr(t,c.k);
        if(n>=0){
            assert(n<c.k&&n>=pr.dmax&&same(t,c.k,out,n));
            bool skip[192]{};
            for(int i=0;i<c.k;++i)skip[idx[i]]=true;
            Term repl[192];int nr=0;
            for(int i=0;i<p.n;++i)if(!skip[i])repl[nr++]=p.terms[i];
            for(int i=0;i<n;++i)repl[nr++]=out[i];
            assert(nr==p.n-c.k+n&&same(p.terms.data(),p.n,repl,nr));
            g<<total<<" "<<c.pid<<" "<<c.k<<" "<<n;
            for(int j=0;j<c.k;++j)g<<" "<<idx[j];
            print_terms(g,out,n);g<<"\n";
            if(nr<p.base){++newrecord;std::cout<<"NEW "<<p.id<<" "<<nr<<" i="<<total<<std::endl;}
            ++yes;terms+=c.k-n;
        }else if(n==PROVED)++no;
        else {assert(n==UNKNOWN);++unk;}
        f<<total++<<' '<<c.pid<<' '<<c.rep<<' '<<c.k<<' '<<pr.ab<<' '<<pr.dmax<<' '<<p.n<<' '<<n
          <<' '<<trace.lane<<' '<<trace.peeled<<' '<<trace.d<<' '<<trace.h<<' '<<trace.branch<<' '<<trace.tests<<' '<<tns<<' '<<dt<<' '<<c.seed<<' ';
        for(int j=0;j<c.k;++j)f<<(j?",":"")<<idx[j];
        f<<'\n';
    }
    assert(f&&g);
    std::cout<<"name="<<name<<" total="<<total<<" shorter="<<yes<<" terms="<<terms<<" proved="<<no<<" unresolved="<<unk<<" record="<<newrecord
    <<" time_ms="<<(nanos()-overall)/1000000.<<" select_ms="<<selection/1000000.<<" solve_ms="<<runtime/1000000.<<std::endl;
}
