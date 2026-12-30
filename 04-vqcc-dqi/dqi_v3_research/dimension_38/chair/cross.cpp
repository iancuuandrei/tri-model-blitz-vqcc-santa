// SPDX-License-Identifier: Apache-2.0
#include "rescue.h"
#include "panels.hpp"
#include <cassert>
#include <iostream>
#include <random>
#include <sstream>
#include <fstream>
using namespace r38;
int main(){
    std::mt19937_64 rnd(381771001);
    int known=0,opened=0,hit=0,passed=0,route4=0,no=0;
    for(int q=0;q<1800;++q){
        const int a=3+rnd()%4,b=4+rnd()%3,c=4+rnd()%4;
        const int k=10+rnd()%5;
        Term in[16]{},out[16]{};
        int shape[3]={a,b,c};
        U basis[3][16]{};
        for(int j=0;j<3;++j)for(int i=0;i<shape[j];++i)
            basis[j][i]=(1ULL<<(i+52))^(rnd()&((1ULL<<52)-1));
        for(int j=0;j<3;++j)for(int i=0;i<k;++i){
            for(unsigned t=1+rnd()%((1<<shape[j])-1);t;t&=t-1)in[i].m[j]^=basis[j][std::countr_zero(t)];
        }
        auto p=in[k-3],s=in[k-2];
        if(p.m[0]!=s.m[0]&&p.m[1]!=s.m[1]&&p.m[2]!=s.m[2]){
            in[k-3].m[0]^=s.m[0];in[k-2].m[2]^=p.m[2];
            in[k-1]={{s.m[0],p.m[1]^s.m[1],p.m[2]}};
        }else in[k-1]=p;
        Proof38 ev;
        int n=rescue38(in,k,out,ev,2000);
        assert(n!=PROVED);++known;
        if(n>=0){assert(same(in,k,out,n));++hit;}
        auto t=Profile(in,k);
        // Additional tests exercise four-dimensional quotient enumeration.
        if(t.dmax+5==k && t.area-t.dmax<=10 && t.area-t.dmax>=4 && q<500){
            ++opened;
            n=rescue38(in,k,out,ev,1000000);
            assert(n!=PROVED);
            if(n>=0){assert(same(in,k,out,n));route4+=ev.route==8;}
        }
    }
    for(std::string key:{"38100","38601"}){
        auto ps=read_parents(key=="38100"?"common/parents.txt":"common/newparents.txt");
        std::string base="results/sameB_"+key+".tsv",final="results/cert_sameB_"+key+".tsv";
        std::ifstream s(base),f(final);assert(s&&f);std::string l;std::getline(s,l);std::getline(f,l);
        while(std::getline(s,l)){
            std::istringstream x(l);long long v[16];for(auto& u:v)x>>u;
            if(v[7]!=UNKNOWN)continue;
            U seed;std::string str;x>>seed>>str;assert(x);
            std::replace(str.begin(),str.end(),',',' ');std::istringstream ix(str);
            Term in[16]{},out[16]{};
            for(int j=0;j<v[3];++j){int k;ix>>k;assert(ix);in[j]=ps[v[1]].terms[k];}
            std::string next;std::getline(f,next);std::istringstream answer(next);
            int i,p,k,r;answer>>i>>p>>k>>r;assert(answer&&i==v[0]&&p==v[1]&&k==v[3]);
            Proof38 ev;Trace tr;
            int n=combined38(in,k,out,tr,ev,60000000);
            assert(n==r&&n!=UNKNOWN);if(n>=0)assert(same(in,k,out,n));else ++no;
            ++passed;
        }
        assert(!std::getline(f,l));
    }
    std::cout<<"planted="<<known<<" recovered="<<hit<<" false_exclusions=0 four_eligible="<<opened<<" four_witness="<<route4
             <<" combined_recheck="<<passed<<" excluded="<<no<<" shortened="<<passed-no<<std::endl;
}
