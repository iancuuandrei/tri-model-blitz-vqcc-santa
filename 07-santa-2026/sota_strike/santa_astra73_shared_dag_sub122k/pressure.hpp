// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "closure.hpp"
// Explore equal-length sharing changes even while an incumbent's merged
// value DAG crosses the register limit. Never export such a graph directly.
inline Program pressure(Search& s,const Puzzle& p,int steps){
    s.best=p.prog;Dag initial(p,p.prog),work=initial,best=initial;
    Program ans; s.probing=true;
    long long lowest=INT64_MAX,cur=INT64_MAX;
    for(int i=0;i<steps;i++){
        Dag q=work;
        if(i%70==0)q=work=initial,cur=INT64_MAX;
        else if(i%13==0)q=work=best,cur=lowest;
        if(i%70){
            s.init(work);s.neutralCount=0;
            if(s.rng(6)){
                if(s.simplify(true))return s.best;
                if(!s.neutralCount)continue;
                q=s.plateau;
            }else{
                int changed=0;
                for(int attempt=0;attempt<80;attempt++){
                    int z=q.m+s.rng(q.cost());auto& edges=s.arcs.in[z];
                    if(edges.size()<2)continue;
                    Edge e=edges[s.rng(edges.size())];
                    if(e.a>=z||e.b>=z)continue;
                    q.e[z]=e;if(++changed>=3)break;
                }
            }
        }
        Dag next;long long en=INT64_MAX;int pk=0;
        if(q.sift(ans,s.rng,i%70?9:60,&pk,&next,&en)){
            if(ans.size()<s.best.size()){s.probing=false;return ans;}
            continue;
        }
        if(en==INT64_MAX)continue;
        if(en<lowest){
            best=next;lowest=en;
            cerr<<p.id<<" iter="<<i<<" peak="<<pk<<" energy="<<en<<" len="<<next.cost()<<endl;
        }
        if(en<=cur||((en-cur)<1500000&&s.rng(6)==0)||s.rng(45)==0)work=next,cur=en;
    }
    s.probing=false;return s.best;
}

