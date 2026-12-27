// SPDX-License-Identifier: Apache-2.0
#include "walk.hpp"
#include "pack.hpp"
int main(){
    constexpr U L=1000000000000000000ULL;
    assert(calc(L,1,'+',L)==0);
    assert(calc(L,L,'*',L)==0);
    assert(calc(1000000000,1000000000,'*',L)==L);
    assert(calc(2,3,'-',L)==0&&calc(7,3,'/',L)==0);
    assert(calc(27,3,'/',L)==9);
    for(U x=1;x<42;x++)for(U y=1;y<42;y++){
        U values[3]={x,y,0};
        pairs(0,1,x,y,L,[&](U z,Edge e){
            values[2]=z;
            for(bool left:{false,true}){
                Edge f=inverse(2,e,left);
                assert(calc(values[f.a],values[f.b],f.op,L)==values[left?e.a:e.b]);
            }
        });
    }
    // A write with no future reader still needs a free destination.
    Dag pressure;pressure.n=K+2;pressure.m=K;int ord[2]={K,K+1};
    // Keep every input in use on both sides of the first write.
    pressure.n=K+25;
    int order[25];iota(order,order+25,K);
    pressure.e[K]={0,1,'+'};
    for(int i=1;i<=24;i++)pressure.e[K+i]={2*i-2,2*i-1,'+'};
    Program answer;assert(!pressure.assign(order,25,answer));
    pressure.e[K+1]={1,1,'+'};
    assert(pressure.assign(order,25,answer)&&answer.front().z==0);
    // Source and destination may coincide. Coverage survives an overwrite.
    Puzzle p{"unit",{3,5},{3,8,40},100,{{'+',0,1,0},{'*',0,1,0}},""};
    Dag d(p,p.prog);assert(d.cost()==2&&d.goal[0]&&d.goal[2]&&d.goal[3]);
    Rng rng;assert(d.schedule(answer,rng));Dag check(p,answer);
    assert(check.cost()==2);
    Pack pack(d,rng);
    for(bool rev:{false,true}){
        assert(pack.run(answer,0,2,rev,10));
        assert(Dag(p,answer).cost()==2);
    }
    assert(d.assign(ord,0,answer));
    // Check an incremental update against a full rebuild after each edit.
    Dynamic a,b;a.reset(d);
    for(int i=1;i<100;i++){
        int z=rng(d.n);d.v[z]=rng(99)+1;a.change(d,z);b.reset(d);
        for(U v=1;v<=100;v++){
            vector<int>x,y;
            auto id=[](Edge e){return int(e.op)*N*N+e.a*N+e.b;};
            a.each(v,[&](Edge e){x.push_back(id(e));});b.each(v,[&](Edge e){y.push_back(id(e));});
            sort(x.begin(),x.end());sort(y.begin(),y.end());assert(x==y);
        }
    }
    cout<<"PASS arithmetic inverses, overflow, slots, coverage, packing and incremental pair table\n";
}

